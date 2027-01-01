"""Loading, memory management, score composition and the frame loop."""

from collections import deque
import contextlib
import json
import logging
import math

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

import comfy.model_management as mm
import comfy.model_patcher
import comfy.ops
import comfy.utils
import comfy_kitchen as ck

from .decoder import Decoder
from .model import Groova, TextHead, rope_matrix
from .sampler import schedule, solve

MIN_FRAMES = 10  # the stop head is ignored before this frame, as upstream
WARMUP = 2  # frames generated eagerly before the CUDA graph is captured. They count, nothing is thrown away


def read_header(path):
    """Config from the file header. Rejects a wrong file before reading any weight."""
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
    config = json.loads(metadata.get("groova_config", "{}"))
    if config.get("version") != 1:
        raise ValueError(f"{path} is not a converted GroovaMusic checkpoint. Build one with scripts/quantize.py.")
    return config, metadata


class FrameGraph:
    """A whole frame, about 7000 kernels, launched with one call."""

    def __init__(self, device):
        self.device, self.graph = device, torch.cuda.CUDAGraph()
        self.capture = torch.cuda.graph(self.graph)
        self.stream = self.capture.capture_stream

    def warm(self, function):
        """Run a real frame on the capture stream, so every lazy handle and workspace exists before the capture."""
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            function()
        current.wait_stream(self.stream)

    def record(self, function):
        torch.cuda.synchronize(self.device)
        with self.capture:
            function()

    def __call__(self):
        self.graph.replay()

    def close(self):
        torch.cuda.synchronize(self.device)
        self.graph.reset()


@contextlib.contextmanager
def replayer(function, device, enabled):
    """Yields run(): eager at first, one graph launch per call after WARMUP calls. Eager throughout when not enabled."""
    graph, calls = FrameGraph(device) if enabled else None, 0

    def run():
        nonlocal calls
        calls += 1
        if graph is None:
            return function()
        if calls <= WARMUP:
            return graph.warm(function)
        if calls == WARMUP + 1:
            graph.record(function)
        graph()

    try:
        yield run
    finally:
        if graph is not None:
            graph.close()


class Frames:
    """All state of one run on the device, and the step that advances it by 160 ms for every song of the batch."""

    def __init__(self, net, prompt, noise, plan, cfg, sampler):
        batch, limit, rows, latent = noise.shape
        device, dtype, c = noise.device, net.dtype, net.config
        self.net, self.noise, self.cfg, self.sampler, self.plan = net, noise, cfg, sampler, plan
        self.patch, self.history_rows = c["patch"], rows - c["patch"]
        self.ones = {n: torch.ones(n, device=device, dtype=dtype) for n in (c["lm"]["dim"], c["encoder"]["dim"], c["flow"]["dim"])}
        times = torch.tensor([t for t, _, _ in plan], device=device)
        self.time = net.flow.time_tokens(times, dtype)[:, None, None]
        self.amount = (times * c["history_noise"]).view(-1, 1, 1, 1)
        tokens = 3 + rows
        self.flow_rope = self.rope(torch.arange(tokens, device=device), c["flow"])
        self.encoder_rope = self.rope(torch.arange(1 + self.patch, device=device), c["encoder"])
        history = (torch.arange(tokens, device=device) >= 3) & (torch.arange(tokens, device=device) < 3 + self.history_rows)
        self.mask = torch.zeros(tokens, tokens, device=device, dtype=dtype).masked_fill_(history[None] & ~history[:, None], -torch.inf)

        length = prompt.shape[1]
        capacity = math.ceil((length + limit) / 128) * 128
        self.rope_table = self.rope(torch.arange(capacity, device=device), c["lm"])
        self.base_cache = net.base.new_cache(batch, capacity, device, dtype)
        self.residual_cache = net.residual.new_cache(batch, capacity, device, dtype)
        ones = self.ones[c["lm"]["dim"]]
        hidden = net.base.prefill(prompt, self.base_cache, self.rope_table, ones)
        residual = net.residual.prefill(net.fusion(torch.cat((hidden, torch.zeros_like(hidden)), -1)), self.residual_cache, None, ones)
        self.hidden, self.residual = (x[:, -1].repeat(batch, 1) for x in (hidden, residual))

        self.history = torch.zeros(batch, self.history_rows, latent, device=device)
        self.valid = torch.zeros(self.history_rows, 1, device=device)
        self.latents = torch.zeros(batch, limit, self.patch, latent, device=device)
        self.stops = torch.zeros(batch, limit, device=device, dtype=torch.int64)
        self.frame = torch.zeros(1, device=device, dtype=torch.int64)
        self.position = torch.full((1,), length, device=device, dtype=torch.int64)
        self.lengths = torch.full((batch,), length + 1, device=device, dtype=torch.int32)

    @staticmethod
    def rope(positions, c):
        return rope_matrix(positions, c["dim"] // c["heads"], c["theta"])

    def generate_patch(self, hidden, residual):
        """Solve the flow for the next latent patch [B, P, C]."""
        net, dtype = self.net, self.net.dtype
        noise = self.noise.index_select(1, self.frame)[:, 0]
        condition = torch.stack((net.base_to_flow(hidden), net.residual_to_flow(residual)), dim=1)
        if self.cfg != 1:
            condition = torch.cat((condition, torch.zeros_like(condition)))
        history = net.flow.history_tokens(self.history, self.valid, noise[:, self.patch:], self.amount, dtype)
        ones = self.ones[net.config["flow"]["dim"]]

        def velocities(i, x):
            v = net.flow(x, condition, self.time[i], history[i], self.flow_rope, self.mask, ones)
            return (v, None) if self.cfg == 1 else v.chunk(2)

        return solve(velocities, noise[:, :self.patch], self.plan, self.cfg, self.sampler)

    def step(self):
        net, dtype, ones = self.net, self.net.dtype, self.ones
        patch = self.generate_patch(self.hidden, self.residual)
        self.latents.index_copy_(1, self.frame, patch[:, None])
        self.stops.index_copy_(1, self.frame, net.stop(self.hidden)[:, None])
        self.history.copy_(torch.cat((self.history[:, self.patch:], patch), dim=1))
        self.valid.copy_(torch.cat((self.valid[self.patch:], torch.ones_like(self.valid[:self.patch]))))
        feedback = net.encoder_to_lm(net.encoder(patch.to(dtype), self.encoder_rope, ones[net.config["encoder"]["dim"]]))
        ones = ones[net.config["lm"]["dim"]]
        rope = self.rope_table.index_select(1, self.position)
        hidden = net.quantize(net.base.step(feedback, self.base_cache, rope, ones, self.position, self.lengths))
        fused = net.fusion(torch.cat((hidden, feedback), dim=-1))
        self.hidden.copy_(hidden)
        self.residual.copy_(net.residual.step(fused, self.residual_cache, None, ones, self.position, self.lengths))
        for counter in (self.frame, self.position, self.lengths):
            counter.add_(1)


class GroovaModel:
    def __init__(self, path, device=None, dtype=None):
        self.path, (self.config, metadata) = path, read_header(path)
        self.device = device or mm.get_torch_device()
        self.dtype = dtype or (torch.bfloat16 if mm.should_use_bf16(self.device) else torch.float32)
        with safe_open(path, framework="pt", device="cpu") as f:  # memory mapped: weights go from the page cache to the GPU
            state = {k: f.get_tensor(k) for k in f.keys()}
        self.tokenizer = Tokenizer.from_str(bytes(state.pop("tokenizer").numpy()).decode("utf-8"))
        self.embedding = state.pop("embed.weight")  # stays on disk. A song looks up about a thousand of its 152k rows
        state, _ = comfy.utils.convert_old_quants(state, "", metadata)
        ops = comfy.ops.manual_cast
        if any(k.endswith(".comfy_quant") for k in state):
            ops = comfy.ops.mixed_precision_ops({"mixed_ops": True}, self.dtype, disabled=comfy.ops.get_disabled_quant_formats(self.device))
        parts = {"head.": {}, "decoder.": {}, "": {}}
        for k, v in state.items():
            prefix = next(p for p in parts if k.startswith(p))
            parts[prefix][k[len(prefix):]] = v
        lm = self.config["lm"]
        with torch.device("meta"):
            net = Groova(self.config, dtype=self.dtype, operations=ops)
            head = TextHead(lm["dim"], lm["vocab"], dtype=self.dtype, operations=ops)
            decoder = Decoder(self.config["decoder"], dtype=torch.float32)
        decoder_state = {k: v.float() for k, v in parts["decoder."].items()}
        self.patcher, self.head_patcher, self.decoder_patcher = (
            self.patch(m, sd) for m, sd in ((net, parts[""]), (head, parts["head."]), (decoder, decoder_state)))

    def patch(self, module, state):
        module.load_state_dict(state, strict=True, assign=True)
        module.eval().requires_grad_(False)
        return comfy.model_patcher.ModelPatcher(module, load_device=self.device, offload_device=mm.unet_offload_device())

    def load(self, patchers, working_memory):
        """Full residency when it fits, which is what CUDA graphs need. Returns whether it did."""
        missing = sum(p.model_size() - p.loaded_size() for p in patchers)
        fits = mm.get_total_memory(self.device) - sum(p.model_size() for p in patchers) > working_memory + mm.extra_reserved_memory()
        mm.load_models_gpu(patchers, memory_required=working_memory, force_full_load=fits)
        resident = all(p.loaded_size() >= p.model_size() for p in patchers)
        if not resident:
            logging.warning("GroovaMusic: not enough free VRAM for the whole model, running without CUDA graphs (slower).")
        elif missing > 0:
            logging.info("GroovaMusic: %.1f GB resident", sum(p.model_size() for p in patchers) / 1e9)
        return resident

    def graphs(self, resident):
        return resident and self.device.type == "cuda" and ck.flash_attention_decode_gqa_is_available(self.device, self.dtype)

    def prompt_ids(self, style, lyrics, score=""):
        """[style] [lyrics] [score] with their boundary tokens, in the order the model was trained on."""
        special = self.config["tokens"]

        def section(name, text):
            ids = self.tokenizer.encode(text).ids if text else []
            return [special[name + "_start"], *(i for i in ids if i not in (special[name + "_start"], special[name + "_end"])), special[name + "_end"]]

        return section("style", style) + section("lyrics", lyrics) + (section("abc", score) if score.strip() else [])

    def embed(self, ids):
        return self.embedding[torch.as_tensor(ids)].to(self.device, self.dtype)

    def compose(self, style, lyrics, seed, max_tokens=3000, temperature=0.8, top_p=0.95, progress=None):
        """Write an ABC score for the song with the base language model."""
        special, lm = self.config["tokens"], self.config["lm"]
        ids = self.prompt_ids(style, lyrics) + [special["abc_start"]]
        max_tokens = min(max_tokens, self.config["max_length"] - len(ids) - 2)
        if max_tokens < 1:
            raise ValueError("Style and lyrics are too long to add a score.")
        resident = self.load([self.patcher, self.head_patcher], 512 << 20)
        net, head = self.patcher.model, self.head_patcher.model
        capacity = math.ceil((len(ids) + max_tokens) / 128) * 128
        cache = net.base.new_cache(1, capacity, self.device, self.dtype)
        table = Frames.rope(torch.arange(capacity, device=self.device), lm)
        ones = torch.ones(lm["dim"], device=self.device, dtype=self.dtype)
        hidden = net.base.prefill(self.embed(ids)[None], cache, table, ones)[:, -1]
        draws = torch.rand(max_tokens, generator=torch.Generator().manual_seed(seed)).to(self.device)
        banned = torch.arange(lm["vocab"], device=self.device) >= lm["text_vocab"]
        allowed = banned.clone()
        allowed[special["abc_end"]] = False
        token_in = torch.zeros(1, lm["dim"], device=self.device, dtype=self.dtype)
        token_out = torch.zeros(1, device=self.device, dtype=torch.int64)
        count = torch.zeros(1, device=self.device, dtype=torch.int64)
        position = torch.full((1,), len(ids), device=self.device, dtype=torch.int64)
        lengths = torch.full((1,), len(ids) + 1, device=self.device, dtype=torch.int32)

        def sample(hidden, banned):
            logits = head(hidden).float()[0].masked_fill(banned, -torch.inf)
            if temperature == 0:
                return token_out.copy_(logits.argmax(-1, keepdim=True))
            probabilities, order = (logits / temperature).softmax(-1).sort(descending=True)
            total = probabilities.cumsum(-1)
            kept = (total - probabilities <= top_p).sum() - 1  # the token that crosses top_p still counts
            target = draws.index_select(0, count) * total.gather(0, kept[None])
            token_out.copy_(order.gather(0, torch.searchsorted(total, target).clamp_max(kept)))

        def step():
            count.add_(1)
            sample(net.base.step(token_in, cache, table.index_select(1, position), ones, position, lengths), allowed)
            position.add_(1)
            lengths.add_(1)

        tokens = []
        sample(hidden, banned)
        with replayer(step, self.device, self.graphs(resident)) as run:
            while (token := token_out.item()) != special["abc_end"]:
                mm.throw_exception_if_processing_interrupted()
                tokens.append(token)
                if progress is not None:
                    progress(1)
                if len(tokens) == max_tokens:
                    logging.warning("GroovaMusic: the score reached %d tokens and was cut there.", max_tokens)
                    break
                token_in.copy_(self.embed([token]))
                run()
        return self.tokenizer.decode(tokens, skip_special_tokens=False)

    def noise(self, seeds, frames):
        """One CPU generator per song: a seed gives the same song alone or in a batch, on any GPU."""
        c = self.config
        shape = (frames, c["patch"] * (1 + c["history"]), c["latent"])
        return torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(s % 2 ** 64)) for s in seeds])

    def generate(self, style, lyrics, score, seeds, max_frames, steps=12, cfg=1.5, sampler="multistep", progress=None, noise=None):
        """Returns one [frames * patch, 64] FP32 latent per seed, each cut where its song ended."""
        ids = self.prompt_ids(style, lyrics, score) + [self.config["tokens"]["audio_start"]]
        room = self.config["max_length"] - len(ids)
        if max_frames > room:
            logging.warning("GroovaMusic: prompt and audio share %d positions, limiting the song to %d s.", self.config["max_length"], room * 4 // 25)
            max_frames = room
        if max_frames <= MIN_FRAMES:
            raise ValueError(f"The prompt takes {len(ids)} of {self.config['max_length']} positions. Shorten the lyrics or the score.")
        batch = len(seeds)
        working_memory = (600 << 20) + batch * (len(ids) + max_frames) * (48 << 10)
        resident = self.load([self.patcher], working_memory)
        noise = (self.noise(seeds, max_frames) if noise is None else noise).to(self.device)
        frames = Frames(self.patcher.model, self.embed(ids)[None], noise, schedule(steps, sampler), cfg, sampler)
        with replayer(frames.step, self.device, self.graphs(resident)) as run:
            ends = self.loop(frames, run, batch, max_frames, progress)
        return [x[:end].flatten(0, 1).cpu() for x, end in zip(frames.latents, ends)]

    def loop(self, frames, run, batch, limit, progress):
        """Launch frames one ahead of the stop flags, so the GPU never waits for Python."""
        ends, pending = [limit] * batch, deque()
        cuda = self.device.type == "cuda"
        flags = torch.zeros(limit, batch, dtype=torch.int64, pin_memory=cuda)

        def settle():
            index, event = pending.popleft()
            if event is not None:
                event.synchronize()
            for song in range(batch):
                if index > MIN_FRAMES and ends[song] == limit and flags[index, song]:
                    ends[song] = index + 1
            if progress is not None:
                progress(1)
            return max(ends) <= index + 1

        for index in range(limit):
            mm.throw_exception_if_processing_interrupted()
            run()
            flags[index].copy_(frames.stops[:, index], non_blocking=True)
            pending.append((index, torch.cuda.current_stream(self.device).record_event() if cuda else None))
            if len(pending) > 1 and settle():
                return ends
        while pending:
            settle()
        return ends

    def decode(self, latent, progress=None):
        """[T, 64] latent to FP32 stereo [2, samples] at 48 kHz. Smaller windows when memory is short, same result."""
        self.load([self.decoder_patcher], 1536 << 20)
        core = 650 if self.device.type == "cpu" or mm.get_free_memory(self.device) > 1200 << 20 else 150  # 650 frames take 1.1 GB, 150 take 0.3
        return self.decoder_patcher.model.decode(latent.to(self.device, torch.float32), core, progress)
