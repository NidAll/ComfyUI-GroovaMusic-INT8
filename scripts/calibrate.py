"""Collect the input statistics that scripts/quantize.py --moments fits the INT8 weights to.

    COMFYUI_PATH=/path/to/ComfyUI python scripts/calibrate.py --checkpoint groovamusic_bf16.safetensors --prompts prompts.json --output moments.safetensors

Generates real songs with the BF16 model and records E[x x^T] of every rotated layer input. prompts.json is a list of
{"style": ..., "lyrics": ..., "score": true|false}. Needs a CUDA GPU with 32 GB for the published model.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [os.environ.get("COMFYUI_PATH", str(ROOT.parents[1])), str(ROOT), str(ROOT / "scripts")]

from quantize import GROUP, QUANTIZE, rotate  # noqa: E402


FLOW_STRIDE = 16  # the flow head sees hundreds of times more rows than the language models. 16 shares no factor with its 23 tokens


class Moments:
    """Running second moments, accumulated in chunks of rows so that wide layers are not rewritten for every token."""

    def __init__(self, model, chunk=2048):
        from groovamusic import model as architecture
        self.architecture, self.original, self.chunk = architecture, architecture.fused, chunk
        self.names = {m: prefix + n for prefix, net in (("", model.patcher.model), ("head.", model.head_patcher.model))
                      for n, m in net.named_modules() if QUANTIZE.fullmatch(f"{prefix}{n}.weight")}
        self.sums, self.counts, self.rows, self.calls = {}, {}, {}, {}
        self.hook = model.head_patcher.model.proj.register_forward_pre_hook(lambda m, a: self.add(self.names[m], a[0]))

    def add(self, name, x):
        rows = self.rows.setdefault(name, [])
        x = x.detach().flatten(0, -2)
        if name.startswith("flow."):
            self.calls[name] = self.calls.get(name, -1) + 1
            x = x[self.calls[name] % FLOW_STRIDE::FLOW_STRIDE]
        rows.append(x.clone())
        if sum(map(len, rows)) >= self.chunk:
            self.flush(name)

    def flush(self, name):
        if not self.rows.get(name):
            return
        x = rotate(torch.cat(self.rows.pop(name)).float())
        total = self.sums.setdefault(name, torch.zeros(x.shape[1], x.shape[1], device=x.device))
        total.addmm_(x.T, x)
        self.counts[name] = self.counts.get(name, 0) + len(x)

    def fused(self, linear, x, act, norm=None, **residual):
        """Same arithmetic as the fused kernel, with the activation applied where its result can be read."""
        if act == "rms_norm":
            x = norm(x)
        elif act == "swiglu":
            gate, up = x.chunk(2, dim=-1)
            x = torch.nn.functional.silu(gate) * up
        self.add(self.names[linear], x)
        return self.original(linear, x, None, **residual)

    def __enter__(self):
        self.architecture.fused = self.fused
        return self

    def __exit__(self, *_):
        self.architecture.fused = self.original
        self.hook.remove()

    @torch.inference_mode()
    def result(self):
        for name in list(self.rows):
            self.flush(name)
        return {k: (v / self.counts[k]).cpu() for k, v in self.sums.items()}


def collect(model, prompts, seconds=180, batch=8):
    model.graphs = lambda resident: False  # recording needs Python between the kernels
    with Moments(model) as moments, torch.inference_mode():
        for i, prompt in enumerate(prompts):
            score = model.compose(prompt["style"], prompt["lyrics"], i) if prompt.get("score") else ""
            seeds = [1000 * (i + 1) + n for n in range(batch)]
            songs = model.generate(prompt["style"], prompt["lyrics"], score, seeds, round(seconds * 6.25))
            print(f"prompt {i + 1} of {len(prompts)}: {len(score)} characters of score, songs of {[len(s) // 25 for s in songs]} s", flush=True)
    return moments.result(), moments.counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="BF16 file written by quantize.py")
    p.add_argument("--prompts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seconds", type=float, default=180)
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    sys.argv = sys.argv[:1]
    from groovamusic.runtime import GroovaModel
    moments, counts = collect(GroovaModel(args.checkpoint), json.loads(Path(args.prompts).read_text(encoding="utf-8")), args.seconds, args.batch)
    save_file(moments, args.output, metadata={"rotation_group": str(GROUP), "rows": json.dumps(counts)})
    print(f"{args.output}: {len(moments)} layers, {min(counts.values())} to {max(counts.values())} rows each")


if __name__ == "__main__":
    main()
