"""GroovaMusic written out plainly from its published equations and tensor names. Shares no code with the node pack."""
import math

import torch
import torch.nn.functional as F

LATENT, PATCH, HISTORY = 8, 4, 4
TOKENS = {k + "_token": 32 + i for i, k in enumerate(("lyrics_start", "lyrics_end", "audio_start", "style_start", "style_end", "abc_start", "abc_end"))}
CONFIG = {
    "lm_config": {"vocab_size": 40, "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                  "rope_theta": 1000000.0, "rms_norm_eps": 1e-6, "eos_token_id": 27, "no_rope": False},
    "patch_size": PATCH, "feat_dim": LATENT, "residual_lm_num_layers": 2, "residual_lm_no_rope": True, "max_length": 200,
    "scalar_quantization_latent_dim": 16, "scalar_quantization_scale": 9,
    "encoder_config": {"hidden_dim": 256, "ffn_dim": 512, "num_heads": 4, "num_layers": 2},
    "dit_config": {"hidden_dim": 256, "ffn_dim": 512, "num_heads": 4, "num_layers": 3, "dit_mean_mode": False, "cond_history_patches": HISTORY, "cond_free_layers": 2,
                   "cfm_config": {"history_noise_enabled": True, "history_noise_amax": 0.5, "history_noise_mean": [0.1 * i for i in range(LATENT)],
                                  "history_noise_std": [0.2 + 0.1 * i for i in range(LATENT)]}},
}
VOCODER = {"num_mels": LATENT, "upsample_initial_channel": 16, "upsample_rates": [3, 2], "upsample_kernel_sizes": [5, 4], "resblock_kernel_sizes": [3, 7, 11],
           "resblock_dilation_sizes": [[1, 3, 5]] * 3, "use_tanh_at_final": False, "use_bias_at_final": False}


def weight(*shape):
    return torch.randn(shape) / shape[1] ** 0.5


def linear(sd, name, inputs, outputs, bias=True):
    sd[name + ".weight"] = weight(outputs, inputs)
    if bias:
        sd[name + ".bias"] = torch.randn(outputs) * 0.1


def random_producer():
    sd, lm, enc, dit = {}, CONFIG["lm_config"], CONFIG["encoder_config"], CONFIG["dit_config"]
    d = lm["hidden_size"]

    def stack(prefix, dim, ffn, heads, kv, layers, bias):
        for i in range(layers):
            p = f"{prefix}layers.{i}."
            for name, out in (("q", dim), ("k", dim // heads * kv), ("v", dim // heads * kv)):
                linear(sd, f"{p}self_attn.{name}_proj", dim, out, bias)
            linear(sd, p + "self_attn.o_proj", dim, dim, False)
            for name, a, b in (("gate", dim, ffn), ("up", dim, ffn), ("down", ffn, dim)):
                linear(sd, f"{p}mlp.{name}_proj", a, b, False)
            for name in ("input_layernorm", "post_attention_layernorm"):
                sd[f"{p}{name}.weight"] = 1 + 0.1 * torch.randn(dim)
        sd[prefix + "norm.weight"] = 1 + 0.1 * torch.randn(dim)

    for name, layers in (("base_lm", lm["num_hidden_layers"]), ("residual_lm", CONFIG["residual_lm_num_layers"])):
        stack(name + "._model.", d, lm["intermediate_size"], lm["num_attention_heads"], lm["num_key_value_heads"], layers, True)
    stack("feat_encoder.encoder.", enc["hidden_dim"], enc["ffn_dim"], enc["num_heads"], enc["num_heads"], enc["num_layers"], True)
    flow = "feat_decoder.estimator."
    stack(flow + "decoder.", dit["hidden_dim"], dit["ffn_dim"], dit["num_heads"], dit["num_heads"], dit["num_layers"], False)
    sd["base_lm._model.embed_tokens.weight"] = torch.randn(lm["vocab_size"], d)
    sd["feat_encoder.special_token"] = torch.randn(1, 1, 1, enc["hidden_dim"])
    w = dit["hidden_dim"]
    for name, a, b in (("feat_encoder.in_proj", LATENT, enc["hidden_dim"]), (flow + "in_proj", LATENT, w), (flow + "cond_proj", LATENT, w), (flow + "out_proj", w, LATENT),
                       *((f"{flow}{t}.linear_{i}", w, w) for t in ("time_mlp", "delta_time_mlp") for i in (1, 2)),
                       ("enc_to_lm_proj", enc["hidden_dim"], d), ("fusion_concat_proj", 2 * d, d), ("lm_to_dit_proj", d, w), ("res_to_dit_proj", d, w),
                       ("fsq_layer.in_proj", d, CONFIG["scalar_quantization_latent_dim"]), ("fsq_layer.out_proj", CONFIG["scalar_quantization_latent_dim"], d), ("stop_proj", d, d)):
        linear(sd, name, a, b)
    linear(sd, "stop_head", d, 2, False)
    linear(sd, "abc_head", d, lm["vocab_size"], False)
    return sd


class Reference:
    def __init__(self, sd):
        self.sd = sd

    def linear(self, name, x):
        return F.linear(x, self.sd[name + ".weight"], self.sd.get(name + ".bias"))

    def norm(self, name, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.sd[name + ".weight"]

    def transformer(self, prefix, x, heads, kv, layers, theta, mask, free_layers=0):
        """mask [layer group][query, key]: group 0 for the first free_layers layers, group 1 after them."""
        s, hd = x.shape[1], x.shape[2] // heads
        angles = torch.outer(torch.arange(s).float(), theta ** -(torch.arange(0, hd, 2) / hd)) if theta else torch.zeros(s, hd // 2)
        cos, sin = (torch.cat((f, f), -1) for f in (angles.cos(), angles.sin()))

        def rotate(t):
            a, b = t.chunk(2, -1)
            return t * cos + torch.cat((-b, a), -1) * sin

        for i in range(layers):
            p = f"{prefix}layers.{i}."
            y = self.norm(p + "input_layernorm", x)
            q, k, v = (self.linear(f"{p}self_attn.{n}_proj", y).unflatten(-1, (-1, hd)).transpose(1, 2) for n in "qkv")
            q, k, v = rotate(q), rotate(k).repeat_interleave(heads // kv, 1), v.repeat_interleave(heads // kv, 1)
            scores = (q @ k.transpose(-1, -2) / hd ** 0.5).masked_fill(~mask[0 if i < free_layers else 1], -torch.inf)
            x = x + self.linear(p + "self_attn.o_proj", (scores.softmax(-1) @ v).transpose(1, 2).flatten(2))
            y = self.norm(p + "post_attention_layernorm", x)
            x = x + self.linear(p + "mlp.down_proj", F.silu(self.linear(p + "mlp.gate_proj", y)) * self.linear(p + "mlp.up_proj", y))
        return self.norm(prefix + "norm", x)

    def language_model(self, name, x):
        """Whole sequence every time, no cache."""
        c, s = CONFIG["lm_config"], x.shape[1]
        causal = torch.ones(s, s, dtype=torch.bool).tril()
        layers, theta = (c["num_hidden_layers"], c["rope_theta"]) if name == "base_lm" else (CONFIG["residual_lm_num_layers"], None)
        return self.transformer(name + "._model.", x, c["num_attention_heads"], c["num_key_value_heads"], layers, theta, [causal, causal])

    def time(self, name, t):
        half = CONFIG["dit_config"]["hidden_dim"] // 2
        a = 1000 * t * torch.exp(-math.log(10000) / (half - 1) * torch.arange(half))
        p = f"feat_decoder.estimator.{name}.linear_"
        return self.linear(p + "2", F.silu(self.linear(p + "1", torch.cat((a.sin(), a.cos())))))

    def velocity(self, x, condition, t, history):
        """x [P, C], condition [2, D], history [H, C]."""
        p, c = "feat_decoder.estimator.", CONFIG["dit_config"]
        token = self.time("time_mlp", t) + self.time("delta_time_mlp", 0.0)
        tokens = torch.cat((condition, token[None], self.linear(p + "cond_proj", history), self.linear(p + "in_proj", x)))[None]
        n, h = tokens.shape[1], len(history)
        mask = torch.ones(n, n, dtype=torch.bool)
        mask[:3, 3:3 + h] = mask[3 + h:, 3:3 + h] = False
        y = self.transformer(p + "decoder.", tokens, c["num_heads"], c["num_heads"], c["num_layers"], 10000.0, [mask, torch.ones_like(mask)], c["cond_free_layers"])
        return self.linear(p + "out_proj", y[0, -len(x):])

    def patch(self, condition, history, valid, noise, steps, cfg):
        """The published Euler loop with CFG-Zero* and then projected guidance."""
        c = CONFIG["dit_config"]["cfm_config"]
        mean, std = torch.tensor(c["history_noise_mean"]), torch.tensor(c["history_noise_std"])
        x, momentum = noise[:PATCH], 0.0
        grid = [1 - i / steps for i in range(steps + 1)]
        grid = [u + math.cos(math.pi / 2 * u) - 1 + u for u in grid]
        for step in range(1, steps + 1):
            t, dt = grid[step - 1], grid[step - 1] - grid[step]
            if step <= max(1, int((steps + 1) * 0.04)):
                continue
            a = c["history_noise_amax"] * t
            noisy = history + ((1 - a * a) ** 0.5 - 1) * (history - mean) + a * std * noise[PATCH:]
            noisy = torch.where(valid[:, None], noisy, 0.0)
            cond, uncond = self.velocity(x, condition, t, noisy), self.velocity(x, torch.zeros_like(condition), t, noisy)
            if step > int(steps * 0.5):
                momentum = cond - uncond - 0.5 * momentum
                direction = cond / cond.norm()
                v = cond + (cfg - 1) * (momentum - (momentum * direction).sum() * direction)
            else:
                base = uncond * ((cond * uncond).sum() / uncond.square().sum())
                v = base + cfg * (cond - base)
            x = x - dt * v
        return x

    def song(self, ids, noise, steps, cfg, limit, min_frames=10):
        """Recomputes both language models over the whole sequence for every frame."""
        embedded = self.sd["base_lm._model.embed_tokens.weight"][torch.tensor(ids)][None]
        zeros, prompt = torch.zeros_like(embedded), len(ids)
        feedback, patches = embedded[:, :0], []
        for i in range(limit):
            hidden = self.language_model("base_lm", torch.cat((embedded, feedback), 1))
            q = torch.round(torch.tanh(self.linear("fsq_layer.in_proj", hidden[:, prompt:])) * 9) / 9
            hidden = torch.cat((hidden[:, :prompt], self.linear("fsq_layer.out_proj", q)), 1)
            fused = self.linear("fusion_concat_proj", torch.cat((hidden, torch.cat((zeros, feedback), 1)), -1))
            residual = self.language_model("residual_lm", fused)
            condition = torch.cat((self.linear("lm_to_dit_proj", hidden[:, -1]), self.linear("res_to_dit_proj", residual[:, -1])))
            history = torch.cat([torch.zeros(max(0, HISTORY - i) * PATCH, LATENT), *patches[-HISTORY:]])
            valid = torch.arange(HISTORY * PATCH) >= max(0, HISTORY - i) * PATCH
            patches.append(self.patch(condition, history, valid, noise[i], steps, cfg))
            if i > min_frames and self.linear("stop_head", F.silu(self.linear("stop_proj", hidden[:, -1]))).argmax() == 1:
                break
            x = torch.cat((self.sd["feat_encoder.special_token"][0, 0], self.linear("feat_encoder.in_proj", patches[-1])))[None]
            e, full = CONFIG["encoder_config"], torch.ones(1 + PATCH, 1 + PATCH, dtype=torch.bool)
            x = self.transformer("feat_encoder.encoder.", x, e["num_heads"], e["num_heads"], e["num_layers"], 10000.0, [full, full])
            feedback = torch.cat((feedback, self.linear("enc_to_lm_proj", x[:, :1])), 1)
        return torch.cat(patches)


FILTER = torch.tensor([0.002, 0.0094, -0.0255, -0.0577, 0.1286, 0.4432, 0.4432, 0.1286, -0.0577, -0.0255, 0.0094, 0.002])


def random_decoder():
    sd = {}

    def conv(name, *shape, bias):
        sd[f"{name}.parametrizations.weight.original1"] = torch.randn(shape)
        sd[f"{name}.parametrizations.weight.original0"] = 0.5 + torch.rand(shape[0], 1, 1)
        if bias:
            sd[name + ".bias"] = torch.randn(bias) * 0.1

    def activation(name, channels):
        sd[name + ".act.alpha"], sd[name + ".act.beta"] = torch.randn(channels) * 0.3, torch.randn(channels) * 0.3
        sd[name + ".upsample.filter"] = sd[name + ".downsample.lowpass.filter"] = FILTER.view(1, 1, 12).clone()

    c, width = VOCODER, VOCODER["upsample_initial_channel"]
    conv("decoder.conv_pre", width, LATENT, 7, bias=width)
    for i, k in enumerate(c["upsample_kernel_sizes"]):
        ch = width >> i + 1
        conv(f"decoder.ups.{i}.0", 2 * ch, ch, k, bias=ch)
        for j, kernel in enumerate(c["resblock_kernel_sizes"]):
            p = f"decoder.resblocks.{3 * i + j}."
            for d in range(3):
                conv(f"{p}convs1.{d}", ch, ch, kernel, bias=ch)
                conv(f"{p}convs2.{d}", ch, ch, kernel, bias=ch)
            for a in range(6):
                activation(f"{p}activations.{a}", ch)
    activation("decoder.activation_post", ch)
    conv("decoder.conv_post", 2, ch, 7, bias=0)
    return {k: v.clone() for k, v in sd.items()}


def decode(sd, x):
    """Anti-aliased BigVGAN with its original depthwise resampling. x [1, C, T]."""
    def kernel(name):
        v = sd[f"{name}.parametrizations.weight.original1"]
        return v * sd[f"{name}.parametrizations.weight.original0"] / v.flatten(1).norm(dim=1)[:, None, None]

    def act(name, x):
        c, f = x.shape[1], FILTER.view(1, 1, 12).expand(x.shape[1], -1, -1)
        x = 2 * F.conv_transpose1d(F.pad(x, (5, 5), mode="replicate"), f, stride=2, groups=c)[..., 15:-15]
        alpha, beta = (sd[f"{name}.act.{n}"].exp()[:, None] for n in ("alpha", "beta"))
        x = x + torch.sin(alpha * x) ** 2 / (beta + 1e-9)
        return F.conv1d(F.pad(x, (5, 6), mode="replicate"), f, stride=2, groups=c)

    x = F.conv1d(x, kernel("decoder.conv_pre"), sd["decoder.conv_pre.bias"], padding=3)
    for i, (rate, k) in enumerate(zip(VOCODER["upsample_rates"], VOCODER["upsample_kernel_sizes"])):
        x = F.conv_transpose1d(x, kernel(f"decoder.ups.{i}.0"), sd[f"decoder.ups.{i}.0.bias"], stride=rate, padding=(k - rate) // 2)
        total = 0
        for j, size in enumerate(VOCODER["resblock_kernel_sizes"]):
            p, y = f"decoder.resblocks.{3 * i + j}.", x
            for d, dilation in enumerate((1, 3, 5)):
                h = F.conv1d(act(f"{p}activations.{2 * d}", y), kernel(f"{p}convs1.{d}"), sd[f"{p}convs1.{d}.bias"], padding=dilation * (size - 1) // 2, dilation=dilation)
                y = y + F.conv1d(act(f"{p}activations.{2 * d + 1}", h), kernel(f"{p}convs2.{d}"), sd[f"{p}convs2.{d}.bias"], padding=size // 2)
            total = total + y
        x = total / 3
    return F.conv1d(act("decoder.activation_post", x), kernel("decoder.conv_post"), padding=3).clamp(-1, 1)
