"""GroovaMusic Producer: two causal language models, a bidirectional patch encoder and a flow head.

Key names and merged projections come from scripts/quantize.py. Change both together.
Everything on the per-frame path works on device tensors only, so a whole frame fits in one CUDA graph.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

import comfy.ops
import comfy_kitchen as ck

fused = comfy.ops.linear_input_act


def rope_matrix(positions, dim, theta):
    """[S] positions to [1, S, 1, dim / 2, 2, 2] rotations for comfy-kitchen's split-half RoPE on [B, S, heads, dim]."""
    freqs = 1.0 / theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim)
    angles = positions.float()[:, None] * freqs
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)[None, :, None]


class Block(nn.Module):
    """Pre-norm attention and SwiGLU. Norm, activation and residual run inside the INT8 kernels."""

    def __init__(self, dim, ffn, heads, kv_heads, bias, eps, factory, ops):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, dim // heads
        self.norm1 = ops.RMSNorm(dim, eps=eps, **factory)
        self.qkv = ops.Linear(dim, (heads + 2 * kv_heads) * self.head_dim, bias=bias, **factory)
        self.out = ops.Linear(dim, dim, bias=False, **factory)
        self.norm2 = ops.RMSNorm(dim, eps=eps, **factory)
        self.gate_up = ops.Linear(dim, 2 * ffn, bias=False, **factory)
        self.down = ops.Linear(ffn, dim, bias=False, **factory)

    def project(self, x, rope):
        """[B, S, D] to rotated queries and keys plus values, each [B, heads, S, head_dim]."""
        b, s, _ = x.shape
        heads, kv = self.heads, self.kv_heads
        qkv = fused(self.qkv, x, "rms_norm", self.norm1).view(b, s, heads + 2 * kv, self.head_dim)
        qk, v = qkv.split([heads + kv, kv], dim=2)
        if rope is not None:
            qk = ck.apply_rope_split_half1(qk, rope)
        q, k = qk.transpose(1, 2).split([heads, kv], dim=1)
        return q, k, v.transpose(1, 2)

    def finish(self, x, attention, ones):
        x = fused(self.out, attention, None, residual=x, residual_scale=ones)
        return fused(self.down, fused(self.gate_up, x, "rms_norm", self.norm2), "swiglu", residual=x, residual_scale=ones)

    def forward(self, x, rope, ones, mask=None, rows=None):
        """Bidirectional attention. `rows` keeps only the tokens somebody still reads after the final block."""
        q, k, v = self.project(x, rope)
        if rows is not None:
            x, q = x[:, rows], q[:, :, rows]
            mask = None if mask is None else mask[rows]
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.finish(x, attention.transpose(1, 2).flatten(2), ones)


class LanguageModel(nn.Module):
    """Qwen2 decoder with fixed KV caches. The residual model is the same network without positions."""

    def __init__(self, dim, ffn, heads, kv_heads, layers, theta, eps, factory, ops):
        super().__init__()
        self.kv_heads, self.head_dim, self.theta = kv_heads, dim // heads, theta
        self.blocks = nn.ModuleList(Block(dim, ffn, heads, kv_heads, True, eps, factory, ops) for _ in range(layers))
        self.norm = ops.RMSNorm(dim, eps=eps, **factory)

    def new_cache(self, batch, capacity, device, dtype):
        """One [key|value, batch, kv heads, capacity, head_dim] tensor per layer, allocated once per run."""
        return [torch.zeros((2, batch, self.kv_heads, capacity, self.head_dim), device=device, dtype=dtype) for _ in self.blocks]

    def prefill(self, x, cache, rope, ones):
        """Run the whole prompt once and share its keys and values between all songs of the batch."""
        length = x.shape[1]
        for block, kv in zip(self.blocks, cache):
            q, k, v = block.project(x, None if rope is None else rope[:, :length])
            kv[0, :, :, :length], kv[1, :, :, :length] = k, v
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=length > 1, enable_gqa=True)
            x = block.finish(x, attention.transpose(1, 2).flatten(2), ones)
        return self.norm(x)

    def step(self, x, cache, rope, ones, position, lengths):
        """One token per song: x [B, D], rope for this position, lengths [B] counting the new token."""
        x = x[:, None]
        for block, kv in zip(self.blocks, cache):
            q, k, v = block.project(x, rope)
            kv[0].index_copy_(2, position, k)
            kv[1].index_copy_(2, position, v)
            x = block.finish(x, ck.flash_attention_decode_gqa(q.contiguous(), kv[0], kv[1], lengths), ones)
        return self.norm(x)[:, 0]


class Encoder(nn.Module):
    """Turns one 160 ms latent patch into the vector both language models read back."""

    def __init__(self, latent, dim, ffn, heads, layers, eps, factory, ops):
        super().__init__()
        self.query = nn.Parameter(torch.empty(1, 1, dim, **factory))
        self.proj_in = ops.Linear(latent, dim, **factory)
        self.blocks = nn.ModuleList(Block(dim, ffn, heads, heads, True, eps, factory, ops) for _ in range(layers))
        self.norm = ops.RMSNorm(dim, eps=eps, **factory)

    def forward(self, x, rope, ones):
        x = torch.cat((comfy.ops.cast_to_input(self.query, x).expand(x.shape[0], -1, -1), self.proj_in(x)), dim=1)
        for i, block in enumerate(self.blocks):
            x = block(x, rope, ones, rows=slice(0, 1) if i + 1 == len(self.blocks) else None)
        return self.norm(x[:, 0])


class FlowHead(nn.Module):
    """Velocity of the next patch from [2 condition | 1 time | history | patch] tokens."""

    def __init__(self, latent, dim, ffn, heads, layers, history_free_layers, eps, factory, ops):
        super().__init__()
        self.dim, self.history_free_layers = dim, history_free_layers
        self.proj_in = ops.Linear(latent, dim, **factory)
        self.history_in = ops.Linear(latent, dim, **factory)
        self.time1 = ops.Linear(dim, dim, **factory)
        self.time2 = ops.Linear(dim, dim, **factory)
        self.time_shift = nn.Parameter(torch.empty(dim, **factory))  # step-size embedding of a zero step, always the same
        self.history_mean = nn.Parameter(torch.empty(latent, device=factory["device"], dtype=torch.float32))
        self.history_std = nn.Parameter(torch.empty(latent, device=factory["device"], dtype=torch.float32))
        self.blocks = nn.ModuleList(Block(dim, ffn, heads, heads, False, eps, factory, ops) for _ in range(layers))
        self.norm = ops.RMSNorm(dim, eps=eps, **factory)
        self.proj_out = ops.Linear(dim, latent, **factory)

    def time_tokens(self, t, dtype):
        """[N] times to [N, D] tokens, computed once per run."""
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(10000) / (half - 1)))
        angles = 1000 * t.float()[:, None] * freqs
        x = torch.cat((angles.sin(), angles.cos()), dim=-1).to(dtype)
        x = self.time2(F.silu(self.time1(x)))
        return x + comfy.ops.cast_to_input(self.time_shift, x)

    def history_tokens(self, history, valid, noise, amount, dtype):
        """Noised history embedded for every solver step at once: [E, B, H, D]. Invalid frames are zero latents."""
        mean, std = (comfy.ops.cast_to_input(p, history) for p in (self.history_mean, self.history_std))
        keep = (1 - amount.square()).sqrt()
        noisy = history * keep + mean * (1 - keep) + noise * std * amount
        return self.history_in((noisy * valid).to(dtype))

    def forward(self, x, condition, time, history, rope, mask, ones):
        """x [B, P, latent] FP32, condition [B or 2B, 2, D]. Twice the batch means the second half runs unconditioned."""
        b, p, _ = x.shape
        patch = self.proj_in(x.to(condition.dtype))
        rest = torch.cat((time.expand(b, 1, -1), history, patch), dim=1)
        tokens = torch.cat((condition, rest if len(condition) == b else rest.repeat(2, 1, 1)), dim=1)
        for i, block in enumerate(self.blocks):
            tokens = block(tokens, rope, ones, mask=mask if i < self.history_free_layers else None,
                           rows=slice(-p, None) if i + 1 == len(self.blocks) else None)
        return self.proj_out(self.norm(tokens)).float()


class Groova(nn.Module):
    def __init__(self, config, device=None, dtype=None, operations=comfy.ops.manual_cast):
        super().__init__()
        ops, factory, c = operations, {"device": device, "dtype": dtype}, config
        lm, enc, flow, eps = c["lm"], c["encoder"], c["flow"], c["eps"]
        dim = lm["dim"]
        self.config, self.dtype = c, dtype
        self.base = LanguageModel(dim, lm["ffn"], lm["heads"], lm["kv_heads"], lm["layers"], lm["theta"], eps, factory, ops)
        self.residual = LanguageModel(dim, lm["ffn"], lm["heads"], lm["kv_heads"], lm["residual_layers"], None, eps, factory, ops)
        self.encoder = Encoder(c["latent"], enc["dim"], enc["ffn"], enc["heads"], enc["layers"], eps, factory, ops)
        self.flow = FlowHead(c["latent"], flow["dim"], flow["ffn"], flow["heads"], flow["layers"], flow["history_free_layers"], eps, factory, ops)
        self.encoder_to_lm = ops.Linear(enc["dim"], dim, **factory)
        self.fusion = ops.Linear(2 * dim, dim, **factory)
        self.base_to_flow = ops.Linear(dim, flow["dim"], **factory)
        self.residual_to_flow = ops.Linear(dim, flow["dim"], **factory)
        self.fsq_in = ops.Linear(dim, c["fsq_dim"], **factory)
        self.fsq_out = ops.Linear(c["fsq_dim"], dim, **factory)
        self.stop1 = ops.Linear(dim, dim, **factory)
        self.stop2 = ops.Linear(dim, 2, bias=False, **factory)

    def quantize(self, x):
        """Scalar quantizer between the base and the residual language model."""
        scale = self.config["fsq_scale"]
        return self.fsq_out(torch.round(torch.tanh(self.fsq_in(x)) * scale) / scale)

    def stop(self, hidden):
        return self.stop2(F.silu(self.stop1(hidden))).float().argmax(-1)


class TextHead(nn.Module):
    """Vocabulary logits, used only while composing an ABC score."""

    def __init__(self, dim, vocab, device=None, dtype=None, operations=comfy.ops.manual_cast):
        super().__init__()
        self.proj = operations.Linear(dim, vocab, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.proj(x)
