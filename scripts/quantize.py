"""Build one ComfyUI checkpoint from the upstream GroovaMusic folder.

    python scripts/quantize.py --model /path/to/inclusionAI/GroovaMusic --format int8 --output groovamusic_int8_convrot.safetensors

Formats: int8 (INT8 ConvRot-256 on every transformer projection and the score head), bf16, fp32.
With --moments, written by scripts/calibrate.py, the INT8 weights are fitted to real activations. Same file format.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

GROUP = 256
# The projections between the networks, the scalar quantizer, the stop head and all norms stay in BF16. They are a
# rounding error of the runtime, and everything passes through them.
QUANTIZE = re.compile(r"((base|residual|encoder|flow)\.blocks\.\d+\.(qkv|out|gate_up|down)|head\.proj)\.weight")
DECODER_DTYPE = {"int8": torch.float16, "bf16": torch.float16, "fp32": torch.float32}

NAMES = [
    (r"^(base|residual)_lm\._model\.", r"\1."), (r"^feat_encoder\.(encoder\.)?", "encoder."), (r"^feat_decoder\.estimator\.(decoder\.)?", "flow."),
    (r"\.layers\.", ".blocks."), (r"\.self_attn\.o_proj", ".out"), (r"\.self_attn\.", "."), (r"\.mlp\.down_proj", ".down"), (r"\.mlp\.", "."),
    (r"\.input_layernorm", ".norm1"), (r"\.post_attention_layernorm", ".norm2"),
    (r"^encoder\.in_proj", "encoder.proj_in"), (r"^encoder\.special_token", "encoder.query"),
    (r"^flow\.in_proj", "flow.proj_in"), (r"^flow\.cond_proj", "flow.history_in"), (r"^flow\.out_proj", "flow.proj_out"), (r"^flow\.time_mlp\.linear_", "flow.time"),
    (r"^enc_to_lm_proj", "encoder_to_lm"), (r"^fusion_concat_proj", "fusion"), (r"^lm_to_dit_proj", "base_to_flow"), (r"^res_to_dit_proj", "residual_to_flow"),
    (r"^fsq_layer\.(in|out)_proj", r"fsq_\1"), (r"^stop_proj", "stop1"), (r"^stop_head", "stop2"), (r"^abc_head", "head.proj"), (r"^base\.embed_tokens", "embed"),
]
MERGE = (("qkv", ("q_proj", "k_proj", "v_proj")), ("gate_up", ("gate_proj", "up_proj")))


def rename(name):
    for pattern, new in NAMES:
        name = re.sub(pattern, new, name)
    return name


def read(path):
    with safe_open(path, framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def producer(sd, config):
    """Rename, group parallel projections into tuples that become one matrix, and fold the constants. Nothing is rounded here."""
    sd = {rename(k): v for k, v in sd.items()}
    sd["encoder.query"] = sd["encoder.query"][0]
    # Without mean-velocity prediction the step-size embedding always sees zero: sin(0) and cos(0).
    shift = {k: sd.pop("flow.delta_time_mlp." + k).float() for k in ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")}
    zero = torch.cat((torch.zeros(len(shift["linear_1.bias"]) // 2), torch.ones(len(shift["linear_1.bias"]) // 2)))
    hidden = F.silu(F.linear(zero, shift["linear_1.weight"], shift["linear_1.bias"]))
    sd["flow.time_shift"] = F.linear(hidden, shift["linear_2.weight"], shift["linear_2.bias"])
    noise = config["dit_config"]["cfm_config"]
    for name in ("mean", "std"):
        sd[f"flow.history_{name}"] = torch.tensor(noise[f"history_noise_{name}"])
    for new, old in MERGE:
        for k in [k for k in sd if f".{old[0]}." in k]:
            sd[k.replace(old[0], new)] = tuple(sd.pop(k.replace(old[0], o)) for o in old)
    return sd


def decoder(sd):
    """Fold weight norm and the log-scale activation parameters, straight from the published FP32 values."""
    out = {}
    for k, v in sd.items():
        k = re.sub(r"^.*?decoder\.", "", k)
        if k.endswith("original1"):
            g = sd["decoder." + k[:-1] + "0"]
            out[k.replace("parametrizations.weight.original1", "weight")] = v * (g / v.flatten(1).norm(dim=1).view(-1, 1, 1))
        elif k.endswith("act.alpha"):
            out[k] = v.exp().view(-1, 1, 1)
        elif k.endswith("act.beta"):
            out[k.replace("beta", "gain")] = 1 / (v.exp() + 1e-9).view(-1, 1, 1)
        elif k.endswith("bias"):
            out[k] = v
        elif k.endswith("filter"):
            out["filter"] = v.flatten()
    names = [(r"^conv_pre", "conv_in"), (r"^conv_post", "conv_out"), (r"^activation_post\.act", "act_out"), (r"^ups\.(\d+)\.0", r"ups.\1"),
             (r"^resblocks\.(\d+)", lambda m: f"blocks.{int(m[1]) // 3}.{int(m[1]) % 3}"), (r"\.activations\.(\d+)\.act", r".acts.\1")]
    for pattern, new in names:
        out = {re.sub(pattern, new, k): v for k, v in out.items()}
    return {"decoder." + k: v for k, v in out.items()}


def describe(config, vocoder, tokens):
    """Everything the runtime needs to rebuild the networks."""
    lm, enc, dit = config["lm_config"], config["encoder_config"], config["dit_config"]
    if dit["dit_mean_mode"] or lm["no_rope"] or not config["residual_lm_no_rope"] or vocoder["use_tanh_at_final"] or vocoder["use_bias_at_final"]:
        raise ValueError("This GroovaMusic variant is not supported.")
    return {
        "version": 1, "eps": lm["rms_norm_eps"], "latent": config["feat_dim"], "patch": config["patch_size"], "history": dit["cond_history_patches"],
        "max_length": config["max_length"], "fsq_dim": config["scalar_quantization_latent_dim"], "fsq_scale": config["scalar_quantization_scale"],
        "history_noise": dit["cfm_config"]["history_noise_amax"] if dit["cfm_config"]["history_noise_enabled"] else 0.0,
        "lm": {"dim": lm["hidden_size"], "ffn": lm["intermediate_size"], "heads": lm["num_attention_heads"], "kv_heads": lm["num_key_value_heads"],
               "layers": lm["num_hidden_layers"], "residual_layers": config["residual_lm_num_layers"], "theta": lm["rope_theta"], "vocab": lm["vocab_size"],
               "text_vocab": lm["eos_token_id"]},  # control tokens start here
        "encoder": {"dim": enc["hidden_dim"], "ffn": enc["ffn_dim"], "heads": enc["num_heads"], "layers": enc["num_layers"], "theta": 10000.0},
        "flow": {"dim": dit["hidden_dim"], "ffn": dit["ffn_dim"], "heads": dit["num_heads"], "layers": dit["num_layers"], "theta": 10000.0,
                 "history_free_layers": dit["cond_free_layers"]},
        "decoder": {"latent": vocoder["num_mels"], "channels": vocoder["upsample_initial_channel"], "rates": vocoder["upsample_rates"],
                    "kernels": vocoder["upsample_kernel_sizes"], "res_kernels": vocoder["resblock_kernel_sizes"], "dilations": vocoder["resblock_dilation_sizes"][0]},
        "tokens": {k.removesuffix("_token"): v for k, v in tokens.items()},
    }


def unify(root):
    root = Path(root)
    config = json.loads((root / "groova/config.json").read_text(encoding="utf-8"))
    vocoder = json.loads(next((root / "msvae").glob("*.json")).read_text(encoding="utf-8"))
    tokens = json.loads((root / "groova/tokenizer_config.json").read_text(encoding="utf-8"))["groova_special_tokens"]
    state = producer(read(root / "groova/model.safetensors"), config) | decoder(read(root / "msvae/model.safetensors"))
    state["tokenizer"] = torch.frombuffer(bytearray((root / "groova/tokenizer.json").read_bytes()), dtype=torch.uint8)
    return state, describe(config, vocoder, tokens)


def rotate(x):
    from comfy_kitchen.backends.eager.quantization import rotate_int8_convrot_weight
    return rotate_int8_convrot_weight(x, GROUP)


def clip_search(rotated, steps=24):
    """Per-row scale with the lowest squared error, absmax included."""
    absmax = rotated.abs().amax(1, keepdim=True).clamp_min(1e-30) / 127
    best, error = absmax, torch.full_like(absmax, torch.inf)
    for ratio in torch.linspace(1.0, 0.6, steps).tolist():
        scale = absmax * ratio
        e = ((rotated / scale).round().clamp(-127, 127) * scale - rotated).square().sum(1, keepdim=True)
        best, error = torch.where(e < error, scale, best), torch.minimum(e, error)
    return best


def output_error(delta, moment):
    """Per-row squared error of the layer output on the calibration data."""
    return ((delta @ moment) * delta).sum(1, keepdim=True)


def fit(rotated, scale, moment, block=256, damping=0.01):
    """GPTQ: round one input column at a time and push its error into the columns that are still open."""
    k = rotated.shape[1]
    moment = moment.double()  # a few directions carry most of the energy, too much spread for FP32 factors
    moment.diagonal().add_(damping * moment.diagonal().mean())
    order = moment.diagonal().argsort(descending=True)
    factor = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(moment[order][:, order])), upper=True).float()
    w, q = rotated[:, order].clone(), torch.empty_like(rotated)
    for start in range(0, k, block):
        stop = min(start + block, k)
        losses = torch.empty(len(w), stop - start, device=w.device)
        for i in range(start, stop):
            q[:, i:i + 1] = (w[:, i:i + 1] / scale).round().clamp(-127, 127)
            losses[:, i - start] = (w[:, i] - q[:, i] * scale[:, 0]) / factor[i, i]
            w[:, i:stop] -= losses[:, i - start, None] * factor[i, i:stop]
        w[:, stop:] -= losses @ factor[start:stop, stop:]
    return q[:, order.argsort()]


def quantize(weight, moment=None):
    """(int8 weight, per-row scale, relative weight error). `moment` is E[x x^T] of the rotated layer input."""
    rotated = rotate(weight.float())
    scale = clip_search(rotated)
    q = (rotated / scale).round().clamp(-127, 127)
    if moment is not None:
        fitted = fit(rotated, scale, moment)
        better = output_error(fitted * scale - rotated, moment) < output_error(q * scale - rotated, moment)
        q = torch.where(better, fitted, q)
    return q.to(torch.int8).cpu(), scale.cpu(), ((q * scale - rotated).square().sum() / rotated.square().sum()).item()


def convert(state, variant, moments=None, device="cpu"):
    """Empties `state` on the way, so the memory-mapped source and the result never sit in RAM together."""
    dtype = torch.float32 if variant == "fp32" else torch.bfloat16
    out, layers, errors = {}, {}, {}
    for k in list(state):
        v = state.pop(k)
        v = torch.cat(v) if isinstance(v, tuple) else v
        if variant == "int8" and QUANTIZE.fullmatch(k):
            layer = k[:-len(".weight")]
            moment = None if moments is None else moments.pop(layer, None)
            out[k], out[layer + ".weight_scale"], errors[layer] = quantize(v.to(device), None if moment is None else moment.to(device))
            layers[layer] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": GROUP}
        elif k.startswith("decoder."):
            keep = re.search(r"(filter|alpha|gain)$", k)  # a few kilobytes, and the filter must keep its unit gain
            out[k] = v.float() if keep else v.to(DECODER_DTYPE[variant])
        else:
            out[k] = v if k.startswith("flow.history_mean") or k.startswith("flow.history_std") or not v.is_floating_point() else v.to(dtype)
    return {k: v.contiguous() for k, v in out.items()}, layers, errors


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def write(state, config, output, variant, sources, moments=None, device="cpu"):
    out, layers, errors = convert(state, variant, moments, device)
    metadata = {
        "format": "pt", "groova_config": json.dumps(config), "sources": json.dumps(sources),
        "license": "GroovaMusic Academic Research License: non-commercial academic research only. See LICENSE.txt in inclusionAI/GroovaMusic.",
        "modifications": f"Converted from inclusionAI/GroovaMusic: tensors renamed and merged, constants and weight norm folded, stored as {variant}"
                         f"{', INT8 weights fitted on calibration activations' if moments is not None else ''}.",
    }
    if layers:
        metadata["_quantization_metadata"] = json.dumps({"format_version": "1.0", "layers": layers})
        worst = max(errors, key=errors.get)
        print(f"{len(layers)} INT8 layers, relative weight error mean {sum(errors.values()) / len(errors):.2e}, worst {errors[worst]:.2e} ({worst})")
    save_file(out, output, metadata=metadata)
    print(f"{output}: {len(out)} tensors, {sum(v.nbytes for v in out.values()) / 1e9:.3f} GB")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="folder of inclusionAI/GroovaMusic")
    p.add_argument("--output", required=True)
    p.add_argument("--format", choices=DECODER_DTYPE, default="int8")
    p.add_argument("--moments", help="activation statistics from scripts/calibrate.py")
    args = p.parse_args()
    state, config = unify(args.model)
    sources = {n: sha256(Path(args.model) / n) for n in ("groova/model.safetensors", "msvae/model.safetensors")}
    moments = read(args.moments) if args.moments else None
    write(state, config, args.output, args.format, sources, moments, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
