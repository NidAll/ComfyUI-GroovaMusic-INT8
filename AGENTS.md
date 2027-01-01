# GroovaMusic node pack

Keep runtime code, nodes, workflows, conversion and tests in this folder. No ComfyUI core edits, no monkey-patching, no extra dependencies, no network calls at runtime.

- `groovamusic/model.py`: producer networks. `decoder.py`: waveform decoder. `sampler.py`: flow solver. `runtime.py`: loading, memory, CUDA graphs, frame loop. `nodes.py`: V3 nodes.
- `scripts/quantize.py` owns the key names and the folded constants. Change it together with `model.py` and `decoder.py`.
- Everything `Frames.step` calls runs inside one CUDA graph. No `.item()`, no Python branch on tensor values, no shape that changes between frames, and every state update in place.
- The first two frames run eagerly on the capture stream before the capture. They are real frames. Do not add a throwaway warmup.
- Noise comes from one CPU generator per song, so a seed gives the same song alone, in a batch and on any GPU. Keep it that way.
- Fused residuals need a real `residual_scale` vector on CUDA. Never fold those scales into weights.
- The decoder runs in FP32 and its filter stays FP32 in the file. 127 filters in series turn a rounded filter into an audible level error.
- Keep the projections between the networks, the scalar quantizer and the stop head in BF16.
- `tests/reference.py` writes the published equations out from upstream tensor names. Keep it independent of the pack.

Run `COMFYUI_PATH=... python -m pytest tests` with the ComfyUI interpreter after any change.
