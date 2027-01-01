# GroovaMusic for ComfyUI

Style and lyrics in, a complete stereo song out. This pack runs [inclusionAI's GroovaMusic](https://huggingface.co/inclusionAI/GroovaMusic) from one INT8 file.

```
style + lyrics ─► Compose Score (optional) ─► GroovaMusic Generate ─────────────► GroovaMusic Decode ─► Save Audio
                  melody and chords as         per 160 ms of audio, one CUDA graph:   48 kHz stereo
                  editable ABC text            language models ─► flow head ─► encoder
                                                     ▲                            │
                                                     └────────────────────────────┘
```

## Install

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/NidAll/ComfyUI-GroovaMusic-INT8
```

Put the converted checkpoint in `models/diffusion_models/` and open `workflows/text_to_song.json`, or `workflows/score_then_song.json` to plan the melody first. No Python packages to install. Built against ComfyUI 0.50.0 and comfy-kitchen 0.2.45.

The INT8 file is not published yet. Until then, [convert it yourself](#convert-it-yourself).

## Nodes

- **Load GroovaMusic**: one file with the language models, flow head, decoder and tokenizer.
- **GroovaMusic Compose Score**: writes the song as ABC notation before any audio exists. The score is plain text, so you can change a chord and generate again.
- **GroovaMusic Generate**: the model decides where a song ends and `max_seconds` only caps it. `batch_size` makes variations with the seeds `seed`, `seed + 1`, and so on.
- **GroovaMusic Decode**: latents to audio, one output per song.

Lyrics take one sung phrase per line, with section tags such as `[verse]` and `[chorus]`.

## Sampler

The flow head runs once per step for every 160 ms of audio, so steps are most of the cost. Distance from the exact solution of the same equation, on real weights:

| Sampler | Model evaluations | Error |
| --- | ---: | ---: |
| `euler`, 40 steps (reference) | 39 | 5.0% to 6.5% |
| `multistep`, 8 steps | 8 | 2.5% to 4.0% |
| **`multistep`, 12 steps (default)** | **12** | **1.5% to 2.2%** |
| `multistep`, 20 steps | 20 | 0.6% to 1.0% |

The original time grid takes its largest steps near the data, where the same step is about 50 times less accurate. `multistep` shrinks them there and reuses the previous evaluation for second-order accuracy. Measured in FP32 on two patches of one song. Lower error means closer to what the model defines, which is not the same as a listening test. `euler` with 40 steps reproduces the reference.

## What makes it light

- A whole frame is one CUDA graph: every solver step, the patch encoder and both language model steps. Python launches it once per 160 ms and reads the stop flag one frame late, so the GPU does not wait.
- All transformer projections are INT8 ConvRot-256. Norm, SwiGLU and residual run inside the INT8 kernel, and parallel projections are merged into one.
- KV caches have a fixed size and are allocated once per run. The prompt is computed once and shared by all songs of a batch.
- Time embeddings and noised history are computed for all steps at once. The last flow block computes only the four tokens that are read.
- The 467 MB text embedding stays on disk. The score head loads only while composing.
- The decoder runs in FP32, because 127 anti-aliasing filters in series turn rounding into a level error. Against the published FP32 weights it is 67 dB down, where the 16-bit weights of the original pipeline give 28 dB.

A seed gives the same noise alone, in a batch and on any GPU.

## Convert it yourself

```sh
hf download inclusionAI/GroovaMusic --local-dir GroovaMusic
python scripts/quantize.py --model GroovaMusic --format int8 --output groovamusic_int8_convrot.safetensors
```

`--format bf16` writes the unquantized version. To fit the INT8 weights to real activations, run `scripts/calibrate.py` on the BF16 file and pass its output as `--moments`.

## Speed

Not measured yet. To measure your GPU, open ComfyUI and run this. It unloads whatever model is loaded first:

```sh
python scripts/benchmark.py --seconds 60 --json result.json
```

## Tests

```sh
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests
```

Use the ComfyUI interpreter. They run on a CPU and need no weights. With `pytest-xdist`, add `-n 4`.

## License

Code: GPL-3.0. Weights, converted or not: GroovaMusic Academic Research License, **non-commercial academic research only, no production or hosted use, no training of other models**. Details in `NOTICE` and `licenses/`.
