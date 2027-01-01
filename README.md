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

Download the INT8 file (3.5 GB) from [NidAll/GroovaMusic-INT8-ConvRot-ComfyUI](https://huggingface.co/NidAll/GroovaMusic-INT8-ConvRot-ComfyUI), from the `ComfyUI` folder:

```sh
hf download NidAll/GroovaMusic-INT8-ConvRot-ComfyUI groovamusic_int8_convrot.safetensors --local-dir models/diffusion_models
```

Open `workflows/text_to_song.json`, or `workflows/score_then_song.json` to plan the melody first. No Python packages to install. Built against ComfyUI 0.50.0 and comfy-kitchen 0.2.45.

## Nodes

- **Load GroovaMusic**: one file with the language models, flow head, decoder and tokenizer.
- **GroovaMusic Compose Score**: writes the song as ABC notation before any audio exists. The score is plain text, so you can change a chord and generate again.
- **GroovaMusic Generate**: the model decides where a song ends and `max_seconds` only caps it. `batch_size` makes variations with the seeds `seed`, `seed + 1`, and so on.
- **GroovaMusic Decode**: latents to audio, one output per song.

Lyrics take one sung phrase per line, with section tags such as `[verse]` and `[chorus]`.

## Sampler

The flow head runs once per step for every 160 ms of audio, so steps are most of the cost. Distance from a 64-step solution, FP32 weights, 720 frames from three prompts:

| Sampler | Model evaluations | Mean error | 95th percentile |
| --- | ---: | ---: | ---: |
| `euler`, 40 steps (reference) | 39 | 6.7% | 8.2% |
| `multistep`, 8 steps | 8 | 3.9% | 5.1% |
| **`multistep`, 12 steps (default)** | **12** | **2.0%** | **2.6%** |
| `multistep`, 20 steps | 20 | 0.8% | 1.0% |

The original time grid takes its largest steps near the data, where the same step is about 50 times less accurate. `multistep` shrinks them there and reuses the previous evaluation for second-order accuracy. Lower error means closer to what the model defines. No listening test has been done. `euler` with 40 steps reproduces the reference.

## What makes it light

- A whole frame is one CUDA graph: every solver step, the patch encoder and both language model steps. Python launches it once per 160 ms and reads the stop flag one frame late, so the GPU does not wait.
- All transformer projections are INT8 ConvRot-256. Norm, SwiGLU and residual run inside the INT8 kernel, and parallel projections are merged into one.
- KV caches have a fixed size and are allocated once per run. The prompt is computed once and shared by all songs of a batch.
- Time embeddings and noised history are computed for all steps at once. The last flow block computes only the four tokens that are read.
- The 467 MB text embedding stays on disk. The score head loads only while composing.
- The decoder runs in FP32, because 127 anti-aliasing filters in series turn rounding into a level error. Against the published FP32 weights it is 67 dB down, where the 16-bit weights of the original pipeline give 28 dB.
- Songs decode in windows of 26 s, or 6 s when less than 1.2 GB of VRAM is free. Windows overlap by the 31 latent frames the decoder's filters can reach, so the joins are seamless.

A seed gives the same noise alone, in a batch and on any GPU.

## Convert it yourself

```sh
hf download inclusionAI/GroovaMusic --local-dir GroovaMusic
python scripts/quantize.py --model GroovaMusic --format int8 --output groovamusic_int8_convrot.safetensors
```

`--format bf16` writes the unquantized version. To fit the INT8 weights to real activations, run `scripts/calibrate.py` on the BF16 file and pass its output as `--moments`.

## Speed

RTX A6000 48 GB, PyTorch 2.16.0+cu132. Inside ComfyUI, from Run to finished audio with the model loaded, median of three runs:

| Songs | Sampler | INT8 | BF16 |
| ---: | --- | ---: | ---: |
| 1 | `multistep`, 12 steps | **4.4x real time** | 3.4x |
| 1 | `euler`, 40 steps | 1.7x | 1.3x |
| 4 | `multistep`, 12 steps | 9.7x | |

Peak memory on the whole card, ComfyUI included: 4.2 GiB for INT8, 6.5 GiB for BF16.

Generation alone, without decoding, 220 frames:

| | Songs | Time per frame | Speed | Peak memory |
| --- | ---: | ---: | ---: | ---: |
| Original pipeline, BF16, 40 steps | 1 | 148 ms | 1.1x | 6.5 GB |
| INT8, `euler`, 40 steps | 1 | 94 ms | 1.7x | 2.6 GB |
| INT8, 12 steps | 1 | 33 ms | 4.9x | 2.6 GB |
| INT8, 12 steps | 4 | 44 ms | 14.6x | 2.7 GB |
| INT8, 12 steps | 16 | 96 ms | 26.8x | 2.9 GB |
| BF16, `euler`, 40 steps | 1 | 121 ms | 1.3x | 5.1 GB |
| BF16, 12 steps | 1 | 43 ms | 3.8x | 5.1 GB |
| BF16, 12 steps | 4 | 58 ms | 11.0x | 5.1 GB |
| BF16, 12 steps | 16 | 149 ms | 17.2x | 5.3 GB |

One song with INT8 takes 4.5 times less time than the original pipeline. The original ran 250 frames with its native backend and without the optional flash-attn package, which may make it faster. Its peak includes its decoder.

To measure your GPU, open ComfyUI and run this. It unloads whatever model is loaded first:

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
