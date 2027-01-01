"""ComfyUI V3 nodes: load, compose a score, generate latents, decode audio."""

import torch
from typing_extensions import override

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, IO

from .runtime import GroovaModel

Model = IO.Custom("GROOVA_MODEL")
CATEGORY = "audio/groovamusic"
FRAMES_PER_SECOND = 6.25
LYRICS = "[intro]\n\n[verse]\nStreetlights hum along the avenue\nEvery window holds a song for you\n\n[chorus]\nStay a little longer, let the night run slow\nWe have got a hundred miles to go\n\n[outro]"


def text_inputs():
    return [
        IO.String.Input("style", multiline=True, default="A warm indie pop song with soft electric guitar, steady drums and an intimate female voice.",
                        tooltip="Genre, mood, instruments, tempo, voice. One or two sentences."),
        IO.String.Input("lyrics", multiline=True, default=LYRICS,
                        tooltip="One line per sung phrase, with section tags: [intro] [verse] [chorus] [bridge] [outro]."),
    ]


class GroovaMusicLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GroovaMusicLoader", display_name="Load GroovaMusic", category=CATEGORY,
            description="Load a converted GroovaMusic checkpoint: language models, flow head, decoder and tokenizer in one file.",
            inputs=[IO.Combo.Input("model_name", options=folder_paths.get_filename_list("diffusion_models"))],
            outputs=[Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model_name) -> IO.NodeOutput:
        return IO.NodeOutput(GroovaModel(folder_paths.get_full_path_or_raise("diffusion_models", model_name)))


class GroovaMusicCompose(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GroovaMusicCompose", display_name="GroovaMusic Compose Score", category=CATEGORY,
            description="Optional planning step: write the melody and chords as ABC notation first. The score is plain text, so you can edit it.",
            inputs=[
                Model.Input("model"), *text_inputs(),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Float.Input("temperature", default=0.8, min=0.0, max=2.0, step=0.05, advanced=True, tooltip="0 always picks the likeliest note."),
                IO.Float.Input("top_p", default=0.95, min=0.05, max=1.0, step=0.01, advanced=True),
                IO.Int.Input("max_tokens", default=3000, min=16, max=8192, advanced=True, tooltip="Score and audio share 9000 positions."),
            ],
            outputs=[IO.String.Output(display_name="score")],
        )

    @classmethod
    def execute(cls, model, style, lyrics, seed, temperature=0.8, top_p=0.95, max_tokens=3000) -> IO.NodeOutput:
        progress = comfy.utils.ProgressBar(max_tokens)
        with mm.cuda_device_context(model.device):
            return IO.NodeOutput(model.compose(style, lyrics, seed, max_tokens, temperature, top_p, progress.update))


class GroovaMusicGenerate(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GroovaMusicGenerate", display_name="GroovaMusic Generate", category=CATEGORY,
            description="Generate complete songs. The model decides where a song ends, max_seconds only caps it.",
            inputs=[
                Model.Input("model"), *text_inputs(),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Float.Input("max_seconds", default=240.0, min=4.0, max=1400.0, step=1.0),
                IO.Int.Input("batch_size", default=1, min=1, max=32,
                             tooltip="Songs with the seeds seed, seed + 1, ... A GPU has room to spare with one song, so more songs cost little extra time."),
                IO.Combo.Input("sampler", options=["multistep", "euler"], default="multistep",
                               tooltip="multistep: 12 steps land closer to the exact solution than the 40 euler steps of the reference. Use euler with 40 to reproduce the reference."),
                IO.Int.Input("steps", default=12, min=4, max=200),
                IO.Float.Input("cfg", default=1.5, min=1.0, max=5.0, step=0.1, advanced=True, tooltip="1.5 is the reference. 1.0 turns guidance off."),
                IO.String.Input("score", multiline=True, optional=True, force_input=True, tooltip="ABC notation from GroovaMusic Compose Score."),
            ],
            outputs=[IO.Latent.Output(display_name="latent")],
        )

    @classmethod
    def execute(cls, model, style, lyrics, seed, max_seconds, batch_size, sampler, steps, cfg=1.5, score="") -> IO.NodeOutput:
        frames = max(1, round(max_seconds * FRAMES_PER_SECOND))
        progress = comfy.utils.ProgressBar(frames)
        with mm.cuda_device_context(model.device):
            songs = model.generate(style, lyrics, score or "", [seed + i for i in range(batch_size)], frames, steps, cfg, sampler, progress.update)
        samples = torch.nn.utils.rnn.pad_sequence(songs, batch_first=True).transpose(1, 2).contiguous()
        return IO.NodeOutput({"samples": samples, "lengths": [len(s) for s in songs], "type": "audio"})


class GroovaMusicDecode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GroovaMusicDecode", display_name="GroovaMusic Decode", category=CATEGORY,
            description="Latents to 48 kHz stereo, one audio output per song of the batch.",
            inputs=[
                Model.Input("model"), IO.Latent.Input("latent"),
                IO.Boolean.Input("normalize", default=True, advanced=True, tooltip="Scale each song to full peak level, as the reference does."),
            ],
            outputs=[IO.Audio.Output(display_name="audio", is_output_list=True)],
        )

    @classmethod
    def execute(cls, model, latent, normalize=True) -> IO.NodeOutput:
        samples = latent["samples"]
        lengths = latent.get("lengths", [samples.shape[-1]] * len(samples))
        progress, songs = comfy.utils.ProgressBar(sum(lengths)), []
        with mm.cuda_device_context(model.device):
            for song, length in zip(samples, lengths):
                wave = model.decode(song[:, :length].T, progress.update)
                peak = wave.abs().max()
                if normalize and peak > 1e-8:
                    wave /= peak
                songs.append({"waveform": wave[None], "sample_rate": 48000})
        return IO.NodeOutput(songs)


class GroovaMusicExtension(ComfyExtension):
    @override
    async def get_node_list(self):
        return [GroovaMusicLoader, GroovaMusicCompose, GroovaMusicGenerate, GroovaMusicDecode]
