"""GroovaMusic for ComfyUI: full songs from a style and lyrics, with INT8 ConvRot weights and whole-frame CUDA graphs."""


async def comfy_entrypoint():
    from .groovamusic.nodes import GroovaMusicExtension
    return GroovaMusicExtension()
