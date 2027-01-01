"""Run with the ComfyUI interpreter: COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests"""
import json
import os
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [os.environ.get("COMFYUI_PATH", str(ROOT.parents[1])), str(ROOT), str(ROOT / "scripts")]
sys.argv = sys.argv[:1]
from comfy.cli_args import args  # noqa: E402

args.cpu = args.cpu or not torch.cuda.is_available()
torch.set_num_threads(1)  # the test networks are tiny

import reference  # noqa: E402


@pytest.fixture(autouse=True)
def inference():
    with torch.inference_mode():
        torch.manual_seed(0)
        yield


@pytest.fixture(scope="session")
def upstream(tmp_path_factory):
    """A tiny GroovaMusic folder with random weights under the published names."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    root = tmp_path_factory.mktemp("upstream")
    for name in ("groova", "msvae"):
        (root / name).mkdir()
    torch.manual_seed(1)
    config, vocoder = reference.CONFIG, reference.VOCODER
    save_file(reference.random_producer(), root / "groova/model.safetensors")
    save_file(reference.random_decoder(), root / "msvae/model.safetensors")
    (root / "groova/config.json").write_text(json.dumps(config))
    (root / "msvae/vocoder.json").write_text(json.dumps(vocoder))
    (root / "groova/tokenizer_config.json").write_text(json.dumps({"groova_special_tokens": reference.TOKENS}))
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(["?", *"abcdefghijklmnopqrstuvwxyz"])}, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "groova/tokenizer.json"))
    return root


@pytest.fixture(scope="session")
def checkpoint(upstream, tmp_path_factory):
    import quantize
    folder = tmp_path_factory.mktemp("converted")

    def build(variant):
        path = folder / f"{variant}.safetensors"
        if not path.exists():
            quantize.write(*quantize.unify(upstream), str(path), variant, {})
        return str(path)
    return build


@pytest.fixture
def load(checkpoint):
    from groovamusic.runtime import GroovaModel
    return lambda variant="fp32": GroovaModel(checkpoint(variant), device=torch.device("cpu"), dtype=torch.float32)
