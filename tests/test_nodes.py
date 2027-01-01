import asyncio
import json
from pathlib import Path

import pytest
import torch

import reference

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"


@pytest.fixture
def nodes():
    from groovamusic import nodes
    return nodes


def test_generate_and_decode_nodes(nodes, load):
    model = load()
    latent = nodes.GroovaMusicGenerate.execute(model, "a b", "c d", 1, 2.0, 2, "multistep", 4).args[0]
    assert latent["samples"].shape[:2] == (2, reference.LATENT) and latent["samples"].shape[2] == max(latent["lengths"])
    songs = nodes.GroovaMusicDecode.execute(model, latent).args[0]
    assert [s["waveform"].shape for s in songs] == [(1, 2, 6 * n) for n in latent["lengths"]]
    assert all(s["sample_rate"] == 48000 and abs(s["waveform"].abs().max() - 1) < 1e-6 for s in songs)


def test_schemas_and_workflows_agree(nodes):
    classes = {c.define_schema().node_id: c.define_schema() for c in asyncio.run(nodes.GroovaMusicExtension().get_node_list())}
    files = sorted(WORKFLOWS.glob("*-api.json"))
    assert files
    for file in files:
        graph = json.loads(file.read_text(encoding="utf-8"))
        for node in graph.values():
            if node["class_type"] in classes:
                inputs = {i.id: i for i in classes[node["class_type"]].inputs}
                assert set(node["inputs"]) <= set(inputs)
                assert {k for k, i in inputs.items() if not i.optional} <= set(node["inputs"]), file.name
