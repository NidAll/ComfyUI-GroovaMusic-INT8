import math

import pytest
import torch
from safetensors.torch import load_file, save_file

import quantize as Q
import reference

STYLE, LYRICS = "a b c", "d e f g\nh i"


def relative(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("score,steps,cfg", [("", 12, 1.5), ("j k l", 9, 2.0)])
def test_song_matches_the_published_equations(upstream, load, score, steps, cfg):
    model = load()
    noise = model.noise([3], 14)
    ids = model.prompt_ids(STYLE, LYRICS, score) + [reference.TOKENS["audio_start_token"]]
    expected = reference.Reference(load_file(upstream / "groova/model.safetensors")).song(ids, noise[0], steps, cfg, 14)
    song, = model.generate(STYLE, LYRICS, score, [3], 14, steps=steps, cfg=cfg, sampler="euler")
    assert song.shape == expected.shape
    assert relative(song, expected) < 2e-4


def test_int8_stays_close(load):
    noise = load().noise([0], 12)
    exact, quantized = (load(v).generate(STYLE, LYRICS, "", [0], 12, steps=6, noise=noise)[0][:16] for v in ("fp32", "int8"))
    assert relative(quantized, exact) < 0.06


def test_batch_equals_single_songs(load):
    model = load()
    together = model.generate(STYLE, LYRICS, "", [5, 6, 7], 13, steps=5)
    for seed, song in zip((5, 6, 7), together):
        alone, = model.generate(STYLE, LYRICS, "", [seed], 13, steps=5)
        assert song.shape == alone.shape and relative(song, alone) < 2e-4


def test_guidance_off_runs_one_branch(load):
    model, rows = load(), []
    forward = type(model.patcher.model.flow).forward
    model.patcher.model.flow.forward = lambda x, c, *a: rows.append(len(c)) or forward(model.patcher.model.flow, x, c, *a)
    model.generate(STYLE, LYRICS, "", [0], 11, steps=4, cfg=1.0)
    assert set(rows) == {1}


def test_songs_are_cut_where_they_stop(load, monkeypatch):
    model = load()
    # song 0 stops at frame 11 (an earlier flag is ignored), song 1 at frame 14
    script = torch.zeros(20, 2, dtype=torch.int64)
    script[3, 0] = script[11, 0] = script[14, 1] = 1
    calls = iter(script)
    monkeypatch.setattr(model.patcher.model, "stop", lambda hidden: next(calls))
    a, b = model.generate(STYLE, LYRICS, "", [0, 1], 20, steps=4)
    assert (len(a), len(b)) == (12 * 4, 15 * 4)


def test_greedy_score_matches_the_uncached_language_model(upstream, load):
    model, ref = load(), reference.Reference(load_file(upstream / "groova/model.safetensors"))
    ids, tokens = model.prompt_ids(STYLE, LYRICS) + [reference.TOKENS["abc_start_token"]], []
    for _ in range(6):
        x = ref.sd["base_lm._model.embed_tokens.weight"][torch.tensor(ids + tokens)][None]
        logits = ref.linear("abc_head", ref.language_model("base_lm", x)[0, -1])
        allowed = [*range(27), *([reference.TOKENS["abc_end_token"]] if tokens else [])]
        tokens.append(allowed[logits[allowed].argmax()])
        if tokens[-1] == reference.TOKENS["abc_end_token"]:
            tokens.pop()
            break
    assert model.compose(STYLE, LYRICS, 0, max_tokens=len(tokens), temperature=0) == model.tokenizer.decode(tokens, skip_special_tokens=False)


def test_sampled_scores_follow_the_seed(load):
    model = load()
    a, b, c = (model.compose(STYLE, LYRICS, seed, max_tokens=12) for seed in (1, 1, 2))
    assert a == b != c


def test_prompt_that_leaves_no_room_is_rejected(load):
    with pytest.raises(ValueError, match="Shorten"):
        load().generate(STYLE, "a " * 195, "", [0], 50)


def test_decoder_matches_the_depthwise_original(upstream, load):
    z = torch.randn(1, reference.LATENT, 20)
    expected = reference.decode(load_file(upstream / "msvae/model.safetensors"), z)[0]
    net = load().decoder_patcher.model
    assert torch.allclose(net(z)[0], expected, atol=2e-5)


def test_windowed_decoding_is_seamless(load):
    net, z = load().decoder_patcher.model, torch.randn(230, reference.LATENT)
    assert torch.allclose(net.decode(z, core=60), net(z.T[None])[0], atol=2e-5)


def test_wrong_checkpoint_is_rejected_from_its_header(tmp_path):
    from groovamusic.runtime import read_header
    save_file({"embed.weight": torch.zeros(1)}, tmp_path / "x.safetensors")
    with pytest.raises(ValueError, match="quantize.py"):
        read_header(str(tmp_path / "x.safetensors"))


def test_quantizer_never_does_worse_than_absmax():
    w = torch.randn(64, 512) * torch.rand(64, 1)
    rotated = Q.rotate(w)
    absmax = rotated.abs().amax(1, keepdim=True) / 127
    plain = ((rotated / absmax).round() * absmax - rotated).square().sum()
    q, scale, error = Q.quantize(w)
    assert (q * scale - rotated).square().sum() <= plain and error < 1e-3


def test_fitting_lowers_the_output_error_on_correlated_inputs():
    basis = torch.randn(24, 512)
    x = torch.randn(4096, 24) @ basis + 0.05 * torch.randn(4096, 512)
    w, rotated_x = torch.randn(32, 512), Q.rotate(x)
    moment = rotated_x.T @ rotated_x / len(x)

    def output_error(moment):
        q, scale, _ = Q.quantize(w, moment)
        return (rotated_x @ (q * scale).T - x @ w.T).square().mean()

    assert output_error(moment) < 0.5 * output_error(None)


def test_calibration_covers_every_int8_layer_and_changes_nothing(upstream, load, tmp_path):
    import calibrate
    from groovamusic.runtime import GroovaModel
    model = load()
    plain = model.generate(STYLE, LYRICS, "", [1000, 1001], 11, steps=4)
    with torch.inference_mode(False):  # as the script runs it
        moments, counts = calibrate.collect(model, [{"style": STYLE, "lyrics": LYRICS, "score": True}], seconds=11 / 6.25, batch=2)
    after = model.generate(STYLE, LYRICS, "", [1000, 1001], 11, steps=4)
    assert all(torch.equal(a, b) for a, b in zip(plain, after))
    _, layers, _ = Q.convert(Q.unify(upstream)[0], "int8")
    assert set(moments) == set(layers) and min(counts.values()) > 0
    path = str(tmp_path / "fitted.safetensors")
    Q.write(*Q.unify(upstream), path, "int8", {}, moments)
    fitted = GroovaModel(path, device=torch.device("cpu"), dtype=torch.float32)
    noise = load().noise([0], 12)
    exact, song = (m.generate(STYLE, LYRICS, "", [0], 12, steps=6, noise=noise)[0][:16] for m in (load(), fitted))
    assert relative(song, exact) < 0.06


def test_schedule_is_the_reference_grid():
    from groovamusic.sampler import schedule
    grid = torch.linspace(1, 0, 41, dtype=torch.float64)
    grid = grid + torch.cos(math.pi / 2 * grid) - 1 + grid
    plan = schedule(40, "euler")
    assert len(plan) == 39 and torch.allclose(torch.tensor([p[0] for p in plan], dtype=torch.float64), grid[1:-1])
    assert [p[2] for p in plan].index(True) == 19  # step 21 of 40
    for steps in (4, 12, 40):
        plan = schedule(steps, "multistep")
        sizes = [p[1] for p in plan]
        assert len(plan) == steps and abs(plan[0][0] - grid[1]) < 1e-9 and abs(sum(sizes) - grid[1]) < 1e-9
        assert sizes == sorted(sizes, reverse=True)


def test_multistep_is_second_order():
    from groovamusic.sampler import schedule, solve
    goal = torch.randn(1, 4, 8)

    def error(steps, sampler):
        plan = schedule(steps, sampler)
        x = solve(lambda i, x: ((x - goal) * math.cos(3 * plan[i][0]), None), torch.ones(1, 4, 8), plan, 1, sampler)
        t = plan[0][0]
        return (x - (goal + (1 - goal) * math.exp(-math.sin(3 * t) / 3))).norm().item()

    assert error(40, "multistep") < 0.3 * error(20, "multistep")
    assert error(20, "multistep") < error(40, "euler")
