"""Component 15: replay-guarded distillation."""
import json
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from goated.components.replay_guard import ReplayGuard, block_of, dots, param_blocks
from goated.config import load_config, validate
from goated.models.segmenter import Segmenter
from pathlib import Path

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
SPEC = {"encoder": "tiny", "tiny_width": 8, "width": 16, "aspp_rates": [2, 4]}
HP = {"when": "conflict", "action": "project", "scope": "block", "guard_pseudo": False, "ref_momentum": 0.0,
      "random_rate": 0.5, "log_every": 1}


class Scaler:
    """Stand-in for GradScaler on the CPU."""
    def __init__(self, s=1.0):
        self.s = s
    def scale(self, x):
        return x * self.s
    def is_enabled(self):
        return True
    def get_scale(self):
        return self.s


def setup(seed=0):
    torch.manual_seed(seed)
    m = Segmenter(SPEC, 4).train()
    x = torch.randn(4, 3, 32, 64)
    lg = m(x)
    y = torch.randint(0, 4, (4, *lg.shape[-2:]))
    # KD pulls the logits the opposite way of replay on the same images: a guaranteed conflict
    replay = F.cross_entropy(lg, y)
    kd = -0.7 * replay + 0.1 * lg.pow(2).mean()
    return m, kd, replay, 0.3 * lg.mean()


def raw(m, *losses):
    P = param_blocks(m)[0]
    return [[torch.zeros_like(p) if g is None else g for g, p in
             zip(torch.autograd.grad(l, P, retain_graph=True, allow_unused=True), P)] for l in losses]


def run(m, losses, scale=1.0, **hp):
    g = ReplayGuard(m, {**HP, **hp})
    g.start_stage("s")
    g.backward(*losses, Scaler(scale), 1)
    return g, [p.grad / scale for p in g.params]


def test_projection_matches_formula_and_removes_the_conflict():
    m, *L = setup()
    kd, r, o = raw(m, *L)
    g, got = run(m, L)
    assert g.blocks == ["low", "high", "decoder", "classifier"]
    assert (dots(kd, r, g.groups) < 0).all()
    for idx in g.groups:
        c = sum((kd[i] * r[i]).sum() for i in idx) / sum((r[i] ** 2).sum() for i in idx)
        for i in idx:
            assert torch.allclose(got[i], kd[i] - c * r[i] + r[i] + o[i], atol=1e-6, rtol=1e-4)
    guarded = [x - b - c for x, b, c in zip(got, r, o)]
    assert (dots(guarded, r, g.groups).abs() < 1e-4 * dots(r, r, g.groups)).all()     # orthogonal to replay now
    assert all(row["act_rate"] == 1 and row["conflict_rate"] == 1 for row in g.rows)


def test_never_and_no_conflict_equal_plain_training():
    m, kd, r, o = setup()
    plain = [sum(t) for t in zip(*raw(m, kd, r, o))]
    m2, *L = setup()
    for a, b in zip(run(m2, L, when="never")[1], plain):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-4)
    m3, kd, r, o = setup()
    plain = [sum(t) for t in zip(*raw(m3, 0.5 * r, r, o))]
    g, got = run(m3, (0.5 * r, r, o))                                  # aligned: a = 1, nothing removed
    assert all(row["act_rate"] == 0 and row["cos_mean"] > 0.999 for row in g.rows)
    for a, b in zip(got, plain):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-4)


def test_drop_removes_all_of_kd():
    m, *L = setup()
    _, r, o = raw(m, *L)
    for a, x, y in zip(run(m, L, action="drop")[1], r, o):
        assert torch.allclose(a, x + y, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("m_", [0.0, 0.9])
def test_amp_scale_does_not_change_the_update(m_):
    a_, *La = setup()
    b_, *Lb = setup()
    ga, a = run(a_, La, ref_momentum=m_)
    gb, b = run(b_, Lb, scale=2.0 ** 12, ref_momentum=m_)
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-6, rtol=1e-3)
    assert ga.rows[0]["kd_norm"] == pytest.approx(gb.rows[0]["kd_norm"], rel=1e-3)


def test_running_average_is_bias_corrected():
    """After one step the average equals that step's g_R, so the update is the same as without it."""
    a_, *La = setup()
    b_, *Lb = setup()
    for x, y in zip(run(a_, La)[1], run(b_, Lb, ref_momentum=0.9)[1]):
        assert torch.allclose(x, y, atol=1e-6, rtol=1e-3)


def test_random_control_copies_the_rate_of_a_conflict_run(tmp_path):
    f = tmp_path / "guard_summary.json"
    rate = {"low": 1.0, "high": 0.0, "decoder": 1.0, "classifier": 0.0}
    f.write_text(json.dumps({"stages": {"s": {b: {"act_rate": v} for b, v in rate.items()}}}))
    m, *L = setup()
    state = torch.get_rng_state()
    g, _ = run(m, L, when="random", random_rate=str(f))
    assert {r["block"]: r["act_rate"] for r in g.rows} == rate
    assert torch.equal(state, torch.get_rng_state())                   # data sampling is untouched
    with pytest.raises(FileNotFoundError):
        ReplayGuard(m, {**HP, "when": "random", "random_rate": str(tmp_path / "missing.json")})


def test_overflowed_amp_step_reaches_the_scaler_and_is_not_logged():
    m, kd, r, o = setup()
    g, got = run(m, (kd * float("inf"), r, o))
    assert not all(torch.isfinite(x).all() for x in got) and g.rows == []


def test_graph_is_freed_after_the_step():
    m, *L = setup()
    run(m, L)
    with pytest.raises(RuntimeError):
        L[2].backward()


def test_blocks_of_the_real_student_cover_every_trainable_parameter():
    s = Segmenter({**SPEC, "encoder": "resnet18", "pretrained": False, "output_stride": 32, "frozen_stages": 1}, 4)
    params, blocks, groups = param_blocks(s)
    assert set(blocks) == {"layer2", "layer3", "layer4", "decoder", "classifier"}
    assert sorted(i for g in groups for i in g) == list(range(len(params)))
    assert block_of("classifier.weight") == "classifier" and block_of("aspp.project.0.weight") == "decoder"


@pytest.mark.parametrize("sets", [
    ["components.exemplar_replay=false"], ["hparams.guard.when=always"], ["hparams.guard.ref_momentum=1.0"],
    ["hparams.guard.random_rate=1.5"]])
def test_invalid_guard_settings_rejected(sets):
    validate(load_config(SMOKE, ["components.replay_guard=true"]))
    with pytest.raises(ValueError):
        validate(load_config(SMOKE, ["components.replay_guard=true", *sets]))
