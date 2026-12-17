"""CPU guards for the reference interventions, scoring and isolated alternatives."""

import json
from types import SimpleNamespace

import pytest
import torch
from acceptance import verify_accuracy
from m5_device import (
    eligible,
    exact_mix,
    expand_groups,
    forced,
    refined_norm,
    separated_silu,
    window,
)
from m5_paths import compare_routes, decode_weights, diff, low
from m5_report import eos_flags, indexed, rows_for, summarize, transitions
from m5_walk import head_check
from torch.nn import functional as F


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        ("all", (0, 10)),
        ("prompt", (0, 6)),
        ("past", (0, 5)),
        ("decode", (6, 10)),
        ("scored", (5, 10)),
    ],
)
def test_boundaries(phase, expected):
    assert window(0, 10, 6, phase) == expected
    chunks = [(0, 2), (2, 6), (6, 7), (7, 10)]
    assert [i for a, b in chunks for i in range(*window(a, b, 6, phase))] == list(
        range(*expected)
    )


def test_selection_must_include_every_strictly_higher_score():
    # 1..7 are tied exactly at the boundary together with 8 and 9.
    scores = torch.tensor([[4.0] + [2.0] * 9 + [1.0]] * 3)
    ref = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 8], [1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 2, 3, 4, 5, 6, 10]]
    )
    actual = low(scores)
    assert actual[0].tolist() == list(range(8))
    assert eligible(scores, ref, "tie").tolist() == [True, False, False]
    assert eligible(scores, ref, "cross").tolist() == [False, True, True]
    masked = forced(scores, ref)
    assert torch.equal(scores.gather(1, ref), masked.gather(1, ref))
    assert not diff(low(masked), ref).any()
    info = compare_routes(scores, actual, masked, ref)
    assert info["both_sets_allowed_by_ref_only"].tolist() == [True, False, False]
    assert info["distinct"].tolist() == [False, True, True]
    assert not diff(ref, ref.flip(1)).any()
    with pytest.raises(ValueError):
        eligible(scores, ref, "unknown")


def test_unique_scores_not_counted_as_tie():
    x = torch.arange(12).view(1, -1).float()
    assert not eligible(x, low(x), "tie").any()
    assert not eligible(x, low(x), "cross").any()


def test_decode_scratch():
    x = torch.zeros((3, 8), dtype=torch.float32)
    x.view(torch.bfloat16)[:, ::2] = 0.125
    assert torch.equal(decode_weights(x), torch.full_like(x, 0.125))
    x[0, 0] = 1
    with pytest.raises(ValueError, match="high halves"):
        decode_weights(x)
    with pytest.raises(ValueError, match="invalid weights"):
        decode_weights(torch.zeros_like(x))


def test_qsa_groups_and_tails():
    groups = torch.arange(512, dtype=torch.int16)[None].repeat(4, 1)
    ids = expand_groups(groups, 2051)
    assert ids.shape == (4, 2051)
    assert ids[:, :2048].eq(torch.arange(2048)).all()
    assert ids[:, 2048:].tolist() == [
        [-1, -1, -1],
        [2052, -1, -1],
        [2052, 2053, -1],
        [2052, 2053, 2054],
    ]
    for bad in (-1, 0, 513):
        x = groups.clone()
        x[0, -1] = bad
        with pytest.raises(ValueError):
            expand_groups(x, 2051)
    with pytest.raises(ValueError):
        expand_groups(groups[:, :510], 2051)


def test_qualification_cannot_use_oracles(tmp_path):
    for text in (
        "Q_ROUTE_REPLAY=1",
        "Q_M5_STUDY=route",
        "Q_M5_STUDY=candidate",
        "Q_REFERENCE_ROUTES=ref",
    ):
        (tmp_path / "env").write_text(text)
        with pytest.raises(ValueError, match="diagnostic"):
            verify_accuracy(tmp_path)
    (tmp_path / "env").unlink()
    (tmp_path / "intervention-2.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="intervention"):
        verify_accuracy(tmp_path)


def test_teacher_and_argmax_are_distinct():
    scores = torch.tensor([[2.0, 2.0, 1.0, 0.0, 0.0]]).repeat(32, 1)
    labels = [1] * 32
    out = scores.clone()
    out[0, 1] = 3
    rows = rows_for("0-00", labels, scores, out, {1}, False)
    assert not rows[0]["hit"] and rows[0]["tie_hit"] and rows[0]["gold"] == 0
    assert rows[0]["target"] == 1 and rows[1]["after_stop"]
    assert not rows[0]["after_stop"]
    assert eos_flags([7, 8, 9, 10], {8, 9}) == [False, False, True, True]
    assert eos_flags([0, 0], {1}) == [False, False]
    stats = summarize(rows)
    assert stats["other_max"] == stats["wrong"] == 1 and stats["target_ne_gold"] == 32
    source = indexed(rows, ["0-00"])
    after = indexed([dict(r, hit=True) for r in rows], ["0-00"])
    assert transitions(source, after)["fixed"] == 1
    after["0-00_04"]["target"] = 0
    with pytest.raises(ValueError, match="reference"):
        transitions(source, after)
    with pytest.raises(ValueError, match="keys"):
        indexed(rows[:-1] + [rows[0]], ["0-00"])
    with pytest.raises(ValueError, match="teacher"):
        rows_for("0-00", [4] * 32, scores, out, {1}, False)


def test_same_input_head_replay():
    w = torch.eye(16, dtype=torch.bfloat16)
    a, b = w[0].clone(), w[1].clone()
    rec = head_check(w, a, b, a, b)
    assert rec["same_input_cpu"]["top1"] == rec["observed"]["top1"] == 1
    assert rec["ref_fp64"]["gap"] == 1 and rec["same_input_fp64"]["gap"] == -1
    with pytest.raises(ValueError, match="reproduce"):
        head_check(w, b, b, a, b)


def test_separate_activation_does_not_repeat_state_update():
    events = []

    def op(x, flag):
        events.append(flag)
        return x

    f = separated_silu(op)
    x = torch.arange(8).bfloat16()
    assert torch.equal(f(x, True), F.silu(x))
    with pytest.raises(ValueError):
        f(x, False)
    assert events == [False]


def test_residual_mean_and_norm():
    rng = torch.Generator().manual_seed(15)

    def values(*s):
        return torch.randn(*s, generator=rng).bfloat16()

    x = values(3, 8192)
    cfg = SimpleNamespace(group_size=2048, weight=values(8192), variance_epsilon=1e-6)
    norm = refined_norm(cfg, x)
    z = x.float().reshape(-1, 4, 2048)
    expected = (
        (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).flatten(-2)
        * (1 + cfg.weight.float())
    ).bfloat16()
    assert (norm.float() - expected.float()).norm() / expected.float().norm() < 1e-3
    layer = SimpleNamespace(
        hc_count=4,
        hidden_size=2048,
        _normalize=lambda _: norm,
        input_mix_weight_down=SimpleNamespace(weight=values(2, 8192)),
        input_mix_weight_up=SimpleNamespace(weight=values(8192, 2)),
    )
    mix, (h, r) = exact_mix(layer, x)
    gate = F.linear(
        F.silu(F.linear(norm, layer.input_mix_weight_down.weight) / 4),
        layer.input_mix_weight_up.weight,
    ).sigmoid()
    assert torch.equal(mix, (norm * gate).unflatten(-1, (4, 2048)).mean(-2))
    assert h is x and r is norm
