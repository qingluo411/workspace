"""An incomplete set or high-margin errors must not silently pass qualification."""

import json
import math

import pytest
from acceptance import assess, verify_accuracy


def test_incomplete_set(tmp_path):
    with pytest.raises(ValueError, match="missing or extra"):
        verify_accuracy(tmp_path)


def sample(nerrors=0, mae=0.05, margin=0.125):
    return [
        {
            "long": i % 4 == 3,
            "logprob_abs": mae,
            "hit": i >= nerrors,
            "top5": True,
            "relative": 0.05,
            "margin": margin,
        }
        for i in range(100)
    ]


def test_unchanged_thresholds():
    assert assess(sample(1))["numerical_gate"]
    assert not assess(sample(2))["numerical_gate"]
    assert not assess(sample(1, 0.05000001))["numerical_gate"]
    value = assess(sample(1, 0.01, 1.0))
    assert value["numerical_gate"] and value["needs_high_margin_review"]
    assert (value["all"]["high_margin"], value["long"]["high_margin"]) == (1, 0)
    with pytest.raises(ValueError):
        assess(sample(mae=math.nan))


def test_fixed_batch_and_shape_differences():
    from batch_stability import evaluate

    single = {"ids": [1, 2], "stop": "length"}
    changed = {"ids": [1, 5], "stop": "length"}
    rows = [["single", ["a"], [single]]]
    for i in range(3):
        for name, width in enumerate([4, 4, 4, 4, 2]):
            batch = [single] * width
            if name == 0 or (name == 1 and i == 1):
                batch[1] = changed
            rows.append([str(name), ["a"] * width, batch])
    result = evaluate(rows)
    assert result["counts"] == {
        "single": 54,
        "repeat": 36,
        "single_wrong": 4,
        "repeat_wrong": 1,
    }
    assert all(d["step"] == 1 for d in result["differences"])


@pytest.mark.parametrize("corrupt", [False, True])
def test_http_stability_checks_prompt_and_generation(tmp_path, corrupt):
    import json

    from batch_stability import run_http

    cases = tmp_path / "R1-retrieval"
    cases.mkdir()
    (cases / "cases.json").write_text(json.dumps([{}, {"ids": list(range(3968))}]))
    run = tmp_path / "http"
    run.mkdir()

    def complete(endpoint, payload):
        assert endpoint == "/v1/completions" and payload["return_token_ids"]
        assert payload["temperature"] == 0 and payload["ignore_eos"]
        seq = payload["prompt"]
        return {
            "usage": {"completion_tokens": 8},
            "choices": [
                {
                    "prompt_token_ids": seq[1:] if corrupt else seq,
                    "token_ids": [len(seq)] * payload["max_tokens"],
                    "finish_reason": "length",
                }
            ],
        }

    if corrupt:
        with pytest.raises(AssertionError):
            run_http(run, complete)
        assert not (run / "batch-stability.json").exists()
        return
    run_http(run, complete)
    rows = [
        json.loads(s) for s in (run / "batch-stability.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 22 and sum(len(r[1]) for r in rows) == 61
    assert all(
        [int(n) for n in names] == [r["ids"][0] for r in values]
        for _, names, values in rows
    )
    result = json.loads((run / "batch-stability.json").read_text())
    assert result["counts"] == {"single": 54, "repeat": 36}
    assert result["differences"] == []


def test_t2_diagnostic_cli(tmp_path, monkeypatch):
    import sys

    import acceptance

    monkeypatch.setattr(
        acceptance,
        "verify_accuracy",
        lambda path: {
            "numerical_gate": False,
            "needs_high_margin_review": True,
            "all": {},
        },
    )
    args = ["acceptance.py", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    acceptance.main()
    result = json.loads((tmp_path / "accuracy-check.json").read_text())
    assert result["t2_role"] == "diagnostic"
    assert result["task_quality"] == "not_evaluated"
    monkeypatch.setattr(sys, "argv", args + ["--legacy-t2-gate"])
    with pytest.raises(SystemExit) as e:
        acceptance.main()
    assert e.value.code == 2
