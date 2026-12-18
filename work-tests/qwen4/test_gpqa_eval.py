"""Synthetic samples only. No GPQA data or model server is required."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests
from gpqa_eval import (
    check_capacity,
    check_response,
    digest,
    endpoint,
    generate,
    identity,
    merge_runs,
    metrics,
    parse_answer,
    prompt,
    validate_record,
)

CASES = [
    {
        "index": i,
        "record_id": f"case-{i}",
        "domain": "test",
        "subdomain": "test",
        "question": "Choose a color.",
        "choices": dict(zip("ABCD", ["red", "yellow", "green", "blue"], strict=True)),
        "answer": "C",
    }
    for i in range(3)
]
PROTOCOL = {"max_tokens": 2048, "shuffle_seed": 20}


def record(i, text="FINAL: C", stop="stop", *, error=False):
    response = {
        "content": text,
        "finish_reason": stop,
        "usage": {
            "completion_tokens": 2048,
            "prompt_tokens": 24,
            "total_tokens": 2072,
            "completion_tokens_details": {
                "reasoning_tokens": 2048 if not text else 200
            },
        },
    }
    pred = parse_answer(text) if not error else None
    return {
        **identity(CASES[i]),
        "error": "connection" if error else None,
        "predicted": pred,
        "correct": pred == "C",
        "output": text if not error else "",
        "response": None if error else response,
    }


def save(folder, rows, /, **meta):
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps({**PROTOCOL, "rows": len(rows), **meta})
    )
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


def test_output_budget_and_answer_accounting():
    rows = [record(0, "**FINAL: C**"), record(1, "FINAL: B"), record(2, "", "length")]
    score = metrics(rows)
    assert score["correct"] == score["wrong_choice"] == score["truncated_no_final"] == 1
    assert score["truncated_thinking_only"] == 1 and score["stopped_no_final"] == 0
    assert score["accuracy"] == 1 / 3
    assert score["wilson95"][0] < 1 / 3 < score["wilson95"][1]
    assert metrics([record(1, error=True)])["accuracy"] is None
    assert metrics([record(0, "A")])["stopped_no_final"] == 1


def test_repair_failed_http_only(tmp_path):
    base = save(
        tmp_path / "base", [record(0, "", "length"), record(1, error=True), record(2)]
    )
    sha = digest(base / "records.jsonl")
    patch = save(tmp_path / "patch", [record(1)], indices=[1], source_sha256=sha)
    assert metrics(merge_runs([base, patch], CASES, PROTOCOL))["correct"] == 2
    with pytest.raises(ValueError, match="unresolved"):
        merge_runs([base], CASES, PROTOCOL)
    bad = save(tmp_path / "bad", [record(0)], indices=[0], source_sha256=sha)
    with pytest.raises(ValueError, match="invalid replacement"):
        merge_runs([base, patch, bad], CASES, PROTOCOL)
    different = save(
        tmp_path / "other", [record(1)], indices=[1], source_sha256=sha, max_tokens=8192
    )
    with pytest.raises(ValueError, match="protocol"):
        merge_runs([base, different], CASES, PROTOCOL)


def test_prompt_score_and_response_integrity():
    assert prompt({**CASES[0], "answer": "B"}) == prompt(CASES[0])
    validate_record(record(0), CASES[0], 2048)
    for change in (
        {"answer": "B"},
        {"correct": False},
        {"prompt_sha256": "x"},
        {"record_id": "x"},
    ):
        with pytest.raises(ValueError):
            validate_record({**record(0), **change}, CASES[0], 2048)
    with pytest.raises(ValueError, match="abnormal"):
        check_response(record(0, "!!！！！")["response"], 2048)
    with pytest.raises(ValueError, match="prompt length"):
        check_response(record(0)["response"], 2048, 25)


def test_context_preflight():
    session = Mock()
    session.post.return_value.json.return_value = {"count": 2827, "max_model_len": 4096}
    with pytest.raises(ValueError, match="exceeds context"):
        check_capacity(session, "http://localhost:8080/v1", "m", CASES, 2048)
    assert session.post.call_args.args[0] == "http://localhost:8080/tokenize"
    assert (
        endpoint("http://localhost:8080/v1/", "/v1/chat/completions")
        == "http://localhost:8080/v1/chat/completions"
    )


def test_connection_error_stops_loop(tmp_path):
    session = Mock()
    tokenized = Mock()
    tokenized.json.return_value = {"count": 123, "max_model_len": 4096}
    session.post.side_effect = [tokenized] * 3 + [
        requests.ConnectionError("disconnected")
    ]
    args = SimpleNamespace(
        url="http://localhost:8000", model="m", output=tmp_path, max_tokens=2048
    )
    with pytest.raises(requests.ConnectionError):
        generate(args, CASES, session, dict(PROTOCOL))
    assert session.post.call_count == 4
    assert (tmp_path / "interrupted.json").exists()
    assert not (tmp_path / "summary.json").exists()
    assert (tmp_path / "records.jsonl").read_text() == ""


def test_resume_keeps_previous_truncation_and_submits_only_missing(tmp_path):
    prefix = [record(0, "", "length"), record(1, "FINAL: B")]
    prior = save(tmp_path / "interrupted", prefix, rows=3, input_lengths=[24] * 3)
    dst = tmp_path / "after"
    dst.mkdir()
    args = SimpleNamespace(
        url="http://localhost:8000/v1", model="m", output=dst, max_tokens=2048
    )
    session = Mock()
    tokenize = Mock()
    tokenize.json.return_value = {"count": 24, "max_model_len": 4096}
    completion = Mock()
    completion.json.return_value = {
        "choices": [{"message": {"content": "FINAL: C"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 24, "completion_tokens": 4, "total_tokens": 28},
    }
    session.post.side_effect = [tokenize] * 3 + [completion]
    rows = generate(args, CASES, session, {**PROTOCOL, "rows": 3}, prior)
    assert session.post.call_count == 4 and rows[:2] == prefix
    assert session.post.call_args.args == ("http://localhost:8000/v1/chat/completions",)
    assert metrics(rows)["correct"] == 1
