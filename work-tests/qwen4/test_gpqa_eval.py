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
    generation_protocol,
    identity,
    merge_runs,
    metrics,
    parse_answer,
    prompt,
    read_run,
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
        "choices": [
            {
                "message": {"content": "FINAL: C", "reasoning": "FINAL: B"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 24, "completion_tokens": 4, "total_tokens": 28},
    }
    session.post.side_effect = [tokenize] * 3 + [completion]
    rows = generate(args, CASES, session, {**PROTOCOL, "rows": 3}, prior)
    assert session.post.call_count == 4 and rows[:2] == prefix
    assert session.post.call_args.args == ("http://localhost:8000/v1/chat/completions",)
    assert metrics(rows)["correct"] == 1


def test_window_budget_and_early_length_stop():
    from gpqa_context import CONTEXT, check_item, preflight

    item = record(0, "", "length")
    item["max_tokens"] = CONTEXT - 24
    client = Mock()
    client.post.return_value.json.return_value = {"count": 24, "max_model_len": CONTEXT}
    assert preflight(client, "http://localhost:8000", CASES[:1], [item]) == [24]
    client.post.return_value.json.return_value["max_model_len"] = 32768
    with pytest.raises(ValueError, match="context"):
        preflight(client, "http://localhost:8000", CASES[:1], [item])
    with pytest.raises(ValueError, match="early length"):
        check_item(item, CASES[0], 24)
    item["response"]["usage"].update(
        completion_tokens=CONTEXT - 24,
        total_tokens=CONTEXT,
        completion_tokens_details={"reasoning_tokens": CONTEXT - 24},
    )
    check_item(item, CASES[0], 24)
    item["max_tokens"] -= 1
    with pytest.raises(ValueError, match="budget"):
        check_item(item, CASES[0], 24)


def test_shards_are_scored_in_frozen_order(tmp_path):
    from gpqa_context import CONTEXT, combine

    previous = [record(0), record(1, "", "length"), record(2, "FINAL: D")]
    updated = [record(0, "FINAL: A"), record(1), record(2)]
    protocol = generation_protocol(1234)
    sources = []
    for shard in (0, 1):
        dst = tmp_path / f"shard{shard}"
        dst.mkdir()
        indices = list(range(shard, 3, 2))
        meta = {
            **protocol,
            "shard": shard,
            "shards": 2,
            "indices": indices,
            "input_lengths": [24] * 3,
        }
        (dst / "manifest.json").write_text(json.dumps(meta))
        for i in indices:
            (dst / f"{i:03}.json").write_text(
                json.dumps(
                    {
                        **updated[i],
                        "max_tokens": CONTEXT - 24,
                        "response": {
                            **updated[i]["response"],
                            "id": f"resp{i}",
                            "reasoning": "FINAL: B",
                            "seed": 1234 + i,
                        },
                    }
                )
            )
        sources.append(dst)
    args = SimpleNamespace(
        output=tmp_path / "combined", combine=list(reversed(sources))
    )
    combine(args, CASES, previous, protocol)
    summary = json.loads((args.output / "summary.json").read_text())
    assert (summary["correct"], summary["gained"], summary["lost"]) == (2, 2, 1)
    assert [
        json.loads(line)["index"]
        for line in (args.output / "records.jsonl").read_text().splitlines()
    ] == [0, 1, 2]
    with pytest.raises(ValueError, match="different protocol"):
        combine(args, CASES, previous, generation_protocol(1235))
    args.combine = [sources[0]] * 2
    with pytest.raises(ValueError, match="duplicate"):
        combine(args, CASES, previous, protocol)


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_model_card_sampling_and_thinking_only_truncation(tmp_path, field):
    session = Mock()
    tokenized = Mock()
    tokenized.json.return_value = {"count": 24, "max_model_len": 65536}
    reply = Mock()
    reasoning = "开头\nFINAL: C\n" + "sample block " * 8000 + "尾部"
    reply.json.return_value = {
        "choices": [
            {
                "message": {field: reasoning, "content": None},
                "finish_reason": "length",
                "token_ids": [21] * 2048,
            }
        ],
        "usage": {
            "prompt_tokens": 24,
            "completion_tokens": 2048,
            "total_tokens": 2072,
            "completion_tokens_details": {"reasoning_tokens": 2048},
        },
    }
    session.post.side_effect = [tokenized, reply]
    args = SimpleNamespace(
        url="http://localhost:8000", model="m", output=tmp_path, max_tokens=2048
    )
    settings = generation_protocol(321)
    rows = generate(
        args, CASES[:1], session, {**settings, "rows": 1, "max_tokens": 2048}
    )
    body = session.post.call_args.kwargs["json"]
    meta = json.loads((tmp_path / "manifest.json").read_text())
    for key, value in {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "include_reasoning": True,
        "return_token_ids": True,
    }.items():
        assert body[key] == meta[key] == value
    assert body["seed"] == 321
    assert body["chat_template_kwargs"] == {
        "reasoning_effort": "high",
        "preserve_thinking": True,
    }
    stored = json.loads((tmp_path / "records.jsonl").read_text())
    assert stored["response"]["reasoning"] == reasoning
    assert stored["response"]["token_ids"] == [21] * 2048
    assert (
        stored["output"] == "" and stored["predicted"] is None and not stored["correct"]
    )
    assert metrics(rows)["truncated_thinking_only"] == 1
    assert read_run(tmp_path, CASES[:1], meta)[0] == rows
    with pytest.raises(ValueError, match="protocol"):
        read_run(tmp_path, CASES[:1], {**meta, "temperature": 0})


def test_reported_thoughts_must_survive_and_direct_answers_are_allowed():
    response = {**record(0)["response"], "seed": 71, "reasoning": None}
    with pytest.raises(ValueError, match="missing reasoning"):
        check_response(response, 2048, expected_seed=71)
    response["usage"]["completion_tokens_details"]["reasoning_tokens"] = 0
    check_response(response, 2048, expected_seed=71)
    with pytest.raises(ValueError, match="sampling seed"):
        check_response(response, 2048, expected_seed=72)
    with pytest.raises(ValueError, match="token IDs"):
        check_response({**response, "token_ids": [1]}, 2048, expected_seed=71)
    with pytest.raises(ValueError, match="abnormal reasoning"):
        check_response({**response, "reasoning": "!!！！！"}, 2048, expected_seed=71)
