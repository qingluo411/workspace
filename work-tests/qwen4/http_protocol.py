"""Validate generated tool messages from real SSE token IDs. No tool is executed."""

import json
import os
from importlib import import_module

import requests


def tool_schema():
    return {
        "type": "function",
        "function": {
            "name": "lookup_code",
            "description": "Look up the code for exactly one city by name.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }


def cases(tok):
    tool = tool_schema()
    for name, effort, history, question, cities in [
        (
            "plain",
            "off",
            False,
            "Reply with just the number. What is one plus one?",
            [],
        ),
        (
            "short",
            "low",
            False,
            "Reply with just the number. What is one plus one?",
            [],
        ),
        (
            "think",
            "high",
            False,
            "Reply with just the number. What is one plus one?",
            [],
        ),
        (
            "preserve",
            "xhigh",
            True,
            "Reply with just the number. What is one plus one?",
            [],
        ),
        (
            "one",
            "off",
            False,
            "Call lookup_code for Paris. Do not answer from memory. Only output the tool call.",
            ["Paris"],
        ),
        (
            "two",
            "off",
            False,
            "Call lookup_code twice, once for Paris and then once for Rome. Output both calls now, in that order, with no other text.",
            ["Paris", "Rome"],
        ),
    ]:
        messages = []
        if history:
            messages = [
                {"role": "user", "content": "Say OK."},
                {
                    "role": "assistant",
                    "reasoning_content": "Acknowledge the request.",
                    "content": "OK",
                },
            ]
        messages.append({"role": "user", "content": question})
        ids = tok.apply_chat_template(
            conversation=messages,
            tools=[tool] if cities else [],
            reasoning_effort=effort,
            preserve_thinking=history,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
        )
        yield name, effort, ids, cities


def tool_conversations():
    def prior_pair(cities):
        return [
            {
                "role": "user",
                "content": "Look up the codes for "
                + " and ".join(cities)
                + " in parallel. Make both calls now.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {
                            "name": "lookup_code",
                            "arguments": json.dumps({"city": city}),
                        },
                    }
                    for i, city in enumerate(cities)
                ],
            },
        ]

    def mock(i, city):
        return {
            "role": "tool",
            "tool_call_id": f"call_{i}",
            "content": json.dumps({"city": city, "code": f"sample-{i}"}),
        }

    prompt = prior_pair(["Paris", "Rome"])[0]
    follow = prior_pair(["Paris"])
    follow[0]["content"] = (
        "Call lookup_code once for Paris and then once for Rome. When Paris returns, make the Rome call."
    )
    follow.append(mock(0, "Paris"))
    sample = prior_pair(["Dublin", "Vienna"]) + [
        mock(1, "Vienna"),
        mock(0, "Dublin"),
        {"role": "assistant", "content": "Dublin: sample-0. Vienna: sample-1."},
    ]
    yield from [
        ("sequential", follow, ["Rome"]),
        ("parallel", [prompt], ["Paris", "Rome"]),
        ("parallel-history", sample + [prompt], ["Paris", "Rome"]),
    ]


def multi_cases(tok):
    for name, messages, answer in tool_conversations():
        ids = tok.apply_chat_template(
            conversation=messages,
            tools=[tool_schema()],
            reasoning_effort="off",
            preserve_thinking=False,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
        )
        yield name, "off", ids, answer


def collect(url, model, ids, stream):
    body = {
        "model": model,
        "prompt": ids,
        "temperature": 0,
        "max_tokens": 384,
        "return_token_ids": True,
        "stream": stream,
    }
    with requests.post(
        url + "/v1/completions", json=body, stream=stream, timeout=300
    ) as response:
        if response.status_code != 200:
            raise RuntimeError((response.status_code, response.text[:200]))
        if not stream:
            row = response.json()["choices"][0]
            return [row["token_ids"]], row["finish_reason"]
        events = []
        reason = None
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                assert events and reason in ("stop", "length")
                return events, reason
            obj = json.loads(line[6:])
            if "error" in obj:
                raise RuntimeError(obj["error"])
            for choice in obj["choices"]:
                if choice.get("token_ids"):
                    events.append(choice["token_ids"])
                reason = choice.get("finish_reason") or reason
    raise ValueError("unclosed SSE stream")


def check(tok, ids, effort, cities, chunks):
    from vllm_cl.qwen4.protocol import AssistantStream

    module = import_module(type(tok).__module__.rsplit(".", 1)[0] + ".encoding_qwen4")
    reader = AssistantStream(tok, ids)
    since = -2 if effort == "off" else -1
    output = [t for event in chunks for t in event]
    gold = module.parse_assistant_response_ids(ids[since:] + output, tok)
    emitted = []
    for event in chunks:
        emitted.extend(reader.feed(event))
    last, parsed = reader.finish()
    merged = {"reasoning_content": None, "content": None, "tool_calls": []}
    for name, value in emitted + last:
        if name == "tool_calls":
            merged[name].append(value)
        else:
            assert merged[name] is None
            merged[name] = value
    assert gold == merged == parsed
    calls = [{"name": "lookup_code", "arguments": {"city": city}} for city in cities]
    semantic = parsed["tool_calls"] == calls and (
        bool(cities) or (parsed["content"] or "").strip() == "2"
    )
    return {
        "reasoning_chars": len(parsed["reasoning_content"] or ""),
        "content": parsed["content"],
        "tool_calls": parsed["tool_calls"],
        "semantic": semantic,
    }


def run(root, url, model):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        os.environ["Q_MODEL"], trust_remote_code=True, local_files_only=True
    )
    results = []
    tests = list(
        multi_cases(tok) if os.getenv("Q_TOOL_WORKFLOW") == "1" else cases(tok)
    )
    assert len(tests) == (3 if os.getenv("Q_TOOL_WORKFLOW") == "1" else 6)
    for name, effort, ids, cities in tests:
        events, finish = collect(url, model, ids, True)
        plain, other = collect(url, model, ids, False)
        output = [t for event in events for t in event]
        same = output == plain[0] and finish == other
        record = {
            "name": name,
            "effort": effort,
            "prompt": ids,
            "output": output,
            "nonstream": plain[0],
            "same": same,
            "finish": finish,
            "events": len(events),
            "tokens": len(output),
        }
        try:
            info = check(tok, ids, effort, cities, events)
            assert check(tok, ids, effort, cities, plain) == info
            record.update(info)
        except (ValueError, AssertionError) as exc:
            record.update(error=repr(exc), semantic=False)
        results.append(record)
        with (root / "protocol-generated.jsonl").open("a") as out:
            print(json.dumps(record, ensure_ascii=False), file=out)
        print(
            "generated protocol",
            name,
            finish,
            len(output),
            same,
            record["semantic"],
            record.get("error"),
            flush=True,
        )
    assert len(results) == len(tests) and all(
        r["same"] and r["finish"] == "stop" and r["semantic"] for r in results
    )
