"""Check real chat responses and SSE tool deltas. No function is executed."""

import json
import re

import requests
from http_protocol import tool_conversations, tool_schema


def normalize(calls):
    if len({call["id"] for call in calls}) != len(calls):
        raise ValueError("repeated tool call ID")
    result = []
    for i, call in enumerate(calls):
        assert call["id"] and call["type"] == "function" and call.get("index", i) == i
        fn = call["function"]
        result.append([fn["name"], json.loads(fn["arguments"])])
    return result


def fetch(url, body, stream, *, record_prompt=False):
    response = requests.post(
        url + "/v1/chat/completions",
        json=dict(body, stream=stream),
        stream=stream,
        timeout=180,
    )
    with response:
        if not response.ok:
            raise ValueError((response.status_code, response.text[:500]))
        calls, ids, content, reasoning = [], [], [], []
        prompt = []
        finish = None
        if stream:
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b"data: "):
                    continue
                if line == b"data: [DONE]":
                    break
                event = json.loads(line[6:])
                prompt.extend(event.get("prompt_token_ids") or [])
                if "error" in event:
                    raise ValueError(event["error"])
                for choice in event["choices"]:
                    delta = choice["delta"]
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning") or "")
                    calls.extend(delta.get("tool_calls") or [])
                    ids.extend(choice.get("token_ids") or [])
                    finish = choice.get("finish_reason") or finish
            else:
                raise ValueError("missing SSE terminator")
        else:
            result = response.json()
            prompt = result.get("prompt_token_ids") or []
            (choice,) = result["choices"]
            msg = choice["message"]
            content.append(msg.get("content") or "")
            reasoning.append(msg.get("reasoning") or "")
            calls = msg.get("tool_calls") or []
            ids = choice.get("token_ids") or []
            finish = choice["finish_reason"]
    return {
        **({"prompt": prompt} if record_prompt else {}),
        "ids": ids,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "calls": normalize(calls),
        "finish": finish,
    }


def run(root, url, model):
    question = [
        {"role": "user", "content": "Reply with just the number. What is one plus one?"}
    ]
    cases = [*tool_conversations(), ("high", question, []), ("hidden", question, [])]
    for name, messages, cities in cases:
        body = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 384,
            "return_token_ids": True,
            "chat_template_kwargs": {
                "reasoning_effort": "off" if cities else "high",
                "preserve_thinking": False,
            },
        }
        if cities:
            body.update(tools=[tool_schema()], tool_choice="auto")
        elif name == "hidden":
            body.update(include_reasoning=False)
        plain = fetch(url, body, False)
        stream = fetch(url, body, True)
        with (root / "chat-native.jsonl").open("a") as f:
            print(
                json.dumps(
                    {"name": name, "body": body, "plain": plain, "stream": stream},
                    ensure_ascii=False,
                ),
                file=f,
            )
        print(
            "native chat",
            name,
            plain["finish"],
            len(plain["ids"]),
            plain["calls"],
            plain == stream,
            flush=True,
        )
        assert plain == stream and plain["finish"] == (
            "tool_calls" if cities else "stop"
        )
        assert plain["calls"] == [["lookup_code", {"city": city}] for city in cities]
        assert bool(plain["ids"]) == (name != "hidden")
        assert bool(plain["reasoning"]) == (name == "high")
        if not cities:
            assert "2" in plain["content"]


def check_history(root, url, model, tokenizer):
    """Verify reasoning history at the actual API, including the template input IDs."""
    history = [
        {"role": "user", "content": "Say OK."},
        {"role": "assistant", "reasoning": "Acknowledge the request.", "content": "OK"},
    ]
    question = {
        "role": "user",
        "content": "Reply with just the number. What is one plus one?",
    }
    previous = None
    for effort, preserve in (("low", False), ("xhigh", False), ("xhigh", True)):
        messages = [*history, question]
        options = {"reasoning_effort": effort, "preserve_thinking": preserve}
        body = {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 384,
            "return_token_ids": True,
            "chat_template_kwargs": options,
        }
        expected = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            tools=[],
            **options,
        )
        plain = fetch(url, body, False, record_prompt=True)
        stream = fetch(url, body, True, record_prompt=True)
        with (root / "chat-history.jsonl").open("a") as f:
            print(
                json.dumps(
                    {
                        "body": body,
                        "expected": expected,
                        "plain": plain,
                        "stream": stream,
                    },
                    ensure_ascii=False,
                ),
                file=f,
            )
        print(
            "native history",
            effort,
            preserve,
            len(expected),
            len(plain["ids"]),
            plain["finish"],
            plain == stream,
            flush=True,
        )
        if not (
            plain == stream
            and plain["prompt"] == expected
            and plain["ids"]
            and plain["finish"] == "stop"
            and not plain["calls"]
            and plain["reasoning"]
            and re.search(r"(?<!\d)2(?!\d)", plain["content"])
            and not re.search(r"[!！]{5}|\ufffd", plain["reasoning"] + plain["content"])
            and (not preserve or expected != previous)
        ):
            raise RuntimeError(
                f"unexpected native chat history result: {effort}, preserve={preserve}"
            )
        previous = expected
