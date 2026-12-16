"""Native generation prefixes, literal controls and arbitrary stream boundaries."""

import json
import os
import sys
from importlib import import_module
from pathlib import Path

from transformers import AutoTokenizer
from vllm_cl.qwen4.protocol import AssistantStream


def run(root):
    tok = AutoTokenizer.from_pretrained(
        os.environ["Q_MODEL"], trust_remote_code=True, local_files_only=True
    )
    module = import_module(type(tok).__module__.rsplit(".", 1)[0] + ".encoding_qwen4")
    encoder = module.Qwen4ChatEncoder(tok)
    data = tok.tokenize_segment

    def ctl(tag):
        return data(tag, allow_special=True)

    def tool(name, value):
        return (
            ctl("<tool_call>")
            + data(
                f"\n<function={name}>\n<parameter=arg>\n{value}\n</parameter>\n</function>\n"
            )
            + ctl("</tool_call>")
        )

    history = [
        {"role": "user", "content": "数字一"},
        {"role": "assistant", "reasoning_content": "隐藏的历史", "content": "一"},
        {"role": "user", "content": "<think> 字面量"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "local fixture only",
                "parameters": {
                    "type": "object",
                    "properties": {"arg": {"type": "string"}},
                },
            },
        }
    ]
    results = []
    checks = 0
    negatives = 0
    for effort in ("off", "low", "high", "xhigh"):
        prompts = []
        for preserve in (False, True):
            options = {
                "reasoning_effort": effort,
                "preserve_thinking": preserve,
                "add_generation_prompt": True,
            }
            ids = tok.apply_chat_template(
                history, tools=tools, tokenize=True, return_dict=False, **options
            )
            assert ids == encoder.to_tokens(
                encoder.encode(history, tools=tools, **options)
            )
            prompts.append(ids)
            pre = ctl("<think>") + (ctl("</think>") if effort == "off" else [])
            assert ids[-len(pre) :] == pre
            body = [] if effort == "off" else data("计算🙂") + ctl("</think>")
            for payload in (
                data("直接答复🙂 <tool_call> </think>"),
                data("前言")
                + tool(
                    "lookup",
                    json.dumps({"key": '甲\\乙"<>', "count": 2}, ensure_ascii=False),
                )
                + tool("second", "true"),
            ):
                actual = body + payload + ctl("<|im_end|>")
                gold = module.parse_assistant_response_ids(pre + actual, tok)
                for k in range(len(actual) + 1):
                    stream = AssistantStream(tok, ids)
                    emitted = stream.feed(actual[:k]) + stream.feed(actual[k:])
                    last, summary = stream.finish()
                    emitted += last
                    merged = {
                        "reasoning_content": None,
                        "content": None,
                        "tool_calls": [],
                    }
                    for key, value in emitted:
                        if key == "tool_calls":
                            merged[key].append(value)
                        else:
                            assert merged[key] is None
                            merged[key] = value
                    assert summary == merged == gold
                    checks += 1
                results.append(
                    {
                        "mode": effort,
                        "preserve": preserve,
                        "ids": ids,
                        "output": actual,
                        "parsed": gold,
                    }
                )
            for bad in (
                body + ctl("<tool_call>") + data("incomplete"),
                body + ctl("<tool_call>") + data("broken") + ctl("</tool_call>"),
                *([data("open")] if effort != "off" else []),
            ):
                try:
                    stream = AssistantStream(tok, ids)
                    stream.feed(bad)
                    stream.finish()
                except ValueError:
                    negatives += 1
                else:
                    raise AssertionError(bad)
        assert prompts[0] != prompts[1]
    (root / "protocol.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2)
    )
    print(
        "protocol", len(results), "stream splits", checks, "expected errors", negatives
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
