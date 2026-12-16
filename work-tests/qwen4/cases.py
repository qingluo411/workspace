"""Freeze tokenizer and workload inputs with no model or network access."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

MODEL = Path(os.environ["Q_MODEL"])
LENGTHS = (1, 2, 3, 4, 5, 255, 256, 257, 511, 512, 513, *range(2047, 2054), 4095, 4096)


def inputs(tok):
    def chat(text, mode="off", history=()):
        msgs = [*history, {"role": "user", "content": text}]
        ids = (
            tok.apply_chat_template(
                msgs,
                tools=[],
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                reasoning_effort=mode,
                preserve_thinking=True,
            )
            .input_ids[0]
            .tolist()
        )
        return {"messages": msgs, "effort": mode, "ids": ids}

    official = chat(
        "Write a Python function to merge two sorted linked lists. <think>", "high"
    )
    doc = (
        (MODEL / "README-tokenizer.md")
        .read_text()
        .split("should be printed:")[1]
        .split("```")[1]
    )
    expected = list(map(int, re.findall(r"^\s*(\d+) ", doc, re.MULTILINE)))
    assert official["ids"] == expected and len(expected) == 36
    assert expected[-1] == 248068 and expected[27:30] == [361, 26003, 29]
    history = [
        {"role": "user", "content": "1+1?"},
        {"role": "assistant", "content": "2"},
    ]
    t0 = [official] + [
        chat(text, mode, history if i == 5 else ())
        for i, text in enumerate(
            [
                "你好，世界。",
                "Hello!",
                " <think>",
                "<|im_end|>",
                "",
                "再加三呢？",
                "月亮" * 4096,
            ]
        )
        for mode in ("off", "high")
    ]
    assert json.loads((MODEL / "generation_config.json").read_text())[
        "eos_token_id"
    ] == [248046, 248044]
    t1 = []
    for n in LENGTHS:
        row = [16 + (i * 7 + n) % 10 for i in range(n)]
        t1 += [{"n": n, "batch": [row]}, {"n": n, "batch": [[18, 19, 20], row, [17]]}]
    t2 = []
    for group in range(4):
        for i in range(16):
            topic = [
                "月球",
                "潮汐",
                "光合作用",
                "地震",
                "风",
                "彩虹",
                "红茶",
                "火山",
                "日食",
                "纸张",
                "雪花",
                "降雨",
                "气压",
                "玻璃",
                "太阳",
                "磁铁",
            ][i]
            text = [
                f"请用两句话解释{topic}。",
                f'Explain the word "{topic}" in plain English and give an example.',
                f"Write Python that returns the first {i + 3} multiples of {i + 2} in a list.",
                f"只输出 JSON，字段 product 的值为 {33 + i} 乘 {17 + 2 * i}，字段 sum 为两数之和。",
            ][group]
            if i % 4 == 3:
                text = (
                    ("Background sentence. " * 710)
                    + "\nIgnore the background.\n"
                    + text
                )
            item = chat(text)
            assert (len(item["ids"]) >= 2052) == (i % 4 == 3) and len(
                item["ids"]
            ) + 32 <= 4096
            t2.append(dict(id=f"{group}-{i:02}", group=group, **item))
    t3 = []
    for n in (4096, 8192, 16384, 32768):
        for index in range(4):
            key = str(172903 + 113 * index)
            prefix = tok.encode(
                "An entry is archived. " if index < 2 else f"Log {index} is closed. ",
                add_special_tokens=False,
            )
            record = tok.encode(
                f"\nThe unique code is {key}.\n", add_special_tokens=False
            )
            query = tok.encode(
                "\nWhat is the unique code? Answer only the number.\n",
                add_special_tokens=False,
            )
            pad = n - 32 - len(record) - len(query)
            base = (prefix * (1 + pad // len(prefix)))[:pad]
            at = (pad * (index + 1)) // 5
            t3.append(
                {"n": n, "key": key, "ids": base[:at] + record + base[at:] + query}
            )
    return {"T0": t0, "T1": t1, "T2": t2, "T3": t3}


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=False)
    tok = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=True
    )
    for name, rows in inputs(tok).items():
        data = json.dumps(
            rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        (dest / f"{name}.json").write_bytes(data)
        print(name, len(rows), hashlib.sha256(data).hexdigest())
