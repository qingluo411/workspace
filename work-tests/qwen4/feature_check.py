"""Exercise greedy graph fallbacks and sparse boundaries on the live text API."""

import json
import math
import os
import re
from itertools import groupby


def boundary_cases(tok):
    """Keep the question and the chat delimiters intact at every exact length."""
    log = "\n".join(
        f"Entry {i}. The {['curator', 'clerk', 'librarian', 'registrar'][i % 4]} "
        f"recorded {i % 11 + 1} {['letters', 'postcards', 'maps'][i % 3]} "
        f"from {['Paris', 'Vienna', 'Lima', 'Seattle', 'Rome'][i % 5]} "
        f"on shelf {i % 17 + 1}."
        for i in range(1, 250)
    )
    body = tok.encode(log, add_special_tokens=False)
    marker = "EXCERPT"
    excerpt = tok.encode(marker, add_special_tokens=False)
    for i, length in enumerate((511, 512, 513, *range(2047, 2055), 3968)):
        color = ("blue", "green", "red")[i % 3]
        text = (
            f"Here is an excerpt from an archive catalogue.\n{marker}\n"
            f"The cover of this catalogue is {color}. "
            "What color is the cover? Reply with just one English word."
        )
        prompt = tok.apply_chat_template(
            conversation=[{"role": "user", "content": text}],
            tools=[],
            reasoning_effort="off",
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
        )
        (index,) = (
            j for j in range(len(prompt)) if prompt[j : j + len(excerpt)] == excerpt
        )
        left, right = prompt[:index], prompt[index + len(excerpt) :]
        need = length - len(left) - len(right)
        assert 0 < need <= len(body)
        yield left + body[:need] + right, color


def validate(row, steps):
    (choice,) = row["choices"]
    out = choice["token_ids"]
    if not (0 < len(out) == row["usage"]["completion_tokens"] <= steps):
        raise ValueError("incomplete generated token IDs")
    if "!!!!!" in choice["text"].replace("！", "!") or any(
        len(list(g)) >= 5 for _, g in groupby(out)
    ):
        raise ValueError(f"unexpected repetition in natural answer {choice['text']!r}")
    return choice


def run(root, post):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        os.environ["Q_MODEL"], trust_remote_code=True, local_files_only=True
    )

    def complete(name, prompt, steps, **changes):
        params = {
            "prompt": prompt,
            "temperature": 0,
            "return_token_ids": True,
            "max_tokens": steps,
        }
        params.update(changes)
        row = post("/v1/completions", params)
        with (root / "features.jsonl").open("a") as stream:
            print(
                json.dumps(
                    {"name": name, "params": params, "result": row},
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                file=stream,
            )
        print("feature", name, len(prompt), repr(row["choices"][0]["text"]), flush=True)
        assert row["usage"]["prompt_tokens"] == len(prompt)
        return validate(row, steps)

    series = [16, 11, 220, 17, 11, 220, 18, 11]
    plain = complete("greedy-before", series, 12)
    scored = complete("logprobs", series, 12, logprobs=3)
    log = scored["logprobs"]
    assert (
        len(log["token_logprobs"])
        == len(log["top_logprobs"])
        == len(scored["token_ids"])
    )
    assert all(math.isfinite(x) for x in log["token_logprobs"])
    assert all(
        top and all(math.isfinite(x) for x in top.values())
        for top in log["top_logprobs"]
    )
    allowed = [21, 23, 24]
    restricted = complete("allowed-tokens", series, 4, allowed_token_ids=allowed)
    assert len(restricted["token_ids"]) == 4 and set(restricted["token_ids"]) <= set(
        allowed
    )
    complete("sample", series, 12, seed=123, temperature=0.7, top_k=5, top_p=0.95)
    complete("penalty", series, 12, repetition_penalty=1.05)
    after = complete("greedy-after", series, 12)
    assert plain["token_ids"] == after["token_ids"]
    for ids, expected in boundary_cases(tok):
        row = complete("boundary-" + str(len(ids)), ids, 12)
        assert row["finish_reason"] == "stop" and re.findall(
            r"\b(?:red|green|blue)\b", row["text"].lower()
        ) == [expected], (expected, row)
