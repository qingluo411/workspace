"""Short concurrency sweep for a single extracted Qwen4 CI service.

Use ``python framework_matrix.py perf NEW_ROOT --mode mtp2 --c 4 ...`` from
an extracted CI directory. All traffic uses one server with four slots. The
three repeated batches per concurrency are screening data, not CI throughput.
The first warmup, long prompts and mixed-language requests are not timed as
part of that short-prompt comparison. Complete inputs and outputs stay local.
"""

import itertools
import json
import runpy
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import requests

TEXT = (
    "请用两句话说明为什么月球表面有很多撞击坑。",
    "Write a Python function that returns the first non-repeated letter in a string.",
    "Translate to French: Our morning train arrived at the station five minutes early.",
    "一列车每小时行驶 90 千米，行驶了 40 分钟，请给出算式和答案。",
)


def request(url, model, prompts, steps, *, natural=False):
    body = {
        "model": model,
        "prompt": prompts,
        "temperature": 0,
        "max_tokens": steps,
        "ignore_eos": not natural,
        "return_token_ids": True,
    }
    started = perf_counter()
    reply = requests.post(url + "/v1/completions", json=body, timeout=300)
    elapsed = perf_counter() - started
    reply.raise_for_status()
    result = reply.json()
    rows = sorted(result["choices"], key=lambda row: row["index"])
    if [r["index"] for r in rows] != list(range(len(prompts))):
        raise RuntimeError("missing or duplicated output index")
    usage = result["usage"]
    if not natural and usage["prompt_tokens"] != sum(map(len, prompts)):
        raise RuntimeError("unexpected prompt length")
    outputs = []
    for row in rows:
        ids = row["token_ids"]
        text = row["text"]
        if (
            not ids
            or min(ids) < 0
            or len(ids) > steps
            or (not natural and len(ids) != steps)
        ):
            raise RuntimeError("invalid token ids or output length")
        longest = max(len(list(g)) for _, g in itertools.groupby(ids))
        outputs.append(
            {
                "tokens": ids,
                "text": text,
                "run": longest,
                "finish": row["finish_reason"],
            }
        )
    total = sum(len(r["tokens"]) for r in outputs)
    if usage["completion_tokens"] != total:
        raise RuntimeError("bad completion length")
    return {
        "prompts": prompts,
        "limit": steps,
        "usage": usage,
        "outputs": outputs,
        "elapsed": elapsed,
        "tok_s": total / elapsed,
    }


def run(folder, url, model, c, depth):
    from perf import IDS, get_totals

    if c != 4:
        raise ValueError("use a C4 server so all concurrency levels are available")
    summary = {}
    with (Path(folder) / "matrix.jsonl").open("x") as out:

        def batch(name, prompts, steps, natural=False):
            row = request(url, model, prompts, steps, natural=natural)
            print(
                json.dumps({"name": name, **row}, ensure_ascii=False),
                file=out,
                flush=True,
            )
            if any(
                "!!!!!" in r["text"].replace("！", "!") or (natural and r["run"] >= 20)
                for r in row["outputs"]
            ):
                raise ValueError(f"abnormal output in {name}, inspect matrix.jsonl")
            return row

        for n in (1, 2, 4):
            batch(f"warm-{n}", [IDS] * n, 24)
            before = get_totals(url) if depth else None
            rows = [batch(f"c{n}", [IDS] * n, 64) for _ in range(3)]
            after = get_totals(url) if depth else None
            values = {
                "median_tok_s": median(r["tok_s"] for r in rows),
                "max_run": max(o["run"] for r in rows for o in r["outputs"]),
            }
            if depth:
                delta = {k: after[k] - before[k] for k in before}
                if (
                    not 0 <= delta["accepted_tokens"] <= delta["draft_tokens"]
                    or not delta["draft_tokens"]
                ):
                    raise ValueError(delta)
                values.update(
                    delta, acceptance=delta["accepted_tokens"] / delta["draft_tokens"]
                )
            summary[f"c{n}"] = values
            print("screen", n, values, flush=True)
        for n in (1024, 2048, 3968):
            batch(f"long-{n}", [(IDS * (1 + n // len(IDS)))[:n]], 16)
        prompts = [
            f"<|im_start|>user\n{t}<|im_end|>\n<|im_start|>assistant\n" for t in TEXT
        ]
        a = batch("mixed", prompts, 96, True)
        b = batch("reversed", prompts[::-1], 96, True)
        summary["reordered_equal"] = sum(
            x["tokens"] == y["tokens"]
            for x, y in zip(a["outputs"], reversed(b["outputs"]))
        )
        summary["mixed_max_run"] = max(
            row["run"] for row in a["outputs"] + b["outputs"]
        )
    return {"screen": summary}


if __name__ == "__main__":
    root = Path.cwd()
    if sys.argv[1:2] != ["perf"] or not (root / "ci.py").is_file():
        raise SystemExit(
            "run from extracted CI root with perf OUTPUT --mode MODE --c 4"
        )
    sys.path.insert(0, str(root))
    import perf

    original = perf.run
    try:
        perf.run = run
        runpy.run_path(str(root / "ci.py"), run_name="__main__")
    finally:
        perf.run = original
