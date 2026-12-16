"""Distinguish repeatability from invariance to row ordering and batch shape."""

import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor


def evaluate(records):
    reference = {}
    repeats = {}
    counts = Counter()
    failures = []
    for label, names, rows in records:
        if label == "single":
            assert len(names) == len(rows) == 1 and names[0] not in reference
            reference[names[0]] = rows[0]
            continue
        for i, (key, got) in enumerate(zip(names, rows, strict=True)):
            for kind, ref in [
                ("single", reference[key]),
                ("repeat", repeats.setdefault((label, i), got)),
            ]:
                counts[kind] += 1
                if ref != got:
                    counts[kind + "_wrong"] += 1
                    diff = next(
                        (
                            j
                            for j, (x, y) in enumerate(
                                zip(ref["ids"], got["ids"], strict=True)
                            )
                            if x != y
                        ),
                        None,
                    )
                    failures.append(
                        {
                            "batch": label,
                            "row": i,
                            "case": key,
                            "vs": kind,
                            "step": diff,
                        }
                    )
    counts["repeat"] -= len(repeats)
    assert counts["single"] == 54 and counts["repeat"] == 36
    return {"counts": dict(counts), "differences": failures}


def run(model, args):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)

    def generate(inputs):
        result = model.generate(
            [{"prompt_token_ids": ids} for ids in inputs], params, use_tqdm=False
        )
        rows = []
        for ids, r in zip(inputs, result, strict=True):
            assert list(r.prompt_token_ids) == ids
            row = r.outputs[0]
            rows.append({"ids": list(row.token_ids), "stop": row.finish_reason})
        return rows

    exercise(args.run, generate)


def run_http(root, post):
    def single(ids, gate):
        gate.wait(timeout=10)
        reply = post(
            "/v1/completions",
            {
                "prompt": ids,
                "max_tokens": 8,
                "temperature": 0,
                "ignore_eos": True,
                "return_token_ids": True,
            },
        )
        (choice,) = reply["choices"]
        assert choice["prompt_token_ids"] == ids
        assert reply["usage"]["completion_tokens"] == 8
        return {"ids": choice["token_ids"], "stop": choice["finish_reason"]}

    with ThreadPoolExecutor(4) as pool:

        def generate(inputs):
            gate = threading.Barrier(len(inputs))
            futures = [pool.submit(single, ids, gate) for ids in inputs]
            return [f.result() for f in futures]

        exercise(root, generate)


def exercise(root, generate):
    directory = root.parent
    base = json.loads((directory / "R1-retrieval/cases.json").read_text())[1]["ids"]
    prompts = {str(n): base[:n] for n in [2, 5, 128, 1024, 2048, 2052, 3968]}
    plans = {
        "copies128": ["128"] * 4,
        "copies1024": ["1024"] * 4,
        "cross": ["128", "2052", "5", "2048"],
        "reverse": ["2048", "5", "2052", "128"],
        "capacity": ["2", "3968"],
    }
    records = []
    start = time.monotonic()

    def execute(label, names):
        rows = generate([prompts[n] for n in names])
        assert len(rows) == len(names)
        assert all(len(r["ids"]) == 8 and r["stop"] == "length" for r in rows)
        records.append([label, names, rows])
        with (root / "batch-stability.jsonl").open("a") as out:
            print(json.dumps(records[-1]), file=out)
        print("stability", label, names, round(time.monotonic() - start, 2), flush=True)

    for n in prompts:
        execute("single", [n])
    for _ in range(3):
        for label, names in plans.items():
            execute(label, names)
    report = evaluate(records)
    report["seconds"] = time.monotonic() - start
    (root / "batch-stability.json").write_text(json.dumps(report, indent=2))
    print(report["counts"], round(report["seconds"], 2), flush=True)
