"""Distinguish repeatability from invariance to row ordering and batch shape."""

import json
import time
from collections import Counter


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

    directory = args.run.parent
    base = json.loads((directory / "R1-retrieval/cases.json").read_text())[1]["ids"]
    prompts = {str(n): base[:n] for n in [2, 5, 128, 1024, 2048, 2052, 3968]}
    plans = {
        "copies128": ["128"] * 4,
        "copies1024": ["1024"] * 4,
        "cross": ["128", "2052", "5", "2048"],
        "reverse": ["2048", "5", "2052", "128"],
        "capacity": ["2", "3968"],
    }
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    records = []
    start = time.monotonic()

    def execute(label, names):
        result = model.generate(
            [{"prompt_token_ids": prompts[n]} for n in names], params, use_tqdm=False
        )
        rows = []
        for name, r in zip(names, result, strict=True):
            row = r.outputs[0]
            assert (
                list(r.prompt_token_ids) == prompts[name]
                and len(row.token_ids) == 8
                and row.finish_reason == "length"
            )
            rows.append({"ids": list(row.token_ids), "stop": row.finish_reason})
        records.append([label, names, rows])
        with (args.run / "batch-stability.jsonl").open("a") as out:
            print(json.dumps(records[-1]), file=out)
        print("stability", label, names, round(time.monotonic() - start, 2), flush=True)

    for n in prompts:
        execute("single", [n])
    for _ in range(3):
        for label, names in plans.items():
            execute(label, names)
    report = evaluate(records)
    report["seconds"] = time.monotonic() - start
    (args.run / "batch-stability.json").write_text(json.dumps(report, indent=2))
    print(report["counts"], round(report["seconds"], 2), flush=True)
