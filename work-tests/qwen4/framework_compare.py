"""Compare like-for-like Qwen4 SSE batches and annotate first prefill splits."""

import argparse
import json
import re
from pathlib import Path


def load(run):
    summary = json.loads((run / "summary.json").read_text())
    workload = json.loads((run / "workload.json").read_text())
    records = [
        json.loads(line) for line in (run / "sse.jsonl").read_text().splitlines()
    ]
    (log,) = run.glob("server-*.log")
    starts = [
        int(x)
        for x in re.findall(
            r"Continuous batch: ([1-9]\d*) prefill \(\d+ tokens\), 0 decode \(0 tokens\)",
            log.read_text(errors="replace"),
        )
    ]
    # An optional untimed probe suite runs before the first warmup. Use only
    # complete logs with one observed prefill start per probe and SSE batch.
    if "probe_cases" in summary:
        probes = (run / "probes.jsonl").read_text().splitlines()
        if len(probes) != summary["probe_cases"]:
            raise ValueError(f"incomplete probes in {run}")
        starts = starts[len(probes) :]
    if len(starts) != len(records):
        starts = [None] * len(records)
    batches = {}
    for record, split in zip(records, starts, strict=True):
        index = record["batch"]
        if index < 0:
            continue
        # Requests within one barrier carry the same prompt. Client thread
        # order is unrelated to the model's row order.
        rows = sorted(row["tokens"] for row in record["rows"])
        if (
            index in batches
            or len(rows) != workload["c"]
            or any(len(t) != workload["output"] or min(t) < 0 for t in rows)
        ):
            raise ValueError(f"incomplete batch {index} in {run}")
        batches[index] = rows, split
    if (
        len(batches) * workload["c"] != summary["requests"]
        or summary["requests"] != workload["rounds"] * workload["reps"]
    ):
        raise ValueError(f"incomplete workload in {run}")
    return summary, workload, batches


def compare(base, candidate):
    old, tasks, a = load(base)
    new, current, b = load(candidate)
    if (
        tasks != current
        or a.keys() != b.keys()
        or any(old[k] != new[k] for k in ("mode", "lane", "concurrency", "job"))
    ):
        raise ValueError("incompatible workloads")
    left, right = (
        json.loads((root / "manifest.json").read_text()) for root in (base, candidate)
    )
    for key in ("model", "context", "depth", "lane", "job", "mode", "concurrency"):
        if left[key] != right[key]:
            raise ValueError(f"different {key}")
    for key in ("DLC_VISIBLE_DEVICES", "DLCCL_ALGO", "QWEN4_RESUME_PROMPT"):
        if left["flags"].get(key) != right["flags"].get(key):
            raise ValueError(f"different {key}")
    controls = {
        key: [left["flags"].get(key), right["flags"].get(key)]
        for key in sorted(left["flags"].keys() | right["flags"].keys())
        if key.startswith("QWEN4_")
        and left["flags"].get(key) != right["flags"].get(key)
    }
    metrics = ("median_round_tok_s", "ttft_p95_ms", "tpot_p50_ms")
    changes = {k: 100 * (new[k] / old[k] - 1) for k in metrics}
    mismatches = []
    by_split = {}
    for rows, split in a.values():
        if split is not None:
            by_split.setdefault(split, []).append(rows)
    unseen = []
    differing = []
    for i, (rows, split) in a.items():
        other, split2 = b[i]
        if split2 not in by_split:
            unseen.append(i)
        elif other not in by_split[split2]:
            differing.append(i)
        if rows != other:
            mismatches.append({"batch": i, "first_prefills": [split, split2]})
    return {
        "baseline": base.name,
        "candidate": candidate.name,
        "controls": controls,
        "changes_pct": changes,
        "batches": len(a),
        "mismatches": mismatches,
        "no_reference_for_split": unseen,
        "outputs_unseen_for_split": differing,
        "same_split": sum(a[i][1] is not None and a[i][1] == b[i][1] for i in a),
        "acceptance": [old.get("acceptance"), new.get("acceptance")],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.base, args.candidate), indent=2))
