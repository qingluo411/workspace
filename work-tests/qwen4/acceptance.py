"""Recompute T2 diagnostics and service checks without certifying task quality."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_accuracy(root):
    from score_decode import evaluate

    # A reference-conditioned route can meet the numerical thresholds. Keep
    # diagnostics in score_decode, even if the shell environment has changed.
    if (root / "env").exists():
        env = dict(
            line.split("=", 1)
            for line in (root / "env").read_text().splitlines()
            if "=" in line
        )
        check(
            not env.get("Q_M5_STUDY")
            and env.get("Q_ROUTE_REPLAY", "0") != "1"
            and not env.get("Q_REFERENCE_ROUTES"),
            "M5 diagnostic runs cannot be used for acceptance",
        )
    check(
        not (root / "m5-study.patch").exists()
        and not any(root.glob("intervention-*.json")),
        "M5 intervention evidence cannot be used for acceptance",
    )
    expected = {f"{i}-{j:02}" for i in range(4) for j in range(16)}
    names = {p.stem for p in root.glob("?-??.pt")}
    check(names == expected, f"missing or extra T2 tensors: {sorted(names ^ expected)}")
    evaluate(root)
    rows = json.loads((root / "decode-diff.json").read_text())
    indices = {(t["case"], t["step"]) for t in rows}
    check(
        len(rows) == 2048 and indices == {(k, j) for k in expected for j in range(32)},
        "invalid T2 coverage",
    )
    return assess(rows)


def assess(rows):
    result = {}
    for key, group in (
        ("all", rows),
        ("short", [r for r in rows if not r["long"]]),
        ("long", [r for r in rows if r["long"]]),
    ):
        check(
            group and all(math.isfinite(r["logprob_abs"]) for r in group),
            "invalid target logprobs",
        )
        result[key] = {
            "positions": len(group),
            "top1": mean(r["hit"] for r in group),
            "top5": mean(r["top5"] for r in group),
            "logprob_mae": mean(r["logprob_abs"] for r in group),
            "centered_l2": mean(r["relative"] for r in group),
            "high_margin": sum(not r["hit"] and r["margin"] >= 1 for r in group),
        }
    total = result["all"]
    result["numerical_gate"] = total["top1"] >= 0.99 and total["logprob_mae"] <= 0.05
    result["needs_high_margin_review"] = total["high_margin"] > 0
    return result


def api_checks(root):
    records = defaultdict(list)
    for line in (root / "api.jsonl").read_text().splitlines():
        k, v = json.loads(line)
        records[k].append(v)
    batches = records["mixed"]
    samples = records["capacity"]
    check(
        len(batches) >= 100 and len(samples) == len(batches) + 2,
        "incomplete mixed workload",
    )
    check(all(len(r) in (1, 2, 4) for r in batches), "unexpected mixed batch size")
    check(
        len(records["cancel"]) == 1 and records["cancel"][0][0] == 200,
        "missing cancellation",
    )
    check(
        len(records["direct"]) == 2 and all(r[1] == r[2] for r in records["direct"]),
        "incorrect prompt accounting",
    )
    keys = {
        f"vllm:{name}"
        for name in (
            "num_requests_running",
            "num_requests_waiting",
            "kv_cache_usage_perc",
            "num_preemptions_total",
        )
    }
    check(all(set(m) == keys for _, m in samples), "incomplete metrics")
    return {
        "batches": len(batches),
        "requests": sum(map(len, batches)),
        "capacity_samples": len(samples),
        "max_between_batches": {k: max(m[k] for _, m in samples) for k in sorted(keys)},
        "drained": samples[-1][1],
    }


def matrix(root, graph):
    from service_report import report

    report(root, require_formal=not graph)
    with (root / "service-matrix.tsv").open() as f:
        table = {
            (int(v["input"]), int(v["concurrency"])): v
            for v in csv.DictReader(f, delimiter="\t")
        }
    expected = {
        (n, c)
        for n in ((128, 1024) if graph else (128, 1024, 2048, 3968))
        for c in ((1, 4) if graph else (1, 2, 4))
    }
    check(set(table) == expected, "missing or unexpected formal matrix cells")
    cases = json.loads((root.parent / "R1-retrieval/cases.json").read_text())
    check(len(cases[1]["ids"]) >= max(n for n, _ in table), "benchmark input too short")
    seqs = defaultdict(dict)
    for line in (root / "sse.jsonl").read_text().splitlines():
        data = json.loads(line)
        n, c, b = data["n"], data["parallel"], data["batch"]
        seen = seqs[n, c]
        check(
            (n, c) in expected and b not in seen and data["round"] == b * c // 32,
            "incorrect batch ID or round",
        )
        check(len(data["rows"]) == c, "missing client response")
        check(
            all(len(r["tokens"]) == r["count"] == 128 for r in data["rows"]),
            "truncated output",
        )
        seen[b] = [tuple(r["tokens"]) for r in data["rows"]]
    result = []
    for (n, c), r in sorted(table.items()):
        check(sorted(seqs[n, c]) == list(range(-5, 96 // c)), "incomplete benchmark")
        check(
            r["formal"] == "True" and int(r["requests"]) == 96,
            "incomplete formal coverage",
        )
        hist = Counter(
            seq for b, seq_list in seqs[n, c].items() if b >= 0 for seq in seq_list
        )
        dominant, count = hist.most_common(1)[0]
        first = min(
            (
                i
                for seq in hist
                for i, (x, y) in enumerate(zip(seq, dominant, strict=True))
                if x != y
            ),
            default=None,
        )
        result.append(
            {
                "input": n,
                "concurrency": c,
                "variants": len(hist),
                "dominant": count,
                "first_difference": first,
            }
        )
    log = (root / "server.log").read_text()
    load = re.search(
        r"Model loading took ([0-9.]+) GiB memory and ([0-9.]+) seconds", log
    )
    check(
        load is not None
        and "server status 0" in (root / "log").read_text().splitlines(),
        "service did not exit cleanly",
    )
    return {
        "run": root.name,
        "model_load_s": float(load[2]),
        "mixed": api_checks(root),
        "cells": result,
        "raw_sha256": {
            p: sha(root / p)
            for p in (
                "api.jsonl",
                "command.json",
                "sse.jsonl",
                "loaded-sha256.txt",
                "hbm-samples.csv",
            )
        },
    }


def verify_package(paths):
    for path in paths:
        manifest = {
            name.removeprefix("./"): digest
            for digest, name in (
                x.split() for x in (path / "SHA256SUMS").read_text().splitlines()
            )
        }
        for name in ("engine", "tree", "base", "source.patch"):
            check(
                sha(path / name) == manifest[name],
                f"artifact differs from manifest: {path}/{name}",
            )
        check(
            len([k for k in manifest if k.endswith(".whl")]) == 1, "missing wheel hash"
        )
        check(
            sha(path / "SHA256SUMS") == sha(paths[0] / "SHA256SUMS"),
            "different wheels in acceptance runs",
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("accuracy", type=Path)
    p.add_argument("--services", type=Path, nargs=2, metavar=("EAGER", "GRAPH"))
    p.add_argument(
        "--legacy-t2-gate",
        action="store_true",
        help="Reproduce the retired CPU/TYD threshold exit code",
    )
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    result = {"run": args.accuracy.name, "accuracy": verify_accuracy(args.accuracy)}
    result["task_quality"] = "not_evaluated"
    result["t2_role"] = "diagnostic"
    if args.services:
        from service_comparison import compare

        verify_package([args.accuracy, *args.services])
        result["services"] = [
            matrix(path, bool(i)) for i, path in enumerate(args.services)
        ]
        result["comparison"] = compare(*args.services, complete=True)
        result["service_matrix_complete"] = True
    path = args.accuracy / (
        "package-check.json" if args.services else "accuracy-check.json"
    )
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(path, result["accuracy"]["all"])
    if args.legacy_t2_gate and (
        not result["accuracy"]["numerical_gate"]
        or result["accuracy"]["needs_high_margin_review"]
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
