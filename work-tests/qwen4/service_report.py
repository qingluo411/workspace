"""Summarize fixed-output, concurrent client timings without counting warm-up."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np


def report(root, require_formal=False):
    hbm = []
    if (root / "hbm-samples.csv").is_file():
        with (root / "hbm-samples.csv").open() as samples:
            for row in csv.DictReader(samples):
                hbm.append(
                    (
                        float(row["perf_s"]),
                        {k: float(v) for k, v in row.items() if k.startswith("tyd")},
                    )
                )
    round_rows = []
    groups = defaultdict(list)
    raw = root / "sse.jsonl"
    if not raw.exists() and (require_formal or not (root / "api.jsonl").is_file()):
        raise FileNotFoundError(raw)
    for line in raw.read_text().splitlines() if raw.is_file() else []:
        row = json.loads(line)
        groups[(row["n"], row["parallel"])].append(row)
    cards = len((root / "devices").read_text().strip().split(","))
    output = []
    for (length, concurrency), all_batches in sorted(groups.items()):
        warm = sum(b["batch"] < 0 for b in all_batches)
        batches = [b for b in all_batches if b["batch"] >= 0]
        if not batches:
            continue
        samples = [r for b in batches for r in b["rows"]]
        assert all(len(b["rows"]) == concurrency for b in batches)
        rounds = defaultdict(list)
        for b in batches:
            rounds[b["round"]].extend(b["rows"])

        def rate(rows):
            elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
            return sum(r["count"] for r in rows) / elapsed, len(rows) / elapsed

        assert len({b["batch"] for b in all_batches}) == len(all_batches)
        assert all(
            r["start"] <= r["first"] <= r["last"] <= r["end"]
            and r["count"] == len(r["tokens"])
            for r in samples
        )
        first, last = min(r["start"] for r in samples), max(r["end"] for r in samples)
        memory = [v for t, v in hbm if first <= t <= last]
        tps, rps = rate(samples)
        for index, rows in rounds.items():
            round_tps, round_rps = rate(rows)
            entry = {
                "input": length,
                "concurrency": concurrency,
                "round": index,
                "requests": len(rows),
                "tokens": sum(r["count"] for r in rows),
                "tok_s": round(round_tps, 3),
                "req_s": round(round_rps, 5),
            }
            for key in ("ttft", "tpot", "e2e"):
                for p in (50, 95):
                    entry[f"{key}_p{p}_ms"] = round(
                        float(np.percentile([r[key] for r in rows], p)) * 1000, 3
                    )
            round_rows.append(entry)
        item = {
            "input": length,
            "concurrency": concurrency,
            "warm_batches": warm,
            "rounds": len(rounds),
            "requests": len(samples),
            "formal": warm >= 5
            and len(rounds) >= 3
            and all(len(part) >= 32 for part in rounds.values())
            and all(r["count"] == 128 for r in samples),
            "hbm_samples": len(memory),
            "window_s": round(last - first, 2),
            "hbm_from_start": bool(hbm and hbm[0][0] <= first),
            "peak_used_mb": max((max(v.values()) for v in memory), default=None),
            "unique_sequences": len({tuple(r["tokens"]) for r in samples}),
            "tokens": sum(r["count"] for r in samples),
            "tok_s": round(tps, 3),
            "median_round_tok_s": round(median(rate(v)[0] for v in rounds.values()), 3),
            "tok_s_card": round(tps / cards, 3),
            "req_s": round(rps, 5),
        }
        for key in ("ttft", "tpot", "e2e"):
            for p in (50, 95):
                item[f"{key}_p{p}_ms"] = round(
                    float(np.percentile([r[key] for r in samples], p)) * 1000, 3
                )
        output.append(item)
        print(
            length,
            concurrency,
            len(samples),
            item["tok_s"],
            item["ttft_p95_ms"],
            item["tpot_p50_ms"],
        )
    if output:
        with (root / "service-matrix.tsv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=output[0], delimiter="\t")
            writer.writeheader()
            writer.writerows(output)
        with (root / "perf-baseline.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=round_rows[0])
            writer.writeheader()
            writer.writerows(round_rows)
    if require_formal:
        expected = {(n, c) for n in (128, 1024, 2048, 3968) for c in (1, 2, 4)}
        assert {
            (r["input"], r["concurrency"]) for r in output if r["formal"]
        } == expected
    if (root / "api.jsonl").exists():
        data = defaultdict(list)
        for line in (root / "api.jsonl").read_text().splitlines():
            k, v = json.loads(line)
            data[k].append(v)
        assert len(data["encoded"]) == 15 and all(v[2] for v in data["encoded"])
        assert len(data["stream"]) == 2 and all(x and y for x, y, _ in data["stream"])
        assert all(v[1] == 400 for v in data["negative"]) and len(data["negative"]) == 2
        assert data["final"] == [200] and data["natural"][0]["finish_reason"] == "stop"
        assert (
            data["capacity"][-1][0] == "drained" and len(data["capacity"][-1][1]) == 4
        )
        assert all(
            value == 0
            for key, value in data["capacity"][-1][1].items()
            if "preemptions" not in key
        )
        assert all(v[2] == 3 for batch in data["mixed"] for v in batch)
        print(
            "mixed batches",
            len(data["mixed"]),
            "requests",
            sum(map(len, data["mixed"])),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--require-formal", action="store_true")
    args = p.parse_args()
    report(args.root, args.require_formal)
