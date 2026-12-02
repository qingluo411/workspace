#!/usr/bin/env python3
"""Summarize parsed A/B kernel-log comparison.csv into four phase txt files."""

from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

PHASES = {
    "A_prefill": (18, 111),
    "A_decode": (112, 158),
    "B_prefill": (159, 170),
    "B_decode": (171, 227),
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Per-round totals are repeated on every kernel row; dedup them here.
    per_round = collections.defaultdict(dict)
    kernels = collections.defaultdict(lambda: collections.Counter())
    with args.comparison.open() as handle:
        for row in csv.DictReader(handle):
            rn = int(row["round"])
            for phase, (lo, hi) in PHASES.items():
                if not (lo <= rn <= hi):
                    continue
                if rn not in per_round[phase]:
                    per_round[phase][rn] = {
                        "events": int(row["events"]),
                        "cycles": int(row["total_cycles"]),
                        "time_ms": float(row["total_time_ms"]),
                    }
                k = row["kernel"]
                kernels[phase][k] += int(row["count"])
                kernels[phase][k + "\0cycles"] += int(row["cycles"])
                kernels[phase][k + "\0time"] += float(row["time_ms"])
                break

    for phase, (lo, hi) in PHASES.items():
        total_events = sum(r["events"] for r in per_round[phase].values())
        total_cycles = sum(r["cycles"] for r in per_round[phase].values())
        total_ms = sum(r["time_ms"] for r in per_round[phase].values())
        sync_ms = kernels[phase].get("custom_sync_all_machine\0time", 0.0)
        adjusted_ms = total_ms - sync_ms
        out = args.output_dir / f"{phase}_kernels.txt"
        with out.open("w") as f:
            f.write(f"# phase: {phase}\n")
            f.write(f"# rounds: {lo}-{hi} ({len(per_round[phase])})\n")
            f.write(f"# events: {total_events}\n")
            f.write(f"# total_cycles: {total_cycles}\n")
            f.write(f"# total_time_ms: {total_ms:.3f}\n")
            f.write(f"# sync_all_machine_ms: {sync_ms:.3f}\n")
            f.write(f"# total_excl_sync_ms: {adjusted_ms:.3f}\n")
            f.write("# note: kernel-log inflates absolute time; use shares/relative deltas.\n")
            f.write("#\n")
            f.write("kernel\tcount\tcycles\ttime_ms\tshare_pct\tshare_excl_sync_pct\n")
            items = []
            for k in kernels[phase]:
                if k.endswith("\0cycles") or k.endswith("\0time"):
                    continue
                items.append(
                    (
                        kernels[phase][k + "\0time"],
                        k,
                        kernels[phase][k],
                        kernels[phase][k + "\0cycles"],
                    )
                )
            for ms, k, count, cyc in sorted(items, reverse=True):
                share = 100.0 * ms / total_ms if total_ms else 0.0
                share_adj = 100.0 * ms / adjusted_ms if adjusted_ms else 0.0
                f.write(f"{k}\t{count}\t{cyc}\t{ms:.3f}\t{share:.3f}\t{share_adj:.3f}\n")
        print(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
