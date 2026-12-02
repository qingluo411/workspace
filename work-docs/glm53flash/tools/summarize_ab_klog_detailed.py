#!/usr/bin/env python3
"""Write phase kernel summaries in the same layout as syn_*_kernels.txt.

Each kernel gets one detailed launch block (representative round), followed by
the usual sorted ``n: ...`` summary at the end.  n/cycles/time are phase
aggregates; ops/crt are summed from the per-round blocks.  BAND is taken from
the representative launch and is marked as such in the header.
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
from pathlib import Path

PHASES = {
    "A_prefill": (18, 111),
    "A_decode": (112, 158),
    "B_prefill": (159, 170),
    "B_decode": (171, 227),
}
TOP_SEP_RE = re.compile(r"\n─{80,}\n")
LINE_RE = re.compile(
    r"^n:\s*(\d+)\s+cycles\(\s*([\d.]+)%\):\s*(\d+)\s+"
    r"ops\(\s*([\d.]+)%\):\s*(\d+)\s+GFLOPS:\s*([\d.]+)\s+"
    r"BAND:\s*([\d.]+) GB/s\s+t_avg:\s*([\d.]+) us\s+"
    r"crt_avg:\s*([\d.]+) us\s+t:\s*([\d.]+) ms\s+"
    r"crt:\s*([\d.]+) ms\s+(\S+)\s*$"
)


def parse_round(path: Path) -> dict[str, dict]:
    text = path.read_text()
    parts = TOP_SEP_RE.split(text)
    out = {}
    for part in parts[1:]:
        lines = part.lstrip("\n").splitlines(keepends=True)
        if not lines:
            continue
        m = LINE_RE.match(lines[0].strip())
        if not m:
            continue
        count, _share, cycles, _os, ops, _g, band, _ta, _ca, t, crt, name = m.groups()
        if name == "Total":
            continue
        detail_lines = lines[1:]
        for idx, line in enumerate(detail_lines):
            if line.startswith("n: "):
                detail_lines = detail_lines[:idx]
                break
        out[name] = {
            "count": int(count),
            "cycles": int(cycles),
            "ops": int(ops),
            "band": float(band),
            "t": float(t),
            "crt": float(crt),
            "detail": "".join(detail_lines),
        }
    return out


def fmt_line(
    count: int,
    cycles: int,
    cycles_share: float,
    ops: int,
    ops_share: float,
    gflops: float,
    band: float,
    t_avg: float,
    crt_avg: float,
    t_ms: float,
    crt_ms: float,
    name: str,
) -> str:
    return (
        f"n: {count:<9d} cycles( {cycles_share:5.2f}%): {cycles:<12d} "
        f"ops( {ops_share:5.2f}%): {ops:<15d} "
        f"GFLOPS: {gflops:8.2f} BAND: {band:8.2f} GB/s "
        f"t_avg: {t_avg:8.2f} us  crt_avg: {crt_avg:5.2f} us "
        f"t: {t_ms:9.2f} ms crt: {crt_ms:8.2f} ms  {name}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparison", type=Path, required=True)
    ap.add_argument("--forward-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    totals = collections.defaultdict(
        lambda: {"events": 0, "cycles": 0, "time_ms": 0.0, "rounds": set()}
    )
    kernels = collections.defaultdict(lambda: collections.Counter())
    with args.comparison.open() as f:
        for row in csv.DictReader(f):
            rn = int(row["round"])
            for phase, (lo, hi) in PHASES.items():
                if lo <= rn <= hi:
                    d = totals[phase]
                    if rn not in d["rounds"]:
                        d["rounds"].add(rn)
                        d["events"] += int(row["events"])
                        d["cycles"] += int(row["total_cycles"])
                        d["time_ms"] += float(row["total_time_ms"])
                    k = row["kernel"]
                    kernels[phase][k + "\0count"] += int(row["count"])
                    kernels[phase][k + "\0cycles"] += int(row["cycles"])
                    kernels[phase][k + "\0time"] += float(row["time_ms"])
                    break

    parsed = {}
    for phase, (lo, hi) in PHASES.items():
        parsed[phase] = {}
        for rn in range(lo, hi + 1):
            path = args.forward_dir / f"round_{rn:04d}_kernels.txt"
            if not path.exists():
                continue
            for name, data in parse_round(path).items():
                agg = parsed[phase].setdefault(
                    name,
                    {"ops": 0, "crt": 0.0, "band": data["band"], "detail": data["detail"], "best_t": -1.0},
                )
                agg["ops"] += data["ops"]
                agg["crt"] += data["crt"]
                if data["t"] > agg["best_t"]:
                    agg["best_t"] = data["t"]
                    agg["band"] = data["band"]
                    agg["detail"] = data["detail"]

    for phase, (lo, hi) in PHASES.items():
        d = totals[phase]
        total_cycles = d["cycles"]
        total_time = d["time_ms"]
        total_ops = sum(v["ops"] for v in parsed[phase].values())
        names = [
            k[:-6]
            for k in kernels[phase]
            if k.endswith("\0count")
        ]
        rows = []
        for name in names:
            count = kernels[phase][name + "\0count"]
            cyc = kernels[phase][name + "\0cycles"]
            ms = kernels[phase][name + "\0time"]
            p = parsed[phase].get(name, {"ops": 0, "crt": 0.0, "band": 0.0, "detail": ""})
            rows.append(
                {
                    "name": name,
                    "count": count,
                    "cycles": cyc,
                    "time_ms": ms,
                    "ops": p["ops"],
                    "crt": p["crt"],
                    "band": p["band"],
                    "detail": p["detail"],
                }
            )
        rows.sort(key=lambda r: (-r["cycles"], -r["time_ms"], r["name"]))

        out = args.output_dir / f"{phase}_kernels.txt"
        with out.open("w") as f:
            f.write(f"# parser=batch-aware-v2 phase={phase}\n")
            f.write(f"# rounds={lo}-{hi} ({len(d['rounds'])} rounds)\n")
            f.write(f"# events={d['events']}\n")
            f.write(f"# total_cycles={total_cycles}\n")
            f.write(f"# total_time_ms={total_time:.3f}\n")
            f.write("# n/cycles/t are phase aggregates; ops/crt are summed over phase rounds;\n")
            f.write("# BAND and the detailed launch args are from the representative launch.\n")
            f.write("\n")
            for r in rows:
                cycles_share = 100.0 * r["cycles"] / total_cycles if total_cycles else 0.0
                ops_share = 100.0 * r["ops"] / total_ops if total_ops else 0.0
                gflops = r["ops"] / (r["time_ms"] * 1e6) if r["time_ms"] else 0.0
                t_avg = 1000.0 * r["time_ms"] / r["count"] if r["count"] else 0.0
                crt_avg = 1000.0 * r["crt"] / r["count"] if r["count"] else 0.0
                f.write("─" * 122 + "\n")
                f.write(
                    fmt_line(
                        r["count"], r["cycles"], cycles_share, r["ops"], ops_share,
                        gflops, r["band"], t_avg, crt_avg, r["time_ms"], r["crt"], r["name"],
                    ) + "\n"
                )
                f.write(r["detail"])
            f.write("\n")
            for r in rows:
                cycles_share = 100.0 * r["cycles"] / total_cycles if total_cycles else 0.0
                ops_share = 100.0 * r["ops"] / total_ops if total_ops else 0.0
                gflops = r["ops"] / (r["time_ms"] * 1e6) if r["time_ms"] else 0.0
                t_avg = 1000.0 * r["time_ms"] / r["count"] if r["count"] else 0.0
                crt_avg = 1000.0 * r["crt"] / r["count"] if r["count"] else 0.0
                f.write(
                    fmt_line(
                        r["count"], r["cycles"], cycles_share, r["ops"], ops_share,
                        gflops, r["band"], t_avg, crt_avg, r["time_ms"], r["crt"], r["name"],
                    ) + "\n"
                )
            total_count = d["events"]
            total_crt = sum(r["crt"] for r in rows)
            f.write("\n")
            f.write(
                fmt_line(
                    total_count, total_cycles, 100.0, total_ops, 100.0,
                    total_ops / (total_time * 1e6) if total_time else 0.0,
                    0.0,
                    1000.0 * total_time / total_count if total_count else 0.0,
                    1000.0 * total_crt / total_count if total_count else 0.0,
                    total_time, total_crt, "Total",
                ) + "\n"
            )
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
