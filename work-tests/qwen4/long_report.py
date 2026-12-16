"""Validate the retrieval/align matrix and summarize sampled HBM and generation rates."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(plain, align):
    groups = defaultdict(list)
    output = []
    plain_rows = {}
    for folder, reuse in [(plain, False), (align, True)]:
        with (folder / "hbm-samples.csv").open() as stream:
            samples = [
                (
                    float(row["perf_s"]),
                    max(float(v) for k, v in row.items() if k.startswith("tyd")),
                )
                for row in csv.DictReader(stream)
            ]
        rows = [json.loads(s) for s in (folder / "long.jsonl").read_text().splitlines()]
        assert len(rows) == (32 if reuse else 16)
        assert len({(r["case"], r["label"]) for r in rows}) == len(rows)
        for row in rows:
            i, n = row["case"], row["n"]
            assert n == 4096 * 2 ** (i // 4) and row["input"] == n - 128
            if not reuse:
                assert row["label"] == "cold"
                plain_rows[i] = row
            else:
                path = f"case-{i:02}.json"
                assert (plain / path).read_bytes() == (align / path).read_bytes()
            mem = [v for t, v in samples if row["start"] <= t <= row["end"]]
            row["hbm_peak"] = max(mem, default=None)
            row["mode"] = row["label"] if reuse else "plain"
            groups[(n, row["mode"])].append(row)
    for (n, mode), rows in sorted(groups.items()):
        assert len(rows) == 4
        other = {r["case"]: r for r in groups[(n, "cold")]}
        record = {
            "length": n,
            "mode": mode,
            "correct": sum(r["correct"] for r in rows),
            "same_as_plain": sum(
                r["output"] == plain_rows[r["case"]]["output"] for r in rows
            ),
            "same_as_cold": sum(
                r["output"] == other[r["case"]]["output"] for r in rows
            ),
            "cached": sorted({r["cached"] for r in rows}),
            "peak_mb": max(
                (r["hbm_peak"] for r in rows if r["hbm_peak"] is not None), default=None
            ),
            "median_s": round(median(r["dt"] for r in rows), 3),
            "output_tps": round(
                sum(len(r["output"]) for r in rows) / sum(r["dt"] for r in rows), 3
            ),
        }
        output.append(record)
        print(record)
    (align / "long-matrix.json").write_text(json.dumps(output, indent=2))
    assert all(
        r["correct"] == 4
        and (r["mode"] != "hot" or (r["same_as_cold"] == 4 and min(r["cached"]) > 0))
        for r in output
    )


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
