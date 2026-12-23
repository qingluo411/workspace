"""Audit paired graph and eager client results, including free-batching variability."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from service_report import report


def timing_changes(rate, first, tpot):
    """Report even small wins and flag tradeoffs separately from CI alerts.

    All values are percent changes. Higher throughput and lower latency are
    beneficial. A positive signal alone does not establish repeatability.
    """
    gains = {"median_round_tok_s": rate, "ttft_p95_ms": -first, "tpot_p50_ms": -tpot}
    improvements = [name for name, gain in gains.items() if gain > 0]
    regressions = [name for name, gain in gains.items() if gain < 0]
    return {
        "improved_metrics": improvements,
        "regressed_metrics": regressions,
        # Mixed results need a workload-specific choice, not a blanket veto.
        "passes_timing": None if improvements and regressions else bool(improvements),
    }


def read_table(path):
    report(path)
    with (path / "service-matrix.tsv").open() as f:
        rows = csv.DictReader(f, delimiter="\t")
        return {
            (int(r["input"]), int(r["concurrency"])): r
            for r in rows
            if r["formal"] == "True"
        }


def samples(path):
    batches = defaultdict(dict)
    for line in (path / "sse.jsonl").read_text().splitlines():
        b = json.loads(line)
        key = b["n"], b["parallel"]
        assert b["batch"] not in batches[key]
        assert len(b["rows"]) == b["parallel"]
        assert b["round"] == b["batch"] * b["parallel"] // 32
        batches[key][b["batch"]] = [tuple(r["tokens"]) for r in b["rows"]]
    return batches


def fingerprint(path):
    args = json.loads((path / "command.json").read_text())
    cfg = None
    if "--compilation-config" in args:
        k = args.index("--compilation-config")
        cfg = json.loads(args[k + 1])
        del args[k : k + 2]
    else:
        args.remove("--enforce-eager")
    port = args.index("--port")
    del args[port : port + 2]
    libraries = (path / "loaded-sha256.txt").read_text().splitlines()
    workers = json.loads((path / "runtime.json").read_text())["workers"]
    assert len(set(workers)) == 4 and len(libraries) == 8
    return {
        "args": args,
        "libraries": sorted(line.split()[0] for line in libraries),
        "revisions": [(path / k).read_text() for k in ["tree", "engine", "base"]],
    }, cfg


def compare(eager, graph, complete):
    a, cfg = fingerprint(eager)
    b, gcfg = fingerprint(graph)
    assert a == b and cfg is None and gcfg["cudagraph_mode"] == "FULL_DECODE_ONLY"
    logs = (graph / "server.log").read_text()
    replays = Counter()
    for shape, count, live in re.findall(
        r"Qwen4 graph replay (\d+) (\d+) live (\d+)", logs
    ):
        assert 0 < int(live) <= int(shape)
        replays[shape] = max(replays[shape], int(count))
    assert replays and sum(replays.values()) > 0
    base, test = map(read_table, (eager, graph))
    raw_base, raw_test = map(samples, (eager, graph))
    expected = {(n, c) for n in (128, 1024) for c in (1, 4)}
    if complete:
        assert expected <= base.keys() and test.keys() == expected
    data = []
    for key in sorted(expected & test.keys() & base.keys()):
        n, c = key
        ref, got = base[key], test[key]
        counters = []
        for batches in (raw_base[key], raw_test[key]):
            assert sorted(batches) == list(range(-5, 96 // c))
            hist = Counter(
                tokens for i, batch in batches.items() if i >= 0 for tokens in batch
            )
            assert sum(hist.values()) == 96 and all(len(seq) == 128 for seq in hist)
            counters.append(hist)
        v, w = counters

        def change(k, ref=ref, got=got):
            return (float(got[k]) / float(ref[k]) - 1) * 100

        rate = change("median_round_tok_s")
        first = change("ttft_p95_ms")
        tpot = change("tpot_p50_ms")
        row = {
            "input": n,
            "concurrency": c,
            "median_round_tok_s_delta_pct": round(rate, 3),
            "ttft_p95_delta_pct": round(first, 3),
            "tpot_p50_delta_pct": round(tpot, 3),
            **timing_changes(rate, first, tpot),
            "unique_eager": len(v),
            "unique_graph": len(w),
            "overlap_requests": sum((v & w).values()),
            "same_single_stream": (len(v) == 1 and v == w) if c == 1 else None,
        }
        data.append(row)
        print(row)
    stats = {
        "eager": eager.name,
        "graph": graph.name,
        "compilation": gcfg,
        "cards": [(p / "devices").read_text().strip() for p in (eager, graph)],
        "lower_bound_replays": dict(replays),
        "results": data,
    }
    (graph / "service-comparison.json").write_text(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("eager", type=Path)
    p.add_argument("graph", type=Path)
    p.add_argument("--require-all", action="store_true")
    args = p.parse_args()
    compare(args.eager, args.graph, args.require_all)
