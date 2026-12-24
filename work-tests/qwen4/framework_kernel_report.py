"""Report Qwen4 MTP3 target and proposal graph cycles by kernel and rank from framework_kernel_profile.py.

Read the byte ranges recorded after warmup, using the embedding dimensions to
exclude partial batches. 'cycles' in Synapse is XYS0. Report max(XYS0, XYS1)
per launch in parallel, without adding the two cores or four ranks as latency.
"""

import argparse
import csv
import json
import mmap
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from framework_cycles import groups

RECORD = re.compile(
    rb"batch_id: (\d+)  kernel_index: (\d+)  kernel_name: (\S+)  "
    rb"(?:cycles: (\d+)|xys0_cycle: (\d+)  xys1_cycle: (\d+))"
)
EMBED = re.compile(rb"shape=\[2048, (\d+), 1, 1, 1\]")


def parse_range(log, begin, end, expected_m):
    """Find full 40-layer targets. Reject missing, duplicate or corrupt records."""
    if not 0 <= begin < end <= len(log):
        raise ValueError("bad worker log range")
    launches, cores, sizes = defaultdict(list), defaultdict(dict), defaultdict(list)
    for match in RECORD.finditer(log, begin, end):
        b, i, name, cycles, x0, x1 = match.groups()
        b, i = int(b), int(i)
        if cycles is None:
            if i in cores[b]:
                raise ValueError(f"duplicate XYS record at {b}/{i}")
            cores[b][i] = (name, int(x0), int(x1))
            continue
        if name == b"custom_embedding_dense":
            pos = match.start()
            # The first embedding is [vocabulary,2048] -> [T,2048]. Launch
            # dimensions in the Synapse argument block are in reverse order.
            segment = log[max(begin, pos - 4096) : pos].rsplit(b" launch ", 1)[-1]
            dims = EMBED.findall(segment)
            if dims:
                sizes[b].append(int(dims[-1]))
        launches[b].append((i, name, int(cycles)))
    pairs = []
    shapes = Counter()
    pending = None
    for b, rows in sorted(launches.items()):
        if len(rows) < 300:
            continue
        names = tuple(n for _, n, _ in rows)
        moe = sum(b"fused_moe" in name for name in names)
        hc = names.count(b"custom_qwen4_hc_norm")
        argmax = sum(b"argmax" in name for name in names)
        if moe == 40:
            m = sizes[b][0] if sizes[b] else None
            shapes[f"M={m} launches={len(rows)}"] += 1
            if pending is not None:
                raise ValueError("Qwen4 target missing a proposal")
            if m != expected_m:
                continue
            if hc != 81 or argmax != 1 or len(rows) < 1000:
                raise ValueError(f"incomplete Qwen4 target {b}")
        elif moe == 3 and pending is not None:
            batch = expected_m // 4
            # The accepted prefixes enter the first draft pass. Each
            # subsequent pass feeds back one position for each request.
            if (
                hc != 9
                or argmax != 3
                or len(sizes[b]) != 3
                or not batch <= sizes[b][0] <= expected_m
                or sizes[b][1:] != [batch, batch]
            ):
                raise ValueError(f"incomplete Qwen4 MTP3 proposal {b}: {sizes[b]}")
        else:
            continue
        if len(rows) != len(cores[b]):
            raise ValueError(f"unpaired core counters in graph {b}")
        by_name, by_dual = Counter(), Counter()
        for j, (i, name, value) in enumerate(rows):
            if i != j or cores[b][i][:2] != (name, value):
                raise ValueError(f"inconsistent launch in graph {b} index {i}")
            by_name[name] += value
            by_dual[name] += max(value, cores[b][i][2])
        graph = (b, names, by_name, by_dual, sizes[b][0])
        if moe == 40:
            pending = graph
        else:
            pairs.append((pending, graph))
            pending = None
    if pending is not None:
        raise ValueError("unmatched trailing target")
    return pairs, shapes


def summarize(by_rank, m, phase):
    ranks = sorted(by_rank)
    if ranks != [0, 1, 2, 3] or not by_rank[0]:
        raise ValueError("need four ranks with complete graphs")
    keys = [g[:2] for g in by_rank[0]]
    if any([g[:2] for g in by_rank[r]] != keys for r in ranks):
        raise ValueError("unaligned rank captures")
    for step in zip(*by_rank.values(), strict=True):
        if any(g[3] != step[0][3] or g[6] != step[0][6] for g in step):
            raise ValueError("rank launch signatures or active row counts differ")
    if min(Counter(rep for rep, _ in keys).values()) < 2:
        raise ValueError("insufficient steady-state samples")
    all_graphs = [g for r in ranks for g in by_rank[r]]
    signature = all_graphs[0][3]
    if phase == "target" and any(g[3] != signature for g in all_graphs):
        raise ValueError("target launch signature changed")
    counts = Counter(name for g in all_graphs for name in g[3])
    n = len(all_graphs)
    total = sum(g[4].total() for g in all_graphs)
    dual = sum(g[5].total() for g in all_graphs)
    if total <= 0 or dual < total:
        raise ValueError("invalid cycle total")
    kernels = []
    for name, calls in counts.items():
        x0 = [g[4][name] for g in all_graphs]
        mx = [g[5][name] for g in all_graphs]
        kernels.append(
            dict(
                kernel=name.decode(),
                group=groups(name.decode()),
                calls=calls / n,
                avg_cycles=mean(x0),
                median_cycles=median(x0),
                avg_cycles_per_target_row=mean(x0) / m,
                pct=100 * sum(x0) / total,
                max_core_avg_cycles=mean(mx),
                max_core_pct=100 * sum(mx) / dual,
                **{
                    f"tp{r}_avg_cycles": mean(g[4][name] for g in by_rank[r])
                    for r in ranks
                },
            )
        )
    kernels.sort(key=lambda row: -row["pct"])
    categories = defaultdict(Counter)
    for row in kernels:
        for field in (
            "calls",
            "avg_cycles",
            "pct",
            "max_core_avg_cycles",
            "max_core_pct",
        ):
            categories[row["group"]][field] += row[field]
    graphs = [
        {
            "rank": r,
            "rep": rep,
            "step": step,
            "batch_id": b,
            "first_pass_rows": first_rows,
            "calls": len(names),
            "cycles": x.total(),
            "max_core_cycles": y.total(),
        }
        for r in ranks
        for rep, step, b, names, x, y, first_rows in by_rank[r]
    ]
    slow = [
        max(g[4].total() for g in step) for step in zip(*by_rank.values(), strict=True)
    ]
    info = {
        "target_rows": m,
        "phase": phase,
        "samples_per_rank": len(keys),
        "calls": counts.total() / n,
        "mean_cycles": total / n,
        "max_core_mean_cycles": dual / n,
        "rank_median_cycles": [median(g[4].total() for g in by_rank[r]) for r in ranks],
        "median_slowest_cycles": median(slow),
        "groups": dict(categories),
    }
    return info, kernels, graphs


def analyze(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    result = json.loads((folder / "summary.json").read_text())
    workers = json.loads((folder / "workers.json").read_text())
    windows = [
        json.loads(line)
        for line in (folder / "requests.jsonl").read_text().splitlines()
    ]
    if [w["rep"] for w in windows] != [-1, 0, 1] or result["repeats"] != 2:
        raise ValueError("missing profiling window")
    if meta["depth"] != 3 or meta["mode"] != "mtp3":
        raise ValueError("expected MTP3")
    m = meta["concurrency"] * (meta["depth"] + 1)
    (server,) = folder.glob("server-*.log")
    text = server.read_text(errors="replace")
    ranks = {
        int(pid): int(r) for r, pid in re.findall(r"Worker_TP(\d+) pid=(\d+)", text)
    }
    by_rank, selection = {"target": {}, "proposal": {}}, {}
    for pid in workers["pids"]:
        rank = ranks[pid]
        for ranks_by_phase in by_rank.values():
            ranks_by_phase[rank] = []
        path = Path(result["kernel_log"]) / f"syn_{pid}.ansi"
        with (
            path.open("rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as log,
        ):
            for w in windows[1:]:
                rep = w["rep"]
                found, stats = parse_range(
                    log, w["before"][str(pid)], w["after"][str(pid)], m
                )
                if len(found) < 6:
                    raise ValueError(
                        f"TP{rank}/{rep}: too few targets for M={m}: {stats}"
                    )
                selection[f"tp{rank}/rep{rep}"] = dict(stats)
                # Trim boundaries of the full-batch decode interval.
                for i, (target, proposal) in enumerate(found[2:-2], 2):
                    by_rank["target"][rank].append((rep, i, *target))
                    by_rank["proposal"][rank].append((rep, i, *proposal))
    for phase, records in by_rank.items():
        prefix = "" if phase == "target" else "proposal-"
        info, kernels, graphs = summarize(records, m, phase)
        info.update(
            selection=selection, mode=meta["mode"], concurrency=meta["concurrency"]
        )
        for label, rows in [("kernels", kernels), ("graphs", graphs)]:
            with (folder / f"{prefix}{label}.csv").open("w", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        (folder / f"{prefix}cycles.json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
        print(
            folder.name,
            phase,
            m,
            info["samples_per_rank"],
            info["calls"],
            info["mean_cycles"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for directory in parser.parse_args().folders:
        analyze(directory)
