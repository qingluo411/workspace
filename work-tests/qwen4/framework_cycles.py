"""Summarize whole DLC graphs in a bounded window of a Synapse kernel log."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROW = re.compile(
    rb"batch_id:\s*(\d+)\s+kernel_index:\s*(\d+)\s+kernel_name:\s*(\S+)\s+cycles:\s*(\d+)"
)


def groups(name):
    for needle, group in (
        ("fused_moe", "MoE"),
        ("gated_delta", "GDN recurrent"),
        ("gating_delta_rule", "GDN recurrent"),
        ("causal_conv", "conv1d"),
        ("qwen4_hc_", "HC"),
        ("matmul", "matmul"),
        ("allreduce", "TP"),
        ("allgather", "TP"),
        ("all_gather", "TP"),
        ("strided_get", "strided_get"),
        ("slice_", "slice"),
        ("reshape_offset", "reshape_offset"),
        ("sparse_attention", "sparse"),
        ("kpool", "KPool"),
    ):
        if needle in name:
            return group
    return "other"


def summarize(path, start, size, min_launches):
    with path.open("rb") as stream:
        stream.seek(start)
        buf = stream.read(size)
    batches = defaultdict(list)
    for batch, index, name, cycles in ROW.findall(buf):
        batches[int(batch)].append((int(index), name.decode(), int(cycles)))
    # Drop the first and last records even at offset zero. A graph cut by the
    # read boundary may have contiguous indices and still be incomplete.
    shapes = defaultdict(list)
    for key in list(batches)[1:-1]:
        rows = batches[key]
        if len(rows) < min_launches or any(i != x[0] for i, x in enumerate(rows)):
            continue
        shapes[tuple(r[1] for r in rows)].append(key)
    results = []
    for names, keys in sorted(shapes.items(), key=lambda item: -len(item[1])):
        cycles, classes, counts = Counter(), Counter(), Counter(names)
        totals = []
        for key in keys:
            totals.append(sum(n for _, _, n in batches[key]))
            for _, name, n in batches[key]:
                cycles[name] += n
                classes[groups(name)] += n
        results.append(
            {
                "batches": keys,
                "launches": len(names),
                "median_cycles": median(totals),
                "classes_pct": {
                    k: round(100 * v / sum(totals), 3) for k, v in classes.most_common()
                },
                "kernels": [
                    {
                        "name": k,
                        "launches": counts[k],
                        "avg_cycles_per_graph": v / len(keys),
                    }
                    for k, v in cycles.most_common()
                ],
            }
        )
    if not results:
        raise ValueError(f"no complete graph in {path} [{start}, {start + size})")
    return {"path": str(path), "offset": start, "bytes": len(buf), "graphs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--mib", type=int, default=96)
    parser.add_argument("--min-launches", type=int, default=1000)
    args = parser.parse_args()
    if args.offset < 0 or args.mib <= 0 or args.min_launches <= 0:
        parser.error("invalid log range or launch count")
    print(
        json.dumps(
            [
                summarize(path, args.offset, args.mib * 2**20, args.min_launches)
                for path in args.files
            ],
            indent=2,
        )
    )
