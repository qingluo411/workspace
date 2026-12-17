"""Check short sparse-graph screens. These are never formal performance pairs."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from performance_comparison import acceptance, manifest, require
from service_comparison import samples
from service_report import report


def inspect_run(run):
    config, private, depth = manifest(run, True, screen=True)
    require(depth == 3, "expected MTP3")
    # The extension is rebuilt for each tree. Preserve both hashes in the report.
    tree = config.pop("tree")
    (ext,) = [k for k in config["libraries"] if k.startswith("vllm_cl_C.")]
    source = {"tree": tree, "extension": config["libraries"].pop(ext)}
    log = (run / "server.log").read_text()
    counts = Counter(
        map(int, re.findall(r"Qwen4 sparse draft replay (\d+) \d+ 4 ", log))
    )
    source["draft_replay_lines"] = [counts[i] for i in range(depth)]
    source["target_replay_lines"] = len(
        re.findall(r"Qwen4 sparse graph replay 16 \d+ live 4", log)
    )
    source["compact_first_lines"] = len(
        re.findall(r"Qwen4 sparse draft replay 0 \d+ 4 \d+ compact", log)
    )
    require(
        source["target_replay_lines"] and counts[1] and counts[2],
        "missing full-batch sparse replay",
    )
    report(run)
    with (run / "service-matrix.tsv").open() as f:
        table = {
            (int(row["input"]), int(row["concurrency"])): row
            for row in csv.DictReader(f, delimiter="\t")
        }
    acc = acceptance(run, depth)
    rows = samples(run)
    require(
        rows.keys() == acc.keys() == table.keys() == {(2048, 4), (3968, 4)},
        "incomplete screen",
    )
    for key, batches in rows.items():
        require(
            set(batches) == {-1, 0, 1}
            and all(len(seq) == 64 for batch in batches.values() for seq in batch),
            "incomplete output",
        )
        require(
            table[key]["formal"] == "False" and int(table[key]["requests"]) == 8,
            "expected 8 measured requests",
        )
    return (config, private), source, rows, table, acc


def compare(base, trial):
    a, ref, left, before, first = inspect_run(base)
    b, test, right, after, second = inspect_run(trial)
    require(a == b, "unpaired sparse screens")
    require(test["compact_first_lines"] > 0, "missing full-batch compact step")
    result = {
        "formal": False,
        "runs": {base.name: ref, trial.name: test},
        "results": [],
    }
    for key in sorted(left):
        same = [Counter(left[key][i]) == Counter(right[key][i]) for i in (-1, 0, 1)]
        metrics = ("tok_s", "ttft_p95_ms", "tpot_p50_ms", "peak_used_mb")
        values = {k: [float(t[key][k]) for t in (before, after)] for k in metrics}
        result["results"].append(
            {
                "input": key[0],
                "concurrency": key[1],
                "same_batches_including_warmup": same,
                "acceptance": [first[key], second[key]],
                "measurements": values,
                "change_pct": {
                    k: round(100 * (y / x - 1), 3) for k, (x, y) in values.items()
                },
            }
        )
    print(json.dumps(result))
    (trial / f"sparse-screen-vs-{base.name}.json").write_text(
        json.dumps(result, indent=2)
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    compare(args.base, args.trial)
