"""Recompute CPU ablation metrics and same-input operator checks from raw data."""

import argparse
import statistics
from collections import Counter
from pathlib import Path

import torch
from m5_paths import read
from m5_report import load_json, require, rows_for, save, summarize


def compare_cpu(plan, eos, ref, test, long_only):
    rows = []
    unchanged = 0
    records = {}
    for e in plan:
        name = e["name"]
        long = len(e["ids"]) >= 2052
        if long_only and not long:
            continue
        a = read(ref / f"{name}.pt").float()
        b = read(test / f"{name}.pt").float()
        require(
            a.shape == b.shape and len(a) == 32 and b.isfinite().all(),
            "invalid ablation",
        )
        if ref.name == "R1-T2":
            samples = rows_for(name, e["labels"], a, b, eos, long)
        else:
            # For two controls the frozen teacher can be below both maxima.
            scores = a.topk(5, dim=1)
            top = a.argmax(1)
            pred = b.argmax(1)
            gold = torch.tensor(e["labels"])
            ix = torch.arange(32)
            errors = (a.log_softmax(1)[ix, gold] - b.log_softmax(1)[ix, gold]).abs()
            samples = [
                {
                    "hit": bool(top[i] == pred[i]),
                    "margin": float(scores.values[i, 0] - scores.values[i, 1]),
                    "got": int(pred[i]),
                    "target": int(gold[i]),
                    "top5": bool(pred[i] in scores.indices[i]),
                    "tie_hit": bool(a[i, pred[i]] == scores.values[i, 0]),
                    "gold": int(top[i]),
                    "logprob_abs": float(errors[i]),
                    "long": long,
                }
                for i in range(32)
            ]
        rows.extend(samples)
        same = int((a == b).all(1).sum())
        unchanged += same
        records[name] = {
            "same": same,
            "misses": [i for i, x in enumerate(samples) if not x["hit"]],
        }
    require(len(rows) == (512 if long_only else 2048), "unverified CPU ablation size")
    return {
        "all": summarize(rows),
        "long": summarize([x for x in rows if x["long"]]),
        "identical_rows": unchanged,
        "cases": records,
    }


def local_table(d):
    result = {}
    fields = next(iter(d.values())).keys()
    for k in fields:
        all_rows = [d[key][k] for key in d]
        result[k] = {
            "checks": len(d),
            "median": statistics.median(v["l2"] for v in all_rows),
            "max": max(v["l2"] for v in all_rows),
            "changed": sum(v["changed"] for v in all_rows),
            "total": sum(v["total"] for v in all_rows),
        }
    return result


def components(d):
    ref = load_json(d / "gdn-input1/reference.json")
    chip = load_json(d / "gdn-stock0/device.json")
    upgraded = load_json(d / "gdn-native0/device.json")
    local = load_json(d / "local1.json")
    require(
        len(ref) == 80
        and ref.keys() == chip.keys() == upgraded.keys() == local["conv"].keys(),
        "GDN coverage",
    )
    for k, v in chip.items():
        require(
            all(upgraded[k][tag] == val for tag, val in v.items()),
            "unchanged GDN controls",
        )
        require(
            ref[k]["split"]["changed"] == 0 and ref[k]["split_state"]["changed"] == 0,
            "CPU split failed",
        )
        require(
            v["conv"] == local["conv"][k]["tyd_default"], "convolution check failed"
        )
    return {
        k: local_table(table)
        for k, table in (
            ("cpu", ref),
            ("tyd", upgraded),
            ("hc", local["hc"]),
            ("conv", local["conv"]),
        )
    }


def prefix(d):
    records = [load_json(p) for p in sorted((d / "prefix0").glob("?-??.json"))]
    require(len(records) == 16, "incomplete long prefix study")
    first = {}
    for tag in ("prefix", "corrected"):
        first[tag] = Counter(
            next((k for k, v in r[tag].items() if v["values"]), "none") for r in records
        )
    changed = [v for r in records for v in r["replay"]["changed_experts"].values()]
    errors = {
        k: sum(r["replay"]["residual"][k]["values"] for r in records)
        for k in ("cut", "gate", "down", "both", "compact")
    }
    boundaries = [load_json(p) for p in sorted((d / "bound0").glob("?-??.json"))]
    require(len(boundaries) == 16, "incomplete GDN boundary study")
    changes = {}
    for mode in ("matched", "aligned"):
        changes[mode] = {
            k: sum(r[mode][k]["values"] for r in boundaries)
            for k in boundaries[0][mode]
        }
    offsets = Counter(r["matched"]["core"]["first"] - r["edges"][0] for r in boundaries)
    return {
        "stages": first,
        "boundaries": changes,
        "offsets": offsets,
        "experts": len(changed),
        "lengths": Counter(v["cut"] for v in changed),
        "gate_diff": sum(v["gate_values"] for v in changed),
        "down_diff": sum(v["down_values"] for v in changed),
        "output_diff": errors,
    }


def check_kernel(d):
    recovered = {}
    for name in ("stock", "mask01", "fixed01"):
        item = load_json(d / f"chip-{name}.json")
        rows = item.pop("records")
        require(
            item["rows"] == len(rows) == 256
            and item["changed_rows"] == sum(any(x["changes"]) for x in rows),
            "invalid MoE coverage",
        )
        require(
            item["max_l2"] == max(max(row["relative"]) for row in rows),
            "unverified maximum",
        )
        path = d / ("sim-stock.log" if name == "stock" else name + "/sim.log")
        item["reported_storeidx"] = path.read_text().count(
            "ERROR: vmem address is out of range! opcode = StoreIdx"
        )
        recovered[name] = item
    require(
        recovered["mask01"]["hash"] == recovered["stock"]["hash"], "padding altered MoE"
    )
    require(recovered["fixed01"]["changed_rows"] == 0, "unstable partition")
    return recovered


@torch.inference_mode()
def main(args):
    root = args.root
    runs = root.parent / "runs"
    args.output.mkdir()
    save(args.output / "local.json", components(root))
    save(args.output / "prefix.json", prefix(root))
    save(args.output / "kernel.json", check_kernel(root))
    plan = load_json(root / "uncut/plan.json")
    eos = set(load_json(args.model / "generation_config.json")["eos_token_id"])
    scenarios = [
        ("R1-decode-matched", runs / "R1-decode-matched", False),
        ("R1-tp-projection", runs / "R1-tp-projection-00", False),
        ("pad-cut", root / "pad-cut", True),
        ("pad-full", root / "pad-full", True),
        ("pad-aligned", root / "pad-aligned", True),
        ("aligned", root / "aligned", True),
        ("cpu-g", root / "cpu-g", False),
        ("cpu-sum", root / "cpu-sum", False),
    ]
    metrics = {}
    for label, path, long_only in scenarios:
        metrics[label] = compare_cpu(plan, eos, runs / "R1-T2", path, long_only)
        print(label, metrics[label]["all"], flush=True)
    metrics["pad-pair"] = compare_cpu(
        plan, eos, root / "pad-full", root / "pad-cut", True
    )
    metrics["aligned-pair"] = compare_cpu(
        plan, eos, root / "pad-full", root / "pad-aligned", True
    )
    save(args.output / "cpu.json", metrics)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    main(p.parse_args())
