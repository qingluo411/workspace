"""Offline, paired layer attribution. Never feed classifications back to the model."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch
from m5_paths import cpu, decode_weights, diff, low, read, stack
from m5_report import indexed, load_json, require, save
from m5_walk import first, relative


def describe(x):
    v = x.float().flatten()
    return {
        "n": len(v),
        "median": float(v.median()),
        "p99": float(v.quantile(0.99)),
        "mean": float(v.mean()),
        "peak": float(v.max()),
        "exact": int((v == 0).sum()),
        "above": int((v > 0.02).sum()),
    }


def audit(x, ref, policy):
    observed = stack(x, "indices").long()
    target = stack(ref, "indices").long()
    require(observed.shape == target.shape, "invalid routing coverage")
    gate = stack(x, "router")[:, -32:].float()
    ref_gate = stack(ref, "router")[:, -32:].float()
    chosen = observed[:, -32:]
    require(
        torch.equal(low(gate), chosen)
        if policy == "low"
        else not diff(cpu(gate), chosen).any(),
        "native policy mismatch",
    )
    weights = decode_weights(stack(x, "weights")[:, -32:])
    ideal = gate.gather(-1, chosen).softmax(-1)
    require((weights - ideal).abs().max() < 0.0025, "invalid expert weights")
    err = diff(observed, target)
    same_tie = diff(cpu(gate), target[:, -32:])
    margin = gate.topk(9, dim=-1).values
    ref_margin = ref_gate.topk(9, dim=-1).values
    tied = margin[:, :, 7] == margin[:, :, 8]
    bound = (gate - ref_gate).abs().amax(-1)
    decisive = ref_margin[:, :, 7] - ref_margin[:, :, 8] > 2 * bound
    require(
        not (decisive & err[:, -32:]).any(), "route changed outside perturbation bound"
    )
    result = {
        "all_mismatch": err.sum(1),
        "prompt": err[:, :-31].sum(1),
        "scored": err[:, -32:],
        "same_policy": same_tie,
        "ties": tied,
        "decisive": decisive,
        "gate_bound": bound,
        "weight_ulp": (weights != ideal.bfloat16().float()).any(-1),
    }
    for tag in ("attn_in", "attn", "mlp_in", "router", "mlp", "out"):
        result[tag] = relative(stack(ref, tag)[:, -32:], stack(x, tag)[:, -32:])
    result["mixer"] = relative(ref["40-mixer"], x["40-mixer"])[None]
    return result


def group_stats(t, mask):
    x = t["scored"][:, mask]
    k = first(x)
    att = first(t["attn"][:, mask] > 0.02)
    before = (torch.arange(40)[:, None] < k[None]) | (k[None] == -1)
    keep = {
        tag: describe(t[tag][:, mask])
        for tag in ("attn_in", "attn", "mlp_in", "router", "mlp", "out", "mixer")
    }
    return {
        "n": x.shape[-1],
        "first": dict(Counter(k.tolist())),
        "first_median": int(k.median()),
        "attn_first": dict(Counter(att.tolist())),
        "mismatch": int(x.sum()),
        "hf_on_live": int(t["same_policy"][:, mask].sum()),
        "before_route_attn": int(((att >= 0) & ((att < k) | (k < 0))).sum()),
        "at_or_before_3": int(((k >= 0) & (k <= 3)).sum()),
        "ties": int(t["ties"][:, mask].sum()),
        "decisive": int(t["decisive"][:, mask].sum()),
        "pre_route_out": describe(t["out"][:, mask][before]) if before.any() else None,
        "stages": keep,
    }


def analyze(tables, base, live):
    masks = {
        "all": torch.ones(len(base), dtype=torch.bool),
        "base_correct": torch.tensor([v["hit"] for v in base.values()]),
        "base_miss": torch.tensor([not v["hit"] for v in base.values()]),
        "base_high": torch.tensor(
            [not v["hit"] and v["margin"] >= 1 for v in base.values()]
        ),
        "candidate_miss": torch.tensor([not live[k]["hit"] for k in base]),
        "candidate_high": torch.tensor(
            [not live[k]["hit"] and live[k]["margin"] >= 1 for k in base]
        ),
    }
    report = {}
    for tag, batches in tables.items():
        series = {
            k: torch.cat([t[k] for t in batches], dim=1)
            for k in batches[0]
            if k not in ("prompt", "all_mismatch")
        }
        require(series["scored"].shape == (40, 2048), "T2 layer count")
        report[tag] = {
            "miss_all": sum(int(t["all_mismatch"].sum()) for t in batches),
            "miss_prompt": sum(int(t["prompt"].sum()) for t in batches),
            "slices": {k: group_stats(series, m) for k, m in masks.items() if m.any()},
        }
        layers = []
        for i in range(40):
            l = {"i": i}
            for k, v in series.items():
                if k == "mixer":
                    continue
                l[k] = int(v[i].sum()) if v.dtype == torch.bool else describe(v[i])
            layers.append(l)
        report[tag]["layers"] = layers
    return report


@torch.inference_mode()
def main(args):
    root = args.root
    runs = root.parent / "runs"
    sample = runs / args.trace
    twin = runs / args.candidate
    plan = load_json(root / "uncut/plan.json")
    base = indexed(load_json(runs / "M11-wheel-incremental-00/decode-diff.json"))
    other = indexed(load_json(twin / "decode-diff.json"))
    tables = defaultdict(list)
    for i, e in enumerate(plan):
        name = e["name"]
        require(
            torch.equal(read(sample / f"{name}.pt"), read(twin / f"{name}.pt")),
            f"observer perturbed {name}",
        )
        ref = read(root / "uncut" / f"{name}.trace.pt")
        new = read(sample / "observed" / f"{i:02}.rank0.pt")
        require(
            new["00-tokens"].flatten().tolist() == e["ids"] + e["labels"][:-1],
            f"token mismatch {name}",
        )
        for rank in range(1, 4):
            data = read(sample / "observed" / f"{i:02}.rank{rank}.pt")
            require(
                len(data) == 40
                and all(torch.equal(new[k], v) for k, v in data.items()),
                f"TP disagreement {name}",
            )
        for layer in range(40):
            require(
                torch.equal(
                    new[f"{layer:02}-shared"] + new[f"{layer:02}-routed"],
                    new[f"{layer:02}-mlp"],
                ),
                f"MoE sum {name} {layer}",
            )
        old = read(runs / "M5d-trace-03" / f"{name}.rank0.pt")
        for label, data, policy in (("base", old, "low"), ("live", new, args.policy)):
            tables[label].append(audit(data, ref, policy))
        print(name, flush=True)
    require(
        [k for e in plan for k in [f"{e['name']}_{t:02}" for t in range(32)]]
        == list(base),
        "bad diagnostic order",
    )
    report = analyze(tables, base, other)
    save(args.output, report)
    for tag, v in report.items():
        s = v["slices"]["all"]
        print(
            tag,
            v["miss_all"],
            s["mismatch"],
            s["hf_on_live"],
            s["stages"]["mixer"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--trace", default="M5n-observe-00")
    p.add_argument("--candidate", default="M5n-parts-all-00")
    p.add_argument("--policy", choices=("low", "hf"), default="low")
    main(p.parse_args())
