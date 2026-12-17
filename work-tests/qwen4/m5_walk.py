"""Follow all scored rows, from the first attention input to the unmodified LM head."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch
from m5_paths import compare_qsa, cpu, decode_weights, diff, low, read, stack
from m5_report import load_json, require, save
from safetensors import safe_open
from torch.nn import functional as F


def relative(a, b):
    return (a.float() - b.float()).norm(dim=-1) / a.float().norm(dim=-1).clamp_min(
        1e-12
    )


def first(mask):
    return torch.where(mask.any(0), mask.int().argmax(0), -1)


def head_check(weight, ref_logits, observed, ref_x, x):
    """Recompute the full vocabulary in the single-row shape of CPU R1."""
    a, b = ref_logits.float(), observed.float()
    a_cpu = F.linear(ref_x[None], weight)[0].float()
    b_cpu = F.linear(x[None], weight)[0].float()
    require(torch.equal(a_cpu, a), "CPU one-row head does not reproduce R1")
    gold, pick = int(a.argmax()), int(b.argmax())
    top = torch.stack([a.topk(10).indices, b.topk(10).indices]).unique()
    w = weight.index_select(0, top).double()
    pairs = torch.stack([ref_x, x]).double() @ w.T

    def entry(s):
        return {
            "top1": int(s.argmax()),
            "gap": float(s[gold] - s[pick]),
            "maxima": int((s == s.max()).sum()),
        }

    def precise(s):
        return {
            "top1_in_union": int(top[s.argmax()]),
            "gap": float(s[top == gold] - s[top == pick]),
        }

    return {
        "ref": entry(a),
        "observed": entry(b),
        "same_input_cpu": entry(b_cpu),
        "ref_fp64": precise(pairs[0]),
        "same_input_fp64": precise(pairs[1]),
        "same_input_head_max": float((b_cpu - b).abs().max()),
        "same_input_head_values": int((b_cpu != b).sum()),
        "mixer_l2": float(relative(ref_x, x)),
    }


def route_check(a, d):
    ref = stack(a, "indices").long()
    actual = stack(d, "indices").long()
    require(not diff(ref, actual).any(), "incorrect masked route")
    scores = stack(d, "router").float()
    real = decode_weights(stack(d, "weights"))
    normalized = scores.gather(-1, actual).softmax(-1)
    require((real - normalized).abs().max() < 0.0025, "bad routed weights")
    naive = low(scores)
    selected = scores.gather(-1, actual)
    legal = (
        selected.sort(-1, descending=True).values == scores.topk(8, -1).values
    ).all(-1)
    return {
        "all": legal.numel(),
        "scored": legal[:, -32:].numel(),
        "raw_different": int(diff(naive, actual).sum()),
        "raw_scored": int(diff(naive, actual)[:, -32:].sum()),
        "legal_different": int((legal & diff(naive, actual)).sum()),
        "legal_scored": int((legal & diff(naive, actual))[:, -32:].sum()),
        "hf_scored": int(diff(cpu(scores[:, -32:]), ref[:, -32:]).sum()),
        "hf_all": int(diff(cpu(scores), ref).sum()),
    }


def summarize_values(tt):
    v = tt.flatten()
    return {
        "count": len(v),
        "median": float(v.median()),
        "p95": float(v.quantile(0.95)),
        "max": float(v.max()),
        "above_002": int((v > 0.02).sum()),
        "exact": int((v == 0).sum()),
    }


def describe(a, d):
    indices_a = stack(a, "indices")[:, -32:].long()
    indices_b = stack(d, "indices")[:, -32:].long()
    routes = diff(indices_a, indices_b)
    raw = stack(d, "router")[:, -32:].float()
    alternate = diff(cpu(raw), indices_b)
    same = ~diff(cpu(raw), indices_a)
    where = first(routes)
    stats = {}
    for tag in ("attn_in", "attn", "mlp_in", "router", "mlp", "out"):
        stats[tag] = relative(
            torch.stack([a[f"{i:02}-{tag}"][-32:] for i in range(40)]),
            torch.stack([d[f"{i:02}-{tag}"][-32:] for i in range(40)]),
        )
    mixer = relative(a["40-mixer"], d["40-mixer"])
    boundaries = {tag: (first(v > 0), first(v > 0.02)) for tag, v in stats.items()}
    results = []
    for t in range(32):
        i = int(where[t])
        row = {
            "routes": int(routes[:, t].sum()),
            "first_route": i,
            "tie_disagrees_here": bool(i >= 0 and alternate[i, t]),
            "hf_policy_recovers_here": bool(i >= 0 and same[i, t]),
            "mixer": float(mixer[t]),
        }
        for tag, (nz, above) in boundaries.items():
            row[tag + "_first"] = int(nz[t])
            row[tag + "_above"] = int(above[t])
        results.append(row)
    stats["mixer"] = mixer[None]
    return results, stats


@torch.inference_mode()
def main(args):
    study = args.root
    runs = study.parent / "runs"
    plan = load_json(study / "uncut/plan.json")
    high = load_json(args.report / "high.json")
    remain = load_json(args.report / "residual.json")
    args.out.mkdir()
    idx = load_json(args.model / "model.safetensors.index.json")["weight_map"][
        "lm_head.weight"
    ]
    with safe_open(args.model / idx, framework="pt", device="cpu") as f:
        w = f.get_tensor("lm_head.weight")
    totals = Counter()
    sparse = defaultdict(Counter)
    tables = defaultdict(dict)
    heads = defaultdict(dict)
    collect = defaultdict(lambda: defaultdict(list))
    for e in plan:
        name = e["name"]
        ref = read(study / "uncut" / f"{name}.trace.pt")
        y = read(runs / "R1-T2" / f"{name}.pt")
        for group, root in (("base", "M5d-trace-03"), ("audit", "M5d-route-audit-00")):
            d = read(runs / root / f"{name}.rank0.pt")
            if group == "audit":
                for i in range(1, 4):
                    other = read(runs / root / f"{name}.rank{i}.pt")
                    require(
                        len(other) == (90 if len(e["ids"]) >= 2052 else 80)
                        and all(torch.equal(v, d[k]) for k, v in other.items()),
                        "rank mismatch",
                    )
                totals.update(route_check(ref, d))
            if len(e["ids"]) >= 2052:
                delta = compare_qsa(ref, d)
                sparse[group].update(
                    rows=delta.numel(),
                    swaps=int(delta.sum()),
                    changed=int((delta > 0).sum()),
                )
                if group == "base":
                    qsa_path = runs / "M5d-qsa-trace-00"
                    for rank in range(4):
                        qsa = read(qsa_path / f"{name}.rank{rank}.pt")
                        for i in range(3, 40, 4):
                            k = f"{i:02}-qsa"
                            require(
                                torch.equal(ref[k], qsa[k]),
                                f"QSA replay mismatch {name}/{rank}/{k}",
                            )
            data, stats = describe(ref, d)
            for k, v in stats.items():
                collect[group][k].append(v)
            x = read(runs / root / f"{name}.pt")
            for t, entry in enumerate(data):
                label = f"{name}_{t:02}"
                tables[group][label] = entry
                if label in high or label in remain:
                    heads[group][label] = head_check(
                        w, y[t], x[t], ref["40-mixer"][t], d["40-mixer"][t]
                    )
        print(name, totals, flush=True)
    summary = {}
    for group, stats in collect.items():
        summary[group] = {}
        for tag, items in stats.items():
            v = torch.cat(items, 1)
            summary[group][tag] = {
                "all": summarize_values(v),
                "layers": [summarize_values(row) for row in v],
            }
    save(args.out / "routes.json", totals)
    save(args.out / "sparse.json", sparse)
    save(args.out / "l2.json", summary)
    save(args.out / "heads.json", heads)
    save(args.out / "walk.json", tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--model", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    main(p.parse_args())
