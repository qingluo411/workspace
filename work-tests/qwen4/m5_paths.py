"""Attribute router-set differences without crossing inputs or changing the R1 target."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def read(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def diff(a, b):
    return (a.sort(-1).values != b.sort(-1).values).any(-1)


def low(x):
    return x.argsort(dim=-1, descending=True, stable=True)[..., :8]


def cpu(x):
    return x.float().softmax(-1).topk(8, -1).indices


def stack(d, k):
    return torch.stack([d[f"{i:02}-{k}"] for i in range(40)])


def positions(x):
    where = x.nonzero()
    return int(where[0, 0]) if len(where) else -1


def compare_routes(a, ai, b, bi):
    """Four cases for the same integer set. Ties under A and B are checked separately."""

    def invalid(scores, chosen, other):
        def multiset(ids):
            return scores.gather(-1, ids).sort(dim=-1).values

        return (multiset(chosen) != multiset(other)).any(-1)

    mismatch = diff(ai, bi)
    bad_a = invalid(a, ai, bi)
    bad_b = invalid(b, bi, ai)
    return {
        "mismatched": mismatch,
        "both_valid": mismatch & ~bad_a & ~bad_b,
        "both_sets_allowed_by_ref_only": mismatch & ~bad_a & bad_b,
        "both_sets_allowed_by_dev_only": mismatch & bad_a & ~bad_b,
        "distinct": mismatch & bad_a & bad_b,
    }


def compare_qsa(d, e):
    groups = []
    for i in range(3, 40, 4):
        k = f"{i:02}-qsa"
        if k not in d or k not in e:
            assert k not in d and k not in e
            continue
        x, y = d[k].long(), e[k].long()
        n = len(x)
        assert x.shape == y.shape == (n, 512)
        maxes = torch.arange(2052, 2052 + n)[:, None] // 4
        for t in [x, y]:
            assert t.min() >= 0 and (t < maxes).all()
            assert (t.sort(-1).values.diff(dim=-1) > 0).all()
        mask = torch.zeros((n, int(maxes.max())), dtype=torch.bool)
        mask.scatter_(1, x, True)
        groups.append((~mask.gather(1, y)).sum(-1))
    if not groups:
        return torch.empty(10, 0, dtype=torch.long)
    return torch.stack(groups)


def decode_weights(raw):
    if raw.dtype != torch.float32 or raw.shape[-1] != 8:
        raise ValueError("unexpected scratch ABI")
    bits = raw.contiguous().view(torch.bfloat16)
    if (bits[..., 1::2] != 0).any():
        raise ValueError("unexpected high halves")
    values = bits[..., ::2].float()
    if (
        not values.isfinite().all()
        or (values < 0).any()
        or (values.sum(-1) - 1).abs().max() > 0.01
    ):
        raise ValueError("invalid weights")
    return values


def get_weight(model):
    root = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    weights = []
    for i in range(40):
        name = f"model.language_model.layers.{i}.mlp.gate.weight"
        with safe_open(model / root[name], framework="pt", device="cpu") as f:
            weights.append(f.get_tensor(name))
    return torch.stack(weights)


def counts(masks, cut):
    out = {}
    for group, sel in [
        ("all", slice(None)),
        ("prompt", slice(None, cut)),
        ("decode", slice(cut, None)),
        ("scored", slice(-32, None)),
    ]:
        out[group] = {"rows": masks["mismatched"][:, sel].numel()}
        for k, m in masks.items():
            out[group][k] = int(m[:, sel].sum())
    return out


def compare(a, d, weight, n, native=True):
    ar = stack(a, "router").float()
    br = stack(d, "router").float()
    idx = stack(a, "indices").long()
    actual = stack(d, "indices").long()
    assert idx.shape == actual.shape == (40, n + 31, 8)
    assert br.shape == ar.shape == (40, n + 31, 256)
    assert ar.isfinite().all() and br.isfinite().all()
    assert torch.equal(idx, cpu(ar)), "independent CPU topk policy mismatch"
    for ids in (actual, idx):
        assert (ids.sort(-1).values.diff(dim=-1) > 0).all()
        assert ids.max() < 256 and ids.min() >= 0
    s = br.topk(9, -1).values
    ref = ar.topk(9, -1).values
    tie = s[..., 7] == s[..., 8]
    same = cpu(br)
    low_br = low(br)
    m = compare_routes(ar, idx, br, actual)
    m.update(
        {
            "topk_invalid": (
                br.gather(-1, actual).sort(dim=-1, descending=True).values != s[..., :8]
            ).any(-1),
            "low_diff": diff(low_br, actual),
            "ref_low_diff": diff(low(ar), idx),
            "ref_tie": ref[..., 7] == ref[..., 8],
            "dev_tie": tie,
            "hf_diff": diff(same, actual),
            "hf_diff_untied": diff(same, actual) & ~tie,
            "residual_hf": diff(same, idx),
            "tie_only_recover": m["mismatched"] & ~diff(same, idx),
            "tie_only_new": ~m["mismatched"] & diff(same, idx),
            "gate_exact": (ar == br).all(-1),
            "gate_exact_diff": (ar == br).all(-1) & m["mismatched"],
            "cpu_bf16_sm_changes": diff(
                br.softmax(-1).bfloat16().topk(8, -1).indices, same
            ),
        }
    )
    record = counts(m, n)
    record["first"] = [
        {
            "layer": i,
            "gate": positions(~m["gate_exact"][i]),
            "route": positions(m["mismatched"][i]),
        }
        for i in range(40)
    ]
    record["layers"] = [{k: int(x[i].sum()) for k, x in m.items()} for i in range(40)]
    record["first_layer"] = {}
    for tag in ("mismatched", "hf_diff", "residual_hf"):
        mask = m[tag][:, -32:]
        record["first_layer"][tag] = torch.where(
            mask.any(0), mask.int().argmax(0), -1
        ).tolist()
    q = compare_qsa(a, d)
    assert q.shape[-1] == max(0, n + 31 - 2051)
    record["qsa"] = {
        "rows": q.numel(),
        "swaps": int(q.sum()),
        "changed": int((q > 0).sum()),
        "max": int(q.max()) if q.numel() else 0,
    }
    if native:
        vals = decode_weights(stack(d, "weights"))
        logits = br.gather(-1, actual)
        weight_diff = (vals - logits.softmax(-1)).abs()
        rounded_diff = vals != logits.softmax(-1).bfloat16().float()
        record["weights"] = {
            "max": float(weight_diff.max()),
            "sum_abs": float(weight_diff.double().sum()),
            "bf16_diff": int(rounded_diff.sum()),
            "total": vals.numel(),
        }
        x = stack(d, "mlp_in")
        y = stack(a, "mlp_in")
        assert x.shape == y.shape == (40, 32, 2048)
        # Repeat the gate matmul on the exact device inputs. Retain shape checks
        # on the CPU reference since a batched CPU GEMM may also round differently.
        matched_input = torch.bmm(x, weight.transpose(1, 2)).float()
        check_input = torch.bmm(y, weight.transpose(1, 2)).float()
        ref_idx = idx[:, -32:]
        ty = actual[:, -32:]
        recpu = cpu(matched_input)
        fp_x = torch.bmm(x.float(), weight.float().transpose(1, 2))
        fp_y = torch.bmm(y.float(), weight.float().transpose(1, 2))
        local = br[:, -32:]
        local_hf = cpu(local)
        exact = (matched_input == local).all(-1)
        record["counterfactual"] = {
            "rows": ty.shape[0] * ty.shape[1],
            "same_gate": int(exact.sum()),
            "same_input_topk": int(diff(recpu, local_hf).sum()),
            "same_input_low": int(diff(low(matched_input), ty).sum()),
            "cpu_projection_check": int(diff(cpu(check_input), ref_idx).sum()),
            "same_input_to_ref": int(diff(recpu, ref_idx).sum()),
            "fp32_input_drift": int(diff(cpu(fp_x), cpu(fp_y)).sum()),
            "fp32_vs_ref": int(diff(cpu(fp_x), ref_idx).sum()),
            "fp32_ref_self": int(diff(cpu(fp_y), ref_idx).sum()),
            "fp32_tie": int((fp_x.topk(9, -1).values[..., 7:].diff(dim=-1) == 0).sum()),
            "local_gate_l2_max": float(
                (
                    (matched_input - local).norm(dim=-1) / matched_input.norm(dim=-1)
                ).max()
            ),
        }
    return record


@torch.inference_mode()
def main(args):
    base = args.root
    root = args.output
    root.mkdir()
    runs = base.parent / "runs"
    ref_plan = json.loads((base / "uncut/plan.json").read_text())
    assert len(ref_plan) == 64
    weight = get_weight(args.model)
    total = defaultdict(Counter)
    peaks = Counter()
    for entry in ref_plan:
        name, n = entry["name"], len(entry["ids"])
        if args.replay_routes:
            assert torch.equal(
                read(args.replay_routes / f"{name}.routes.pt"),
                read(base / "uncut" / f"{name}.routes.pt"),
            )
        device = read(args.trace / f"{name}.rank0.pt")
        for rank in range(1, 4):
            other = read(args.trace / f"{name}.rank{rank}.pt")
            assert len(other) == (90 if n >= 2052 else 80)
            for k, v in other.items():
                assert torch.equal(v, device[k]), (name, rank, k)
        assert torch.equal(
            read(args.trace / f"{name}.pt"),
            read(runs / "M11-wheel-incremental-00" / f"{name}.pt"),
        )
        original = read(base / "uncut" / f"{name}.trace.pt")
        matched = read(base / "matched" / f"{name}.trace.pt") if n >= 2052 else original
        results = {"orig_dev": compare(original, device, weight, n)}
        if n >= 2052:
            results["cut_dev"] = compare(matched, device, weight, n)
            results["orig_cut"] = compare(original, matched, weight, n, False)
        for a, result in results.items():
            for b in (
                "all",
                "prompt",
                "decode",
                "scored",
                "qsa",
                "counterfactual",
                "weights",
            ):
                for k, v in result.get(b, {}).items():
                    if k == "max" or k.endswith("_max"):
                        peaks[f"{a}_{b}_{k}"] = max(peaks[f"{a}_{b}_{k}"], v)
                    else:
                        total[f"{a}_{b}"][k] += v
        (root / f"{name}.json").write_text(json.dumps(results, allow_nan=False))
        print(
            name,
            n,
            results["orig_dev"]["all"]["mismatched"],
            results["orig_dev"]["all"]["low_diff"],
            results["orig_dev"]["all"]["topk_invalid"],
            flush=True,
        )
    for k, values in total.items():
        if k.endswith("_weights"):
            values["mae"] = values["sum_abs"] / values["total"]
    (root / "summary.json").write_text(
        json.dumps({"totals": total, "peaks": peaks}, indent=2, allow_nan=False)
    )
    print("summary", total["orig_dev_all"], peaks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay-routes", type=Path)
    parser.add_argument(
        "--model", type=Path, default=Path("/data/models/Qwen4-35B-A3B")
    )
    main(parser.parse_args())
