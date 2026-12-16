"""Compare independent HF inputs, fused router decisions, and same-input MoE replays."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from compare import metrics


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_same_input(layer, data):
    x = torch.stack([record[f"{layer[0]:02}-mlp_in"] for record in data])
    mlp = layer[1].mlp
    router, _weights, selected = mlp.gate(x)
    native = mlp(x.unsqueeze(0))[0]
    actual = torch.stack([record[f"{layer[0]:02}-indices"] for record in data]).long()
    assert (
        actual.shape == selected.shape
        and int(actual.min()) >= 0
        and int(actual.max()) < router.shape[-1]
    ), actual
    assert all(len(row.unique()) == 8 for row in actual)
    # Recompute the same selected experts, retaining HF's normalization on the same inputs.
    w = router.float().softmax(-1).gather(1, actual)
    w /= w.sum(1, keepdim=True)
    shared = mlp.shared_expert(x) * mlp.shared_expert_gate(x).sigmoid()
    same = mlp.experts(x, actual, w.to(router.dtype)) + shared
    return zip(router, selected, native, same, strict=True)


@torch.inference_mode()
def report(root, ref, full):
    mirror = [
        json.loads(line)
        for line in (root / "margin/mirror.jsonl").read_text().splitlines()
    ]
    assert mirror and all(row[3] for row in mirror), (
        "duplicate launcher changed the model output"
    )
    names = sorted(f.name for f in (root / "margin").glob("*_??.pt"))
    if full:
        from official import load

        assert sorted(f.name for f in ref.glob("*_??.pt")) == names
        assert sum(row[2] for row in mirror) == 40 * len(names)
        model = load("/data/models/Qwen4-35B-A3B").model
    assert names
    hf = [read(ref / name) for name in names]
    device = [read(root / "margin" / name) for name in names]
    report = {name: [] for name in names}
    for i in range(40):
        recalculated = (
            list(check_same_input((i, model.layers[i]), device)) if full else []
        )
        for j, (name, a, b) in enumerate(zip(names, hf, device, strict=True)):

            def at(data, tag, layer=i):
                return data[f"{layer:02}-{tag}"]

            comp = {
                tag: metrics(at(b, tag), at(a, tag))
                for tag in ("attn_in", "attn", "mlp_in", "router", "mlp", "out")
            }
            gate = at(b, "router").float()
            score = gate.topk(9).values
            actual = at(b, "indices").long()
            assert (
                len(set(actual.tolist())) == 8
                and 0 <= int(actual.min()) <= int(actual.max()) < gate.numel()
            ), actual
            raw = at(b, "weights")
            # The native launcher's FP32 scratch stores BF16 payloads in the low
            # half-word per selected expert on the observed TYD kernel.
            if raw.dtype == torch.float32 and (raw.view(torch.int32) >> 16).eq(0).all():
                weights = raw.view(torch.bfloat16)[::2].float()
            else:
                weights = raw.float()
            assert abs(float(weights.sum()) - 1.0) < 0.01, weights
            chosen = gate[actual]
            reference_ids = at(a, "router").float().softmax(-1).topk(8).indices
            same_gate = gate.softmax(-1).topk(8).indices
            low_first = gate.argsort(descending=True, stable=True)[:8]
            record = {
                "layer": i,
                "metrics": comp,
                "ids": actual.tolist(),
                "r1": reference_ids.tolist(),
                "low_first_diff": len(set(low_first.tolist()) - set(actual.tolist())),
                "gap": float(score[7] - score[8]),
                "kth_deficit": float(score[7] - chosen.min()),
                "set_diff": len(set(reference_ids.tolist()) - set(actual.tolist())),
                "same_gate_diff": len(set(same_gate.tolist()) - set(actual.tolist())),
                "weight_max": float((weights - chosen.softmax(-1)).abs().max()),
            }
            if full:
                router, selected, native, same = recalculated[j]
                record.update(
                    same_input_router=metrics(at(b, "router"), router),
                    same_input_mlp=metrics(at(b, "mlp"), native),
                    same_experts_mlp=metrics(at(b, "mlp"), same),
                    same_input_diff=len(set(selected.tolist()) - set(actual.tolist())),
                )
            report[name].append(record)
    (root / "margin-results.json").write_text(json.dumps(report, allow_nan=False))
    rows = [r for case in report.values() for r in case]
    print("cases", len(names), "layer-rows", len(rows), "mirrors", len(mirror))
    for key in [
        "set_diff",
        "same_gate_diff",
        "low_first_diff",
        "kth_deficit",
        "weight_max",
    ]:
        print(
            key,
            "nonzero",
            sum(r[key] > 0 for r in rows),
            "max",
            max(r[key] for r in rows),
        )
    print(
        "first different route",
        Counter(
            next((r["layer"] for r in case if r["set_diff"]), None)
            for case in report.values()
        ),
    )
    print(
        "first output L2 > 2%",
        Counter(
            next((r["layer"] for r in case if r["metrics"]["out"][1] > 0.02), None)
            for case in report.values()
        ),
    )
    if full:
        for key in ["same_input_router", "same_input_mlp", "same_experts_mlp"]:
            print(
                key,
                "L2 > 2%",
                sum(r[key][1] > 0.02 for r in rows),
                "max",
                max(r[key][1] for r in rows),
                "min_cos",
                min(r[key][0] for r in rows),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("ref", type=Path)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    report(args.root, args.ref, args.full)
