"""Counterfactual CPU mixer and full-vocabulary head on every observed missed row."""

import argparse
from pathlib import Path

import torch
from m5_paths import read
from m5_report import load_json, require, save
from m5_walk import head_check
from safetensors import safe_open
from torch.nn import functional as F
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


@torch.inference_mode()
def run(args):
    checkpoint = load_json(args.model / "model.safetensors.index.json")["weight_map"]

    def weight(k):
        with safe_open(args.model / checkpoint[k], framework="pt", device="cpu") as f:
            return f.get_tensor(k)

    w = weight("lm_head.weight")
    config = hf.Qwen4MoeTextConfig(
        **load_json(args.model / "config.json")["text_config"]
    )
    module = hf.Qwen4MoeTextGatedResidual(config, use_combine=False).bfloat16().eval()
    module.load_state_dict(
        {
            k: weight("model.language_model.hyper_connection_mixer." + k)
            for k in module.state_dict()
        }
    )
    runs = args.root.parent / "runs"
    positions = load_json(args.report / "positions.json")
    groups = {
        "base": ("M5d-trace-03", {k: v for k, v in positions.items() if not v["hit"]}),
        "route": ("M5d-route-audit-00", load_json(args.report / "residual.json")),
    }
    table = {}

    def mixer(x, n):
        # The HC has no cross-token dependencies. Match the reference GEMM
        # shape for the final prompt position as well as for one-token decode.
        return module(x[None, None, :].expand(1, n, -1).contiguous())[0, -1].clone()

    for which, (source, selected) in groups.items():
        stats = {}
        for name in sorted({e["case"] for e in selected.values()}):
            ref = read(args.root / "uncut" / f"{name}.trace.pt")
            dev = read(runs / source / f"{name}.rank0.pt")
            a = read(runs / "R1-T2" / f"{name}.pt")
            b = read(runs / source / f"{name}.pt")
            n = len(load_json(runs / "R1-T2" / f"{name}.json")["input_ids"])
            for k, entry in selected.items():
                if entry["case"] != name:
                    continue
                t = entry["step"]
                ca, cb = ref["40-mixer"][t], dev["40-mixer"][t]
                out = head_check(w, a[t], b[t], ca, cb)
                m = n if t == 0 else 1
                require(
                    torch.equal(mixer(ref["39-out"][t], m), ca),
                    f"CPU mixer reproduction {k}",
                )
                f = mixer(dev["39-out"][t], m)
                y = F.linear(f[None], w).float()[0]
                out["same_residual_cpu"] = int(y.argmax())
                out["same_residual_mixer_l2"] = float(
                    (f.float() - cb.float()).norm() / f.float().norm()
                )
                out["margin"] = entry["margin"]
                out["after_stop"] = entry["after_stop"]
                stats[k] = out
            print(which, name, len(stats), flush=True)
        require(stats.keys() == selected.keys(), "incomplete tail coverage")
        table[which] = stats
        print(
            which,
            "head changed",
            sum(
                x["same_input_cpu"]["top1"] != x["observed"]["top1"]
                for x in stats.values()
            ),
            "mixer changed",
            sum(
                x["same_residual_cpu"] != x["observed"]["top1"] for x in stats.values()
            ),
            "recovered",
            sum(x["same_residual_cpu"] == x["ref"]["top1"] for x in stats.values()),
            flush=True,
        )
    save(args.output, table)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    run(p.parse_args())
