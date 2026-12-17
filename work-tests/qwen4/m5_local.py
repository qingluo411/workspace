"""Same-input tests for attention arithmetic before the first MoE."""

import argparse
import os
from pathlib import Path

import torch
from hc_probe import operations, weights
from m5_gdn import error
from m5_paths import read
from m5_report import load_json, require, save
from safetensors import safe_open
from torch.nn import functional as F


def convolution(c):
    seq = c["qkv"]
    w = c["cw"]
    n = len(seq)
    ref = torch.cat([c[k].flatten(1) for k in ("q", "k", "v")], -1)
    fp32 = F.conv1d(seq.T.float()[None], w[:, None].float(), padding=3, groups=2048)[
        0, :, :n
    ].T.contiguous()
    separate = F.silu(fp32.bfloat16())
    merged = F.silu(fp32).bfloat16()
    x = seq.to("dlc")

    def actual(activate):
        state = torch.zeros(1, 3, 2048, dtype=torch.bfloat16, device="dlc")

        def ids(z):
            return torch.tensor(z, dtype=torch.int32).to("dlc")

        out = torch._causal_conv1d(
            x.T,
            w.to("dlc"),
            None,
            state.transpose(1, 2),
            ids([0, n]),
            ids([0]),
            ids([0]).bool(),
            None,
            None,
            None,
            None,
            0,
            False,
            activate,
        )
        return out.T.contiguous(), state.cpu()

    default, s = actual(True)
    exposed, s2 = actual(False)
    require(torch.equal(s, s2), "disabling activation changed state")
    split = F.silu(exposed)
    return {
        "cpu_separate": error(ref, separate),
        "cpu_merged": error(ref, merged),
        "tyd_default": error(ref, default.cpu()),
        "tyd_vs_cpu_merged": error(merged, default.cpu()),
        "preactivation": error(fp32.bfloat16(), exposed.cpu()),
        "tyd_separate": error(ref, split.cpu()),
    }


def hc(c, name, plan, model, weights_cpu):
    key = "model.language_model.embed_tokens.weight"
    file = load_json(model / "model.safetensors.index.json")["weight_map"][key]
    ids = plan[name]["ids"][: len(c["input"])]
    with safe_open(model / file, framework="pt", device="cpu") as f:
        x = f.get_tensor(key)[ids]
    ref = dict(operations(x, weights_cpu))
    require(
        torch.equal(ref["mix"], c["input"]), "CPU HC reconstruction differs from HF"
    )
    wt = {k: v.to("dlc") for k, v in weights_cpu.items()}
    dev = dict(operations(x.to("dlc"), wt))
    errors = {k: error(v, dev[k].cpu()) for k, v in ref.items()}

    # Isolate each nonlinear rounding point without changing upstream operands.
    def local(tag, value):
        errors["local_" + tag] = error(ref[tag], value.cpu())

    def fetch(k):
        return ref[k].to("dlc")

    local("down", F.linear(fetch("norm"), wt["input_mix_weight_down"]))
    local("silu", F.silu(fetch("down") / 4))
    local("up", F.linear(fetch("silu"), wt["input_mix_weight_up"]))
    local("sigmoid", fetch("up").sigmoid())
    local("mix", fetch("mul").mean(-2))
    errors["mean_fp32"] = error(
        ref["mix"], fetch("mul").float().mean(-2).bfloat16().cpu()
    )
    errors["silu_fp32"] = error(
        ref["silu"], F.silu(fetch("down").float() / 4).bfloat16().cpu()
    )
    errors["sigmoid_fp32"] = error(
        ref["sigmoid"], fetch("up").float().sigmoid().bfloat16().cpu()
    )
    z = fetch("mul").float()
    cpu = ref["mul"].float().mean(-2)
    avg = z.mean(-2)
    total = z.sum(-2) * 0.25
    parts = [z[:, i].clone() for i in range(4)]
    ordered = sum(parts[1:], parts[0]) * 0.25
    for k, t in (("average", avg), ("quarter_sum", total), ("ordered", ordered)):
        errors[k + "_raw"] = error(cpu, t.cpu())
        errors[k + "_bf16"] = error(ref["mix"], t.bfloat16().cpu())
    errors["rounding"] = error(ref["mix"], cpu.to("dlc").bfloat16().cpu())
    errors["cpu_rounding"] = error(ref["mix"], cpu.bfloat16())
    # Newton refinement isolates the inverse square root approximation.
    g = fetch("float")
    var = g.square().mean(-1, keepdim=True) + 1e-6
    inv = var.rsqrt()
    corr = inv * (1.5 - (0.5 * var) * inv * inv)
    norm = (g * corr).flatten(-2)
    errors["newton_raw"] = error(ref["rsqrt"], norm.cpu())
    errors["newton_norm"] = error(
        ref["norm"], (norm * (1.0 + wt["hc_norm"].float())).bfloat16().cpu()
    )
    return errors


@torch.inference_mode()
def main(args):
    torch.dlc.set_device(0)
    model = Path(os.environ["Q_MODEL"])
    wc = weights()
    entries = {
        e["name"]: e for e in load_json(args.capture.parent / "matched/plan.json")
    }
    conv = {}
    stages = {}
    for key in load_json(args.capture / "reference.json"):
        c = read(args.capture / f"{key}.pt")
        conv[key] = convolution(c)
        if key.endswith("-00-0"):
            stages[key] = hc(c, key[:4], entries, model, wc)
        print(
            key,
            conv[key]["tyd_default"]["l2"],
            conv[key]["tyd_separate"]["l2"],
            flush=True,
        )
    save(args.output, {"conv": conv, "hc": stages})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    main(p.parse_args())
