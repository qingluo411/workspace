"""Find the first CPU prefix difference before the first chunk boundary.

Capture eager HF. Replay only the routed branch with zero-padded GEMM batches
at the original row indices, never with future token values.
"""

import argparse
import json
from pathlib import Path

import torch
from m5_paths import read
from official import load
from torch.nn import functional as F


def difference(x, y):
    n = min(len(x), len(y))
    assert x.shape[1:] == y.shape[1:] and x.dtype == y.dtype
    a, b = x[:n], y[:n]
    delta = (a.float() - b.float()).abs()
    mask = (a != b).reshape(n, -1).any(-1)
    return {
        "values": int(delta.count_nonzero()),
        "max": float(delta.max()),
        "rows": int(mask.sum()),
        "first": int(mask.int().argmax()) if mask.any() else -1,
    }


class Done(Exception):
    pass


def capture(network, seq, count, override=None):
    records = {}
    handles = []

    def hook(i, name):
        def tap(module, args, kwargs, y):
            x = kwargs.get("hidden_states", args[0] if args else None)

            def keep(key, z):
                assert z.numel() % len(seq) == 0
                records[f"{i:02}-{key}"] = z.detach().reshape(len(seq), -1).clone()

            if name in ("mlp", "attn", "norm"):
                keep(name + "_in", x)
            if name == "router":
                keep("indices", y[2])
                keep("weights", y[1])
            if name == "routed" and i == 0 and override is not None:
                assert y.shape == override.shape
                y = override
                keep(name, y)
                return y
            keep(name, y[0] if isinstance(y, tuple) else y)

        return tap

    def stop(module, args):
        raise Done

    for i in range(count):
        layer = network.model.layers[i]
        attn = layer.linear_attn
        stages = {
            "hc": layer.attn_hyper_connection,
            "qkv": attn.in_proj_qkv,
            "b": attn.in_proj_b,
            "a": attn.in_proj_a,
            "z": attn.in_proj_z,
            "norm": attn.norm,
            "attn": attn,
            "hc2": layer.mlp_hyper_connection,
            "shared": layer.mlp.shared_expert,
            "router": layer.mlp.gate,
            "routed": layer.mlp.experts,
            "shared_gate": layer.mlp.shared_expert_gate,
            "mlp": layer.mlp,
            "out": layer,
        }
        if layer.ple is not None:
            stages["ple"] = layer.ple
        for key, module in stages.items():
            handles.append(module.register_forward_hook(hook(i, key), with_kwargs=True))
    handles.append(network.model.layers[count].register_forward_pre_hook(stop))
    try:
        network(
            input_ids=torch.tensor([seq]), cache=None, use_cache=True, logits_to_keep=1
        )
    except Done:
        return records
    finally:
        for handle in handles:
            handle.remove()
    raise RuntimeError("prefix did not reach the expected boundary")


def expert_probe(layer, full, cut):
    """Test size sensitivity independently at each linear and at both together."""
    x = cut["00-mlp_in"]
    n = len(x)
    keys = ("00-mlp_in", "00-indices", "00-weights")
    for k in keys:
        if not torch.equal(cut[k], full[k][:n]):
            raise ValueError(f"cannot isolate GEMM shapes, first-layer {k} changed")
    mlp = layer.mlp.experts
    dest = {k: torch.zeros_like(x) for k in ("cut", "gate", "down", "both", "compact")}
    details = {}
    for expert in cut["00-indices"].unique(sorted=True).tolist():
        p, t = torch.where(full["00-indices"].T == expert)
        active = t < n
        m = len(t)
        p, t = p[active], t[active]
        indices = active.nonzero().flatten()
        assert t.unique().numel() == len(t)
        inputs = x[t]
        weight = cut["00-weights"][t, p, None]

        def padded(z, w, compact=False, indices=indices, m=m):
            slots = torch.arange(len(z)) if compact else indices
            block = z.new_zeros(m, z.size(-1))
            block[slots] = z
            return F.linear(block, w)[slots]

        def act(z):
            gate, up = z.chunk(2, -1)
            return mlp.act_fn(gate) * up

        gu, down = mlp.gate_up_proj[expert], mlp.down_proj[expert]
        c = F.linear(inputs, gu)
        g = padded(inputs, gu)
        temp = act(c)
        d = F.linear(temp, down)
        d2 = padded(temp, down)
        all_results = {
            "cut": d,
            "gate": F.linear(act(g), down),
            "down": d2,
            "both": padded(act(g), down),
            "compact": padded(act(padded(inputs, gu, True)), down, True),
        }
        if not torch.equal(c, g) or not torch.equal(d, d2):
            details[expert] = {
                "cut": len(t),
                "full": m,
                "gate_values": int((c != g).sum()),
                "down_values": int((d != d2).sum()),
                "gate_tokens": t[(c != g).any(-1)].tolist(),
                "down_tokens": t[(d != d2).any(-1)].tolist(),
            }
        for k, z in all_results.items():
            dest[k].index_add_(0, t, (z * weight).to(x.dtype))
    assert torch.equal(dest["cut"], cut["00-routed"])
    return {
        "changed_experts": details,
        "residual": {k: difference(full["00-routed"], v) for k, v in dest.items()},
    }, dest["both"]


@torch.inference_mode()
def main(args):
    assert 2 <= args.layers <= 3
    args.output.mkdir()
    plan = json.loads((args.root / "matched/plan.json").read_text())
    net = load(args.model)
    print(torch.get_num_threads(), torch.backends.cpu.get_cpu_capability(), flush=True)
    for e in plan:
        name, seq = e["name"], e["ids"]
        if len(e["ends"]) < 2 or (args.cases and name not in args.cases):
            continue
        n = e["ends"][0]
        full = capture(net, seq, args.layers)
        cut = capture(net, seq[:n], args.layers)
        for mode, trace in (("uncut", full), ("matched", cut)):
            orig = read(args.root / mode / f"{name}.trace.pt")
            for i in range(args.layers):
                key = f"{i:02}-router"
                assert torch.equal(trace[key], orig[key][: len(trace[key])]), (
                    name,
                    mode,
                    key,
                )
        report = {
            "length": len(seq),
            "chunk": n,
            "prefix": {k: difference(full[k], cut[k]) for k in full},
        }
        result, padded = expert_probe(net.model.layers[0], full, cut)
        report["replay"] = result
        rerun = capture(net, seq[:n], args.layers, padded)
        report["corrected"] = {k: difference(full[k], rerun[k]) for k in full}
        print(
            name,
            [k for k, v in report["prefix"].items() if v["rows"]][:4],
            len(result["changed_experts"]),
            result["residual"]["both"],
            [k for k, v in report["corrected"].items() if v["rows"]][:4],
            flush=True,
        )
        (args.output / f"{name}.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="/data/models/Qwen4-35B-A3B")
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--cases", nargs="+")
    main(p.parse_args())
