"""Follow layer zero on both sides of actual and 512-aligned CPU prefill boundaries."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from m5_paths import read
from m5_prefix import difference
from m5_report import load_json, require, save
from official import load
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


def layer_zero(model, ids, ends):
    layer = model.layers[0]
    a = layer.linear_attn
    assert layer.ple is None
    cache = hf.DynamicCache(config=model.config)
    start = 0
    parts = defaultdict(list)

    def hook(name):
        def tap(module, args, result):
            x = result[0] if isinstance(result, tuple) else result
            if name == "norm":
                parts["core"].append(args[0].reshape(-1, 4096).clone())
                x = x.reshape(-1, 4096)
            if name == "router":
                parts["indices"].append(result[2].clone())
            parts[name].append(x.reshape(-1, x.size(-1)).clone())

        return tap

    handles = [
        module.register_forward_hook(hook(name))
        for name, module in (
            ("qkv", a.in_proj_qkv),
            ("a", a.in_proj_a),
            ("b", a.in_proj_b),
            ("z", a.in_proj_z),
            ("norm", a.norm),
            ("router", layer.mlp.gate),
        )
    ]
    base = hf.torch_chunk_gated_delta_rule

    def observe(q, k, v, g, beta, **kwargs):
        for key, t in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
            parts[key].append(t.flatten(2)[0].clone())
        return base(q, k, v, g=g, beta=beta, **kwargs)

    hf.torch_chunk_gated_delta_rule = observe
    try:
        for end in ends:
            x = model.embed_tokens(torch.tensor([ids[start:end]])).repeat(
                1, 1, model.config.hc_count
            )
            y, h, w = layer.attn_hyper_connection(x)
            parts["attn_in"].append(y[0])
            u = a(y, cache=cache)
            parts["attn"].append(u[0])
            y, h, w = layer.mlp_hyper_connection(
                h + (u.unsqueeze(-2) * w.unsqueeze(-1)).flatten(-2)
            )
            parts["mlp_in"].append(y[0])
            layer.mlp.gate(y)
            start = end
        return {k: torch.cat(v, 0) for k, v in parts.items()}
    finally:
        hf.torch_chunk_gated_delta_rule = base
        for h in handles:
            h.remove()


@torch.inference_mode()
def main(args):
    net = load(args.model)
    args.output.mkdir()
    for e in load_json(args.root / "matched/plan.json"):
        if len(e["ends"]) == 1:
            continue
        ids = e["ids"]
        name = e["name"]
        n = len(ids)
        runs = {}
        for mode, edges in (
            ("uncut", [n]),
            ("matched", e["ends"]),
            ("aligned", [*range(512, n, 512), n]),
        ):
            t = layer_zero(net.model, ids, edges)
            if mode != "aligned":
                target = read(args.root / mode / f"{name}.trace.pt")["00-router"][:n]
                require(
                    torch.equal(target, t["router"]),
                    f"HF layer 0 reproduction failed {name}/{mode}",
                )
            runs[mode] = t
        stats = {}
        ref = runs["uncut"]
        for label in ("matched", "aligned"):
            stats[label] = {k: difference(v, runs[label][k]) for k, v in ref.items()}
        stats["edges"] = e["ends"]
        print(
            name,
            {
                j: [(k, v["first"]) for k, v in stats[j].items() if v["values"]]
                for j in ("matched", "aligned")
            },
            flush=True,
        )
        save(args.output / f"{name}.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", default="/data/models/Qwen4-35B-A3B")
    main(p.parse_args())
