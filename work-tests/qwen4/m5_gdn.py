"""Capture real HF prefill tensors, then replay the same local GDN inputs on TYD."""

import argparse
from pathlib import Path

import torch
from m5_paths import read
from m5_report import load_json, require, save
from torch.nn import functional as F


def error(ref, x):
    require(ref.shape == x.shape and x.isfinite().all(), "invalid tensor")
    a, b = ref.float(), x.float()
    return {
        "l2": float((a - b).norm() / a.norm().clamp_min(1e-12)),
        "max": float((a - b).abs().max()),
        "changed": int((a != b).sum()),
        "total": a.numel(),
    }


def shard_qkv(x, rank):
    return torch.cat(
        [v.chunk(4, -1)[rank] for v in x.split((2048, 2048, 4096), -1)], -1
    )


def collect(args):
    from official import load
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

    net = load(args.model)
    plan = load_json(args.root / "matched/plan.json")
    base = hf.torch_chunk_gated_delta_rule
    active = [None]
    saved = {}

    def capture(q, k, v, g, beta, **kwargs):
        out, state = base(q, k, v, g=g, beta=beta, **kwargs)
        if active[0] is not None:
            assert g.dtype == torch.float32 and beta.dtype == q.dtype == torch.bfloat16
            assert kwargs["initial_state"] is None and kwargs["use_qk_l2norm_in_kernel"]
            saved[active[0]].update(
                q=q[0], k=k[0], v=v[0], beta=beta[0], g=g[0], out=out[0], state=state[0]
            )
        return out, state

    hf.torch_chunk_gated_delta_rule = capture

    def begin(i):
        def before(module, inputs, kwargs):
            active[0] = i
            saved[i] = {
                "input": inputs[0][0],
                "A": module.A_log,
                "dt": module.dt_bias,
                "cw": module.conv1d.weight.squeeze(1),
                "norm_weight": module.norm.weight,
            }

        return before

    def tap(i, name):
        def hook(module, inputs, out):
            saved[i][name] = out[0]

        return hook

    def finish(module, inputs, out):
        active[0] = None

    layers = (0, 1, 10, 20, 38)
    for i in layers:
        att = net.model.layers[i].linear_attn
        att.register_forward_pre_hook(begin(i), with_kwargs=True)
        att.register_forward_hook(finish)
        for k in ("qkv", "z", "a", "b"):
            getattr(att, "in_proj_" + k).register_forward_hook(tap(i, k))
    meta = {}
    for e in plan:
        name = e["name"]
        if name not in args.cases:
            continue
        n = e["ends"][0]
        saved.clear()
        y = net(
            input_ids=torch.tensor([e["ids"][:n]]), use_cache=True, logits_to_keep=1
        )
        if n == len(e["ids"]):
            require(
                torch.equal(
                    y.logits[0, -1].float(),
                    read(args.root.parent / "runs/R1-T2" / f"{name}.pt")[0],
                ),
                "HF capture changed logits",
            )
        for i in layers:
            d = saved[i]
            require(torch.equal(d["beta"], d["b"].sigmoid()), "beta semantics")
            require(
                torch.equal(
                    d["g"], -d["A"].float().exp() * F.softplus(d["a"].float() + d["dt"])
                ),
                "g semantics",
            )
            for r in range(4):
                part = {}
                for k in ("q", "k", "v", "out", "beta", "g", "a", "b"):
                    part[k] = d[k].chunk(4, 1)[r].contiguous().clone()
                for k in ("A", "dt", "state"):
                    part[k] = d[k].chunk(4, 0)[r].contiguous().clone()
                part["qkv"] = shard_qkv(d["qkv"], r)
                part["cw"] = shard_qkv(d["cw"].T, r).T.contiguous()
                part["z"] = d["z"].view(n, 32, 128).chunk(4, 1)[r].contiguous().clone()
                part["norm_weight"] = d["norm_weight"].detach().clone()
                part["input"] = d["input"].clone()
                part["qnorm"] = hf.l2norm(part["q"].float()).bfloat16()
                part["knorm"] = hf.l2norm(part["k"].float()).bfloat16()

                def local(rounded_qk, rounded_g, high_beta, p=part):
                    out, state = base(
                        p["qnorm" if rounded_qk else "q"][None],
                        p["knorm" if rounded_qk else "k"][None],
                        p["v"][None],
                        g=p["g"][None].bfloat16().float()
                        if rounded_g
                        else p["g"][None],
                        beta=p["b"].float().sigmoid()[None]
                        if high_beta
                        else p["beta"][None],
                        use_qk_l2norm_in_kernel=not rounded_qk,
                        output_final_state=True,
                    )
                    return out[0], state[0]

                rec = {}
                for lab, opts in {
                    "split": (False, False, False),
                    "qk_bf16": (True, False, False),
                    "g_bf16": (False, True, False),
                    "both": (True, True, False),
                    "beta_fp32": (False, False, True),
                }.items():
                    out, state = local(*opts)
                    rec[lab] = error(part["out"], out)
                    rec[lab + "_state"] = error(part["state"], state)
                    if lab == "both":
                        part["bf16_rule"] = out.clone()
                key = f"{name}-{i:02}-{r}"
                torch.save(part, args.dest / f"{key}.pt")
                meta[key] = rec
            print(name, n, i, rec["split"], rec["both"], flush=True)
    assert len(meta) == len(args.cases) * len(layers) * 4
    save(args.dest / "reference.json", meta)


def on_device(args):
    torch.dlc.set_device(0)
    if args.native:
        torch.ops.load_library(str(args.native / "binding/qwen4_gdn.so"))
    items = load_json(args.capture / "reference.json")
    stats = {}
    for key in items:
        c = read(args.capture / f"{key}.pt")
        n = len(c["q"])
        d = {k: v.contiguous().to("dlc") for k, v in c.items() if k != "input"}

        def ids(seq):
            return torch.tensor(seq, dtype=torch.int32).to("dlc")

        loc = ids([0, n])
        conv_ref = torch.cat([c[k].flatten(1) for k in ("q", "k", "v")], -1)

        def prep(x, norm, d=d):
            return torch.dlc_fused_post_conv_prep_bf16(
                x,
                d["a"],
                d["b"],
                d["A"].float(),
                d["dt"],
                4,
                128,
                128,
                norm,
                False,
                1e-6,
                20.0,
            )

        fields = prep(conv_ref.to("dlc"), True)
        results = {}
        for name, actual in zip(
            ("qnorm", "knorm", "v", "g", "beta"), fields, strict=True
        ):
            ref = c[name]
            if name in ("beta", "g"):
                results[name + "_raw"] = error(ref, actual.cpu())
                actual = actual.bfloat16()
                ref = ref.bfloat16()
            results[name] = error(ref, actual.cpu())
        conv_state = torch.zeros(1, 3, 2048, dtype=torch.bfloat16, device="dlc")
        conv = torch._causal_conv1d(
            d["qkv"].T,
            d["cw"],
            None,
            conv_state.transpose(1, 2),
            loc,
            ids([0]),
            ids([0]).bool(),
            None,
            None,
            None,
            None,
            0,
            False,
            True,
        ).T.contiguous()
        results["conv"] = error(conv_ref, conv.cpu())

        def chunk(arr, loc=loc):
            q, k, v, g, b = arr
            h = torch.zeros(1, 8, 128, 128, dtype=torch.bfloat16, device="dlc")
            out, st = torch.chunk_gated_delta_rule(
                q[None],
                k[None],
                v[None],
                g[None].bfloat16(),
                b[None].bfloat16(),
                None,
                h.transpose(-1, -2),
                True,
                loc,
                False,
                False,
            )
            return out[0].cpu(), st[0].cpu()

        for lab, t in (
            ("core", [d[k] for k in ("qnorm", "knorm", "v", "g", "beta")]),
            ("prep_core", fields),
            ("conv_prep_core", prep(conv, True)),
        ):
            out, st = chunk(t)
            results[lab] = error(c["out"], out)
            results[lab + "_state"] = error(c["state"], st)
            results[lab + "_vs_bf16_rule"] = error(c["bf16_rule"], out)
        if args.native:
            for lab, (q, k, v, g, b) in (
                ("native", [d[k] for k in ("q", "k", "v", "g", "beta")]),
                ("native_prep", prep(conv_ref.to("dlc"), False)),
            ):
                initial = torch.zeros(1, 8, 128, 128, dtype=torch.float32, device="dlc")
                out, st = torch.ops.qwen4_tyd.gdn128(
                    q,
                    k,
                    v,
                    g.float(),
                    b.bfloat16().float(),
                    initial,
                    loc,
                    128**-0.5,
                    True,
                )
                results[lab] = error(c["out"], out.cpu())
                results[lab + "_state"] = error(c["state"], st[0].cpu())
        stats[key] = results
        print(
            key,
            n,
            {
                k: round(v["l2"], 6)
                for k, v in results.items()
                if not k.endswith("_rule")
            },
            flush=True,
        )
    libs = {
        s.split()[-1]
        for s in Path("/proc/self/maps").read_text().splitlines()
        if "libcustom_dlc_perf_lib.so" in s
    }
    expected = (
        args.native / "build/dlc_src/libcustom_dlc_perf_lib.so"
        if args.native
        else Path("/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so")
    )
    require(libs == {str(expected)}, f"unverified libraries {libs}")
    save(args.dest / "loaded.json", list(libs))
    save(args.dest / "device.json", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--capture", type=Path)
    p.add_argument("--native", type=Path)
    p.add_argument("--model", default="/data/models/Qwen4-35B-A3B")
    p.add_argument("--cases", nargs="+", default=["0-00", "1-15", "3-07", "3-14"])
    args = p.parse_args()
    args.dest.mkdir()
    with torch.inference_mode():
        if args.capture:
            on_device(args)
        else:
            collect(args)
