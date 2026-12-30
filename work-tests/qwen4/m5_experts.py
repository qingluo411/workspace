"""Measure MoE on real hidden states with identical expert IDs and gate weights.

The device replays four local partitions independently, with no collective.
CPU analyses expose the rounding points and add four partials in a fixed order.
There is no model hook or live selection replacement in this experiment.
"""

import argparse
from pathlib import Path

import torch
from m5_paths import decode_weights, low, read
from m5_report import load_json, require, save
from safetensors import safe_open
from torch.nn import functional as F


def weights(model, layer):
    base = f"model.language_model.layers.{layer}.mlp.experts."
    table = load_json(model / "model.safetensors.index.json")["weight_map"]

    def get(k):
        with safe_open(model / table[base + k], framework="pt", device="cpu") as f:
            return f.get_tensor(base + k)

    w1, w2 = get("gate_up_proj"), get("down_proj")
    require(
        w1.shape == (256, 1024, 2048) and w2.shape == (256, 2048, 512), "MoE checkpoint"
    )
    return w1, w2


def truth(x, w1, w2, ids, p):
    """Full-width BF16 expert sum in ascending expert ID order."""
    out = torch.zeros_like(x)
    by_slot = x.new_zeros(len(x), 8, x.size(-1))
    for e in ids.unique(sorted=True).tolist():
        j, t = torch.where(ids.T == e)
        gate, up = F.linear(x[t], w1[e]).chunk(2, -1)
        raw = F.linear(F.silu(gate) * up, w2[e])
        by_slot[t, j] = raw
        out.index_add_(0, t, raw * p[t, j, None])
    return out, by_slot


def aggregate(values, ids, weights):
    order = ids.argsort(dim=1)
    t = torch.arange(len(ids))[:, None]
    weighted = (values * weights[:, :, None])[t, order]
    result = weighted[:, 0]
    for j in range(1, 8):
        result = result + weighted[:, j]
    return result


def stats(a, b):
    require(
        a.shape == b.shape and a.isfinite().all() and b.isfinite().all(),
        "invalid result",
    )
    a, b = a.float(), b.float()
    d = (a - b).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-8)
    return {
        "median": float(d.median()),
        "max": float(d.max()),
        "p99": float(d.quantile(0.99)),
        "rows": d.numel(),
        "changed": int((a != b).sum()),
        "per_row": d.tolist(),
    }


def select_rows(root, layer):
    # Include all 103 misses and one matched control for every case that has
    # a miss, including correct rows with small and large margins.
    table = load_json(root / "report0/positions.json")
    labels = []
    x = []
    z = []
    for name in sorted({v["case"] for v in table.values() if not v["hit"]}):
        records = [(k, v) for k, v in table.items() if v["case"] == name]
        bad = [k for k, v in records if not v["hit"]]
        good = sorted([(v["margin"], k) for k, v in records if v["hit"]])
        picked = bad + list(dict.fromkeys([good[0][1], good[-1][1]]))
        tr = read(root.parent / "runs" / "M5d-trace-03" / f"{name}.rank0.pt")
        index = [table[k]["step"] for k in picked]
        x.append(tr[f"{layer:02}-mlp_in"][index].clone())
        z.append(tr[f"{layer:02}-router"][-32:][index].clone())
        labels.extend(picked)
    return labels, torch.cat(x), torch.cat(z)


def local_replay(x, ids, p, w1, w2):
    out = {
        k: torch.zeros_like(x, dtype=torch.float32) for k in ("fused", "linear", "silu")
    }
    slots = x.new_zeros(len(x), 8, x.size(-1), dtype=torch.float32)
    for e in ids.unique(sorted=True).tolist():
        j, t = torch.where(ids.T == e)
        a, b = F.linear(x[t].float(), w1[e].float()).chunk(2, -1)
        g, u = a.bfloat16(), b.bfloat16()
        after = {
            "fused": (F.silu(a) * b).bfloat16(),
            "linear": (F.silu(g.float()) * u.float()).bfloat16(),
            "silu": F.silu(g) * u,
        }
        for key, h in after.items():
            y = F.linear(h.float(), w2[e].float())
            out[key].index_add_(0, t, y * p[t, j, None].float())
            if key == "silu":
                slots[t, j] = y
    return {k: v.bfloat16() for k, v in out.items()}, slots


def run_device(args, x, z, w1, w2):
    mapping = torch.arange(256, dtype=torch.int32, device="cpu").to("dlc")
    xx, zz = x.to("dlc"), z.to("dlc")
    fields = (
        xx,
        w1.to("dlc"),
        w2.to("dlc"),
        zz,
        8,
        256,
        mapping,
        True,
        False,
        1,
        1,
        "softmax",
        1.0,
        None,
        False,
    )
    result, actual, raw = torch.ops.qwen4_diagnostic.traced(*fields)
    output = result.cpu()
    require(
        torch.equal(torch.dlc_vllm_fused_moe(*fields).cpu(), output), "mirror mismatch"
    )
    ids = actual.cpu().long()
    require(torch.equal(ids, low(z.float())), "unstable tie or ordering")
    p = decode_weights(raw.cpu()).bfloat16()
    require(
        torch.equal(p, z.float().gather(1, ids).softmax(-1).bfloat16())
        or (p.float() - z.float().gather(1, ids).softmax(-1)).abs().max() < 0.0021,
        "invalid softmax",
    )
    return output, ids, p


@torch.inference_mode()
def main(args):
    args.out.mkdir()
    torch.dlc.set_device(0)
    torch.ops.load_library(str(args.root.parent / "diagnostics/qwen4_diagnostic.so"))
    for i in args.layers:
        names, x, z = select_rows(args.root, i)
        w1, w2 = weights(args.model, i)
        chunks = w1.chunk(2, 1)
        traces = {}
        actual = []
        control = []
        part = []
        for r in range(4):
            a = torch.cat([v.chunk(4, 1)[r] for v in chunks], 1).contiguous()
            b = w2.chunk(4, 2)[r].contiguous()
            out, idx, prob = run_device(args, x, z, a, b)
            if r == 0:
                ids, p = idx, prob
                full, raw = truth(x, w1, w2, ids, p)
                require(
                    torch.equal(full, aggregate(raw, ids, p)), "HF accumulator ordering"
                )
            require(torch.equal(ids, idx) and torch.equal(p, prob), "rank mismatch")
            rec, slots = local_replay(x, ids, p, a, b)
            control.append(rec)
            actual.append(out)
            part.append(slots)
            for key, t in rec.items():
                traces[f"r{r}_{key}"] = stats(t, out)
        reference = aggregate(sum(part).bfloat16(), ids, p)
        traces["tp_fp32_before_weighting"] = stats(full, reference)
        traces["tp_fp32_down"] = stats(
            raw.flatten(0, 1), sum(part).bfloat16().flatten(0, 1)
        )
        traces["device_bf16_ordered"] = stats(full, sum(actual))
        traces["device_float_ordered"] = stats(
            full, sum(y.float() for y in actual).bfloat16()
        )
        for k in control[0]:
            traces["cpu_tp_" + k] = stats(full, sum(y[k] for y in control))
        save(args.out / f"{i:02}.json", {"names": names, "traces": traces})
        print(
            i,
            len(x),
            {
                k: round(v["median"], 7)
                for k, v in traces.items()
                if not k.startswith(("r1", "r2", "r3"))
            },
            flush=True,
        )
        del w1, w2, chunks
    paths = {
        s.split()[-1]
        for s in Path("/proc/self/maps").read_text().splitlines()
        if "libcustom_dlc_perf_lib.so" in s
    }
    require(paths == {str(args.library.resolve())}, "unexpected mapped kernel")
    save(args.out / "loaded.json", list(paths))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("library", type=Path)
    a.add_argument(
        "--layers", type=int, nargs="+", default=[0, 1, 2, 3, 7, 9, 19, 23, 31, 39]
    )
    a.add_argument("--model", type=Path, default=Path("/data/models/Qwen4-35B-A3B"))
    main(a.parse_args())
