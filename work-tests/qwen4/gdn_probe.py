"""Compare identical mixed decode/prefill GDN inputs with isolated device calls."""

import json
import sys
from pathlib import Path

import torch


def rel(a, b):
    x, y = a.cpu().float(), b.cpu().float()
    return round(float((x - y).norm() / y.norm().clamp_min(1e-8)), 7)


def tensor(xs):
    return torch.tensor(xs, dtype=torch.int32, device="cpu").to("dlc")


def rand(*sizes):
    return torch.randn(*sizes, device="cpu", dtype=torch.bfloat16).to("dlc")


@torch.inference_mode()
def run(root):
    torch.manual_seed(123)
    torch.dlc.set_device(0)
    dim = 2048
    results = []
    for n in (1, 2, 3, 4):
        for chunk in (32, 512 - n):
            pages = [5, 2, 6, 1, 4][: n + 1]
            x = rand(n + chunk, dim)
            w = rand(dim, 4)
            original = rand(9, 3, dim)
            bounds = list(range(n + 1)) + [n + chunk]

            def conv(x, ids, loc, state, w=w):
                return torch._causal_conv1d(
                    x.T,
                    w,
                    None,
                    state.transpose(1, 2),
                    tensor(loc),
                    tensor(ids),
                    tensor([1] * len(ids)).bool(),
                    None,
                    None,
                    None,
                    None,
                    0,
                    False,
                    True,
                ).T

            full = original.clone()
            isolated = original.clone()
            ref = torch.cat(
                [
                    conv(x[a:b].clone(), [p], [0, b - a], isolated)
                    for p, a, b in zip(pages, bounds, bounds[1:])
                ]
            )
            got = conv(x, pages, bounds, full)
            row = {
                "n": n,
                "chunk": chunk,
                "conv": [rel(got[t], ref[t]) for t in range(n + 1)],
                "state": [rel(full[p], isolated[p]) for p in pages],
            }
            results.append(row)
            print(row, flush=True)
        q, k, v = [rand(1, n, h, 128) for h in (4, 4, 8)]
        a, b = rand(n, 8), rand(n, 8)
        A = rand(8).float()
        dt = rand(8)
        original = rand(9, 8, 128, 128)
        full = original.clone()
        isolated = original.clone()

        def update(
            begin, end, state, width=0, pages=pages, q=q, k=k, v=v, a=a, b=b, A=A, dt=dt
        ):
            ns = end - begin
            idx = (
                tensor(pages[begin:end])
                if width <= 0
                else tensor([[p] * width for p in pages[begin:end]])
            )
            if width < 0:
                raw = tensor(pages[begin:end])[:, None]
                idx = (
                    raw
                    if width == -1
                    else raw.clone()
                    if width == -2
                    else raw.new_empty((ns, 1)).copy_(raw)
                )
            return torch.fused_sigmoid_gating_delta_rule_update(
                q[:, begin:end].clone(),
                k[:, begin:end].clone(),
                v[:, begin:end].clone(),
                a[begin:end].clone(),
                b[begin:end].clone(),
                A,
                dt,
                state,
                None,
                20.0,
                True,
                tensor(list(range(ns + 1))),
                idx,
                tensor([1] * ns),
                True,
            )[0]

        ref = torch.cat([update(i, i + 1, isolated) for i in range(n)], 1)
        for width in (0, -1, -2, -3, 1, 2, 4):
            full = original.clone()
            got = update(0, n, full, width)
            row = {
                "n": n,
                "width": width,
                "recurrent": [rel(got[:, i], ref[:, i]) for i in range(n)],
                "state": [rel(full[p], isolated[p]) for p in pages[:n]],
                "entire_pool": rel(full, isolated),
            }
            print(row, flush=True)
            if width != 0:
                assert row["entire_pool"] == 0 and max(row["recurrent"]) == 0
            results.append(row)
    (root / "probe.json").write_text(json.dumps(results))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
