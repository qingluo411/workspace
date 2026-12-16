"""Independent CPU recurrence and packing/segmentation tests for the TYD kernel."""

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import torch


def reference(q, k, v, g, beta, state, cu, scale, normalize):
    q, k, v = [x.float() for x in (q, k, v)]
    if normalize:
        q, k = [x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (q, k)]
    q = q.repeat_interleave(2, 1) * scale
    k = k.repeat_interleave(2, 1)
    state = state.clone()
    output = torch.empty_like(v)
    for request, (start, end) in enumerate(itertools.pairwise(cu)):
        s = state[request]
        for i in range(int(start), int(end)):
            s.mul_(g[i].exp()[:, None, None])
            residual = (v[i] - torch.einsum("hi,hij->hj", k[i], s)) * beta[i, :, None]
            s.add_(torch.einsum("hi,hj->hij", k[i], residual))
            output[i] = torch.einsum("hi,hij->hj", q[i], s)
    return output, state


def metrics(x, y):
    x = x.float()
    y = y.float()
    error = (x - y).abs().flatten()
    return {
        "max": float(error.max()),
        "p99": float(error.quantile(0.99)),
        "relative": float(error.norm() / y.norm().clamp_min(1e-8)),
        "cosine": float(
            torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0)
        ),
    }


@torch.inference_mode()
def run(root, sim):
    torch.manual_seed(54321)
    torch.set_num_threads(2)
    assert (os.environ["DLC_SYN_USE_SIM"] == "1") == sim
    torch.ops.load_library(str(root / "binding/qwen4_gdn.so"))
    f = torch.ops.qwen4_tyd.gdn128
    torch.dlc.set_device(0)
    shapes = [(2, [1], True), (4, [1, 0, 2], False), (4, [1, 2, 1, 3], True)]
    if not sim:
        shapes += [
            (heads, widths, norm)
            for heads in [2, 4]
            for widths in [[1, 1, 1, 1], [7, 11], [1, 20, 3, 5], [255, 1, 256], [1024]]
            for norm in [True, False]
        ]
    for heads, lengths, norm in shapes:
        hv = 2 * heads
        t = sum(lengths)
        q, k = (torch.randn(t, heads, 128) for _ in range(2))
        if not norm:
            q, k = [torch.nn.functional.normalize(x, dim=-1) for x in (q, k)]
        q, k, v = [x.bfloat16() for x in (q, k, torch.randn(t, hv, 128))]
        g = -torch.rand(t, hv) * 0.12
        beta = torch.rand(t, hv)
        initial = torch.randn(len(lengths), hv, 128, 128) * 0.12
        cu = torch.tensor([0, *lengths]).cumsum(0, dtype=torch.int32)
        x = [q, k, v, g, beta, initial, cu]
        ref = reference(*x, 128**-0.5, norm)
        fields = [z.to("dlc") for z in x]
        torch.dlc.synchronize()
        start = time.monotonic()
        output, final = f(*fields, 128**-0.5, norm)
        torch.dlc.synchronize()
        elapsed = time.monotonic() - start
        actual = output.cpu(), final.cpu()
        assert torch.equal(fields[-2].cpu(), initial)
        assert all(
            a.shape == b.shape and a.isfinite().all() for a, b in zip(actual, ref)
        )
        result = {
            "heads": heads,
            "lengths": lengths,
            "normalize": norm,
            "output": metrics(actual[0], ref[0]),
            "state": metrics(actual[1], ref[1]),
            "ms": elapsed * 1000,
        }
        print(json.dumps(result), flush=True)
        assert (
            result["output"]["relative"] < 0.006
            and result["state"]["relative"] < 0.0002
        ), result
        for i, l in enumerate(lengths):
            if not l:
                assert torch.equal(actual[1][i], initial[i])
        if not sim and len(lengths) == 1 and t >= 4:
            split = t // 2 - 1
            state = fields[-2]
            chunks = []
            for a, b in [(0, split), (split, t)]:
                part = [z[a:b].clone().to("dlc") for z in x[:5]]
                bounds = torch.tensor([0, b - a], dtype=torch.int32).to("dlc")
                y, state = f(*part, state, bounds, 128**-0.5, norm)
                chunks.append(y.cpu())
            assert torch.equal(actual[1], state.cpu()) and torch.equal(
                actual[0], torch.cat(chunks)
            )
    expected = str((root / "build/dlc_src/libcustom_dlc_perf_lib.so").resolve())
    assert expected in Path("/proc/self/maps").read_text(), expected
    print("PASS", len(shapes), expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--sim", action="store_true")
    a = p.parse_args()
    run(a.root.resolve(), a.sim)
