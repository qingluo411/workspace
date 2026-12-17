"""Check the four independent HC norm groups and synchronized TYD latency."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch


def norm(x, w):
    z = x.float().reshape(-1, 4, 2048)
    return (
        (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).reshape(-1, 8192)
        * (1 + w.float())
    ).bfloat16()


def bench(f, reps):
    for _ in range(4):
        f()
    torch.dlc.synchronize()
    results = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(reps):
            f()
        torch.dlc.synchronize()
        results.append(1e6 * (time.perf_counter() - start) / reps)
    return round(statistics.median(results), 2)


def run(root, sim, mix=False, inject=False):
    torch.ops.load_library(str(root / "binding/qwen4_hc.so"))
    torch.dlc.set_device(0)
    torch.manual_seed(4242)
    rows = []
    for n in [1, 3] if sim else [1, 2, 3, 4, 8, 12, 16, 31, 32, 33, 64, 256, 512, 1024]:
        x = torch.randn(n, 8192).bfloat16()
        x[:, 1024:2048] = 0
        x[:, 2048:4096] *= 0.01
        x[:, 4096:6144] *= 40
        w = torch.randn(8192).bfloat16() * 0.05
        w[6144:] = -1
        expected = norm(x, w)
        xd, wd = x.to("dlc"), w.to("dlc")

        def fused(xd=xd, wd=wd):
            return torch.ops.qwen4_hc.norm(xd, wd, 1e-6)

        result = fused().cpu()
        diff = (expected.float() - result.float()).abs()
        entry = {
            "n": n,
            "max": float(diff.max()),
            "mean": float(diff.mean()),
            "changed": int(torch.count_nonzero(diff)),
        }
        print(entry, flush=True)
        assert torch.isfinite(result).all() and not result[:, 6144:].any()
        torch.testing.assert_close(result, expected, rtol=0.009, atol=0.0001)
        if not sim:
            reps = 100 if n < 64 else 20
            entry["fusion_us"] = bench(fused, reps)
            entry["split_us"] = bench(lambda xd=xd, wd=wd: norm(xd, wd), reps)
            assert torch.equal(fused().cpu(), result)
            print("timing", entry, flush=True)
        if mix:
            logits = torch.randn_like(x) * 3
            logits[:, :32] = 80
            logits[:, 2048:2080] = -80
            gd = logits.to("dlc")

            def combine(xd=xd, gd=gd):
                return torch.ops.qwen4_hc.mix(xd, gd)

            y = combine().cpu()
            want = (x * logits.sigmoid()).view(n, 4, 2048).mean(1)
            error = (y.float() - want.float()).norm() / want.float().norm()
            entry["mix_relative"] = float(error)
            print("mix", n, float(error), float((y - want).abs().max()), flush=True)
            assert y.shape == (n, 2048) and y.isfinite().all() and error < 0.005
            if not sim:

                def split(xd=xd, gd=gd, n=n):
                    return (xd * gd.sigmoid()).view(n, 4, 2048).mean(1)

                entry["mix_us"] = bench(combine, reps)
                entry["mix_split_us"] = bench(split, reps)
                entry["mix_device_relative"] = float(
                    (y.float() - split().cpu().float()).norm() / want.float().norm()
                )
                assert entry["mix_device_relative"] < 0.005 and torch.equal(
                    combine().cpu(), y
                )
                print("mix timing", entry, flush=True)
        if inject:
            block = torch.randn(n, 2048).bfloat16()
            gate = torch.randn(n, 4).bfloat16() * 4
            gate[0] = torch.tensor([-80.0, -2.0, 2.0, 80.0], dtype=torch.bfloat16)
            bd, gd = block.to("dlc"), gate.to("dlc")

            def injection(xd=xd, bd=bd, gd=gd):
                return torch.ops.qwen4_hc.inject(xd, bd, gd)

            def original(xd=xd, bd=bd, gd=gd, n=n):
                weights = 2.0 * torch.sigmoid(gd / 4.0)
                return (
                    xd.view(n, 4, 2048) + bd[:, None, :] * weights[:, :, None]
                ).flatten(1)

            expected = original(x, block, gate)
            y = injection().cpu()
            assert y.shape == expected.shape and y.isfinite().all()
            ratio = float(
                (y.float() - expected.float()).norm() / expected.float().norm()
            )
            entry["inject_relative"] = ratio
            print("inject", n, ratio, float((y - expected).abs().max()), flush=True)
            assert ratio < 0.002
            torch.testing.assert_close(y, expected, rtol=0.01, atol=0.04)
            if not sim:
                entry["inject_us"] = bench(injection, reps)
                entry["inject_split_us"] = bench(original, reps)
                entry["inject_device_relative"] = float(
                    (y.float() - original().cpu().float()).norm()
                    / expected.float().norm()
                )
                assert entry["inject_device_relative"] < 0.002 and torch.equal(
                    injection().cpu(), y
                )
                print("inject timing", entry, flush=True)
        rows.append(entry)
    (root / ("sim-hc.json" if sim else "device-hc.json")).write_text(
        json.dumps(rows, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--sim", action="store_true")
    p.add_argument("--mix", action="store_true")
    p.add_argument("--inject", action="store_true")
    a = p.parse_args()
    run(a.root.resolve(), a.sim, a.mix, a.inject)
