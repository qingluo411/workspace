"""Runtime tests for the two additional precision-mode expert operations."""

import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F


def decode(p):
    bits = p.contiguous().view(torch.bfloat16)
    assert not bits[:, 1::2].count_nonzero()
    return bits[:, ::2]


def oracle(x, w1, w2, ids, p):
    values = x.new_zeros(len(x), 8, 2048, dtype=torch.float32)
    expected = torch.zeros_like(x)
    for expert in ids.unique(sorted=True).tolist():
        t, j = torch.where(ids == expert)
        g, u = F.linear(x[t], w1[expert]).chunk(2, -1)
        y = F.linear((F.silu(g) * u).float(), w2[expert].float())
        values[t, j] = y
        expected.index_add_(0, t, y.bfloat16() * p[t, j, None])
    return values, expected


def gather(y, ids, off):
    assert torch.equal(
        off.flatten().sort().values, torch.arange(len(y), dtype=off.dtype)
    )
    order = ids.argsort(1).argsort(1)
    return y[off.T.long().gather(1, order)]


def finish(y, ids, p, off):
    v = gather(y, ids, off)
    weighted = v.bfloat16() * p.unsqueeze(2)
    result = torch.zeros_like(weighted[:, 0])
    for j in ids.argsort(1).T:
        result += weighted[torch.arange(len(y) // 8), j]
    return result


def relative(a, b):
    return float((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-9))


@torch.inference_mode()
def main(args):
    root = args.root.resolve()
    assert (os.getenv("DLC_SYN_USE_SIM") == "1") == args.sim
    torch.set_num_threads(4)
    torch.manual_seed(1051)
    torch.ops.load_library(str(root / "binding/qwen4_experts.so"))
    torch.dlc.set_device(0)
    ops = torch.ops.qwen4_experts
    w1 = (torch.randn(256, 256, 2048) * 0.017).bfloat16()
    w2 = (torch.randn(256, 2048, 128) * 0.03).bfloat16()
    a, b = w1.to("dlc"), w2.to("dlc")
    log = []
    for n in (
        [1, 3]
        if args.sim
        else [
            1,
            2,
            3,
            4,
            8,
            17,
            31,
            65,
            127,
            128,
            129,
            193,
            255,
            256,
            257,
            384,
            448,
            509,
            511,
            512,
        ]
    ):
        x = torch.randn(n, 2048).bfloat16()
        s = (torch.randn(n, 256) / 2).bfloat16()
        # Heavy traffic at the shard and batch boundaries, exact boundary ties.
        s[::3, :] = 0
        s[::3, [5, 12, 37, 59, 72, 85, 111, 128, 129, 254, 255]] = 3
        if n > 1:
            s[1] = 0
        if n >= 256:
            s[2::3] = s[2]
        print("checking", n, flush=True)
        ids_hf = s.float().softmax(-1).topk(8,dim=-1).indices
        want_masked = torch.full_like(s,-1e4).scatter(1,ids_hf,s.gather(1,ids_hf))
        actual_masked = ops.ties(s.to("dlc")).cpu()
        assert torch.equal(actual_masked,want_masked), (n, (actual_masked!=want_masked).sum())
        parts, probs, ids, offsets = ops.parts(x.to("dlc"), a, b, s.to("dlc"))
        y, raw, selected, off = [u.cpu() for u in (parts, probs, ids, offsets)]
        p = decode(raw)
        expected_ids = s.float().argsort(dim=1, descending=True, stable=True)[:, :8]
        assert torch.equal(selected, expected_ids), (n, selected[:3], expected_ids[:3])
        want = s.gather(1, selected).float().softmax(1)
        assert (want - p.float()).abs().max() < 0.0021
        local, ref = oracle(x, w1, w2, selected, p)
        actual = gather(y, selected, off)
        assert y.isfinite().all() and relative(local, actual) < 0.004, (
            n,
            relative(local, actual),
        )
        combined = ops.finish(parts, probs, ids, offsets).cpu()
        ref_device = finish(y, selected, p, off)
        assert torch.equal(combined, ref_device), (
            n,
            (combined != ref_device).sum(),
            relative(ref_device, combined),
        )
        assert relative(ref, combined) < 0.006
        report = {
            "n": n,
            "partial": relative(local, actual),
            "all": relative(ref, combined),
            "weights": int((want.bfloat16() != p).sum()),
            "wrong_final": int((combined != ref_device).sum()),
        }
        print(report, flush=True)
        log.append(report)
    try:
        ops.finish(parts, probs, ids, offsets[:7])
    except RuntimeError as ex:
        assert "bad expert metadata" in str(ex)
    else:
        raise AssertionError("partial metadata accepted")
    libs = {
        line.split()[-1]
        for line in Path("/proc/self/maps").read_text().splitlines()
        if "libcustom_dlc_perf_lib.so" in line
    }
    assert libs == {str(root / "build/dlc_src/libcustom_dlc_perf_lib.so")}
    args.output.write_text(
        json.dumps(
            {
                "device": "sim" if args.sim else "tyd",
                "checks": log,
                "mapped": list(libs),
            },
            indent=2,
        )
    )
    print("PASS", len(log), "expert shapes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sim", action="store_true")
    main(p.parse_args())
