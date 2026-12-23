"""Check real four-rank Qwen4 BF16 expert placement and final reduction.

Run from the selected team build with DLC_VISIBLE_DEVICES=0,1,2,3 and the
matching PyTorch and kernel library. Use a new result directory. Each expert
writes only its own output channel, so misplaced expert IDs are observable
before and after the collective, including when an entire rank is idle.
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.multiprocessing as mp


def inputs(n):
    x = torch.zeros((n, 2048), dtype=torch.bfloat16)
    x[:, :2] = 1
    logits = torch.full((n, 256), -32.0, dtype=torch.bfloat16)
    patterns = [
        [0, 1, 2, 3, 4, 5, 6, 63],
        [63, 64, 127, 128, 191, 192, 255, 0],
        [255, 254, 253, 252, 251, 250, 249, 192],
        [64, 65, 66, 67, 128, 129, 130, 131],
    ]
    for i in range(n):
        logits[i, patterns[i % 4]] = torch.arange(8, 0, -1, dtype=x.dtype) / 4
    return x, logits


def reference(x, logits):
    values, ids = logits.float().topk(8, dim=-1)
    activation = torch.nn.functional.silu(x[:, :1].float()) * x[:, 1:2].float()
    return torch.zeros_like(x, dtype=torch.float32).scatter_(
        1, ids, values.softmax(-1) * activation
    )


@torch.inference_mode()
def check_rank(rank, folder):
    torch.set_num_threads(2)
    torch.dlc.set_device(rank)
    dev = torch.device("dlc", rank)
    lo, hi = 64 * rank, 64 * (rank + 1)
    mapped = torch.full((256,), -1, dtype=torch.int32)
    mapped[lo:hi] = torch.arange(64, dtype=torch.int32)
    mapping = mapped.to(dev)
    gate_up = torch.zeros((64, 1024, 2048), dtype=torch.bfloat16)
    gate_up[:, 0, 0] = gate_up[:, 512, 1] = 1
    down = torch.zeros((64, 2048, 512), dtype=torch.bfloat16)
    down[torch.arange(64), torch.arange(lo, hi), 0] = 1
    w13, w2 = gate_up.to(dev), down.to(dev)
    results = []
    for n in (1, 4, 12, 16, 128, 512):
        x, logits = inputs(n)
        expected = reference(x, logits)
        local = torch.zeros_like(expected)
        local[:, lo:hi] = expected[:, lo:hi]
        y = torch.dlc_vllm_fused_moe(
            x.to(dev),
            w13,
            w2,
            logits.to(dev),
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
        observed = y.cpu().float()
        torch.dlc_allreduce_sum_simple_(y, rank=rank, all_ranks=[0, 1, 2, 3])
        reduced = y.cpu().float()
        for tag, got, want in [
            ("partial", observed, local),
            ("sum", reduced, expected),
        ]:
            active = want != 0
            result = {
                "rank": rank,
                "rows": n,
                "output": tag,
                "active": int(active.sum()),
                "misplaced": int(((got != 0) != active).sum()),
                "max_abs": float((got - want).abs().max()),
                "finite": bool(torch.isfinite(got).all()),
            }
            results.append(result)
            print(json.dumps(result), flush=True)
    (folder / f"rank-{rank}.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    devices = os.environ.get("DLC_VISIBLE_DEVICES", "").split(",")
    if (
        len(set(devices)) != 4
        or len(devices) != 4
        or not all(x.isdigit() for x in devices)
    ):
        parser.error("select four distinct idle cards")
    args.output.mkdir(parents=True, exist_ok=False)
    mp.spawn(check_rank, args=(args.output,), nprocs=4, join=True)
    rows = [
        row
        for rank in range(4)
        for row in json.loads((args.output / f"rank-{rank}.json").read_text())
    ]
    # One nonzero BF16 product per output. Check exact support independently
    # from the rounding allowance for the silu, softmax and final cast.
    failed = [
        r for r in rows if not r["finite"] or r["misplaced"] or r["max_abs"] > 0.002
    ]
    result = {
        "cards": devices,
        "checks": len(rows),
        "failed": failed,
        "max_abs": max(r["max_abs"] for r in rows),
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    if failed or len(rows) != 48:
        raise RuntimeError("EP4 mapping or collective mismatch, see summary.json")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
