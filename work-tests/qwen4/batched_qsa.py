"""Compare Qwen4 per-request and batched sparse TYD gathers and attention."""

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from vllm_cl.qwen4.sparse_replay import (
    cache_layout,
    packed_batch_ids,
    page_offsets,
    replay_gqa,
)


def benchmark(fn):
    for _ in range(3):
        fn()
    torch.dlc.synchronize()
    times = []
    for _ in range(5):
        begin = time.perf_counter()
        for _ in range(12):
            fn()
        torch.dlc.synchronize()
        times.append((time.perf_counter() - begin) * 1e6 / 12)
    return round(statistics.median(times), 2)


def run(root):
    torch.manual_seed(4096)
    torch.dlc.set_device(0)
    device = "dlc:0"
    result = []
    for batch in (2, 3, 4):
        blocks = batch * 16 + 1
        cache = torch.randn(blocks, 2, 1, 256, 256, dtype=torch.bfloat16)
        cache[0].fill_(float("nan"))
        table = (1 + torch.randperm(blocks - 1, dtype=torch.int32)).view(batch, 16)
        ends = torch.tensor([4096, 2055, 17, 3000][:batch], dtype=torch.int32)
        kv = cache.to(device).transpose(0, 1)
        offsets = page_offsets(table, ends, blocks, *cache_layout(kv)).to(device)
        for width in (1, 2, 3, 4):
            q = torch.randn(batch * width, 4, 256, dtype=torch.bfloat16).to(device)
            sizes = (
                ends[:, None] - torch.arange(width - 1, -1, -1, dtype=torch.int32)
            ).reshape(-1, 1)
            bases = (
                torch.arange(batch, dtype=torch.int32).repeat_interleave(width)[:, None]
                * 4096
            )
            ids = torch.full((batch * width, 2051), -1, dtype=torch.int32)
            for i, size in enumerate(sizes.flatten().tolist()):
                count = min(size, 2048)
                ids[i, :count] = torch.randperm(size, dtype=torch.int32)[:count]
                ids[i, -1] = size - 1
            ids, bases, sizes = (x.to(device) for x in (ids, bases, sizes))

            def separate(
                q=q, width=width, kv=kv, offsets=offsets, ids=ids, batch=batch
            ):
                return torch.cat(
                    [
                        replay_gqa(
                            q[i * width : (i + 1) * width],
                            kv,
                            offsets[i],
                            ids[i * width : (i + 1) * width],
                        )
                        for i in range(batch)
                    ]
                )

            def batched(kv=kv, q=q, offsets=offsets, ids=ids, bases=bases, sizes=sizes):
                return replay_gqa(q, kv, offsets, packed_batch_ids(ids, bases, sizes))

            before = separate().cpu().float()
            actual = batched().cpu().float()
            assert torch.isfinite(before).all() and torch.isfinite(actual).all(), (
                batch,
                width,
            )
            rel = float((actual - before).norm() / before.norm())
            assert rel < 0.02, (batch, width, rel)
            base_us, new_us = benchmark(separate), benchmark(batched)
            # Poison only the first request's physical pages. A neighbour's
            # masked sentinel or negative index must not reach those pages.
            altered = cache.clone()
            altered[table[0].long()] = 20
            changed = batched(altered.to(device).transpose(0, 1)).cpu().float()
            assert torch.equal(changed[width:], actual[width:]) and not torch.equal(
                changed[:width], actual[:width]
            )
            row = {
                "batch": batch,
                "width": width,
                "relative": rel,
                "exact": torch.equal(before, actual),
                "isolated": True,
                "separate_us": base_us,
                "batched_us": new_us,
            }
            print(row, flush=True)
            result.append(row)
            (root / "batched.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
