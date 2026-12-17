"""Measure Qwen4 tile gathers and rebind sparse request pages under DLC graphs."""

import json
import sys
from pathlib import Path

import torch
from batched_qsa import benchmark
from vllm_cl.qwen4.sparse_replay import cache_layout, page_offsets, replay_gqa


def check(root, name, blocks, pitch, value, batch, width):
    device = "dlc:0"
    size = (blocks - 1) * pitch + value + 1
    # A large split cache exercises addresses near the end of the true pool.
    storage = torch.empty((size, 256, 256), dtype=torch.bfloat16, device=device)
    cache = storage.as_strided(
        (2, blocks, 1, 256, 256), (value * 65536, pitch * 65536, 65536, 256, 1)
    )
    table = (blocks - 1 - torch.randperm(16 * batch, dtype=torch.int32)).view(batch, 16)
    for i in table.flatten().tolist():
        for plane in (0, 1):
            cache[plane, i].copy_(torch.randn((1, 256, 256), dtype=torch.bfloat16))
    ends = torch.tensor([4096, 2055, 3072, 2052][:batch], dtype=torch.int32)
    q = torch.randn(batch * width, 4, 256, dtype=torch.bfloat16).to(device)
    ids = torch.full((batch * width, 2051), -1, dtype=torch.int32)
    for j in range(len(ids)):
        n = int(ends[j // width]) - width + j % width + 1
        ids[j, :2048] = (
            torch.randperm(n, dtype=torch.int32)[:2048] + (j // width) * 4096
        )
        ids[j, -1] = n - 1 + (j // width) * 4096
    ids = ids.to(device)

    def address(pages, tiles):
        return page_offsets(pages, ends, blocks, *cache_layout(cache), tiles=tiles).to(
            device
        )

    rows, tiles = address(table, False), address(table, True)

    def old():
        return replay_gqa(q, cache, rows, ids)

    def new():
        return replay_gqa(q, cache, tiles, ids)

    expected, actual = old().cpu(), new().cpu()
    assert torch.isfinite(actual).all() and torch.equal(expected, actual), (
        name,
        batch,
        width,
    )
    graph = torch.dlc.DLCGraph()
    with torch.dlc.graph(graph):
        out = new()
    ptr = out.data_ptr()
    for i in range(8):
        changed = table.roll(i + 1, 1)
        tiles.copy_(address(changed, True))
        rows.copy_(address(changed, False))
        graph.replay()
        result = out.cpu()
        assert (
            ptr == out.data_ptr()
            and torch.equal(result, old().cpu())
            and not torch.equal(result, expected)
        )
    record = {
        "name": name,
        "blocks": blocks,
        "batch": batch,
        "width": width,
        "old_us": benchmark(old),
        "tile_us": benchmark(new),
        "replay_us": benchmark(graph.replay),
        "rebindings": 8,
        "exact": True,
    }
    print(record, flush=True)
    with (root / "tile.jsonl").open("a") as dest:
        print(json.dumps(record), file=dest)


if __name__ == "__main__":
    torch.manual_seed(20261217)
    torch.dlc.set_device(0)
    for n, bs, gap, v in [
        ("interleaved", 65, 2, 1),
        ("pitched", 65, 4, 1),
        ("split", 65, 1, 65),
        ("large-split", 6822, 1, 6822),
    ]:
        for b, w in ((1, 1), (1, 4), (4, 1), (4, 4)):
            check(Path(sys.argv[1]), n, bs, gap, v, b, w)
