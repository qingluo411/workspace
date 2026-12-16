"""Verify the independent K/V encoding and sparse weighted sum on a free TYD."""

import time

import torch
from compare import metrics
from vllm_cl.qwen4.sparse import packed_gqa, paged_gqa, select


def run():
    torch.manual_seed(52719)
    dev = "dlc:0"
    bf = torch.bfloat16
    torch.dlc.set_device(0)
    bad_cache = torch.full((3, 2, 1, 256, 256), float("nan"), dtype=bf)
    bad_cache[2, :, 0, 7].fill_(2)
    pages = torch.tensor([0, 2, 99, -1], dtype=torch.int32, device=dev)
    ids = torch.tensor(
        [[0, 263, -1, 512, 768, 9999], [-1, -1, 0, 512, 768, 9999]],
        dtype=torch.int32,
        device=dev,
    )
    q = torch.ones(2, 4, 256, dtype=bf, device=dev)
    result = packed_gqa(q, bad_cache.to(dev).transpose(0, 1), pages, ids, 1024).cpu()
    assert result[0].eq(2).all() and result[1].eq(0).all(), result
    print("invalid page and empty row passed", flush=True)
    for heads in (4, 2):
        for length, n in [(2052, 1), (2055, 4), (4096, 16), (8192, 128), (32768, 16)]:
            blocks = (length + 255) // 256
            pages = (1 + torch.randperm(blocks, dtype=torch.int)).to(dev)
            cache = torch.randn(blocks + 1, 2, 1, 256, 256, dtype=bf)
            cache[0].fill_(float("nan"))
            cache = cache.to(dev).transpose(0, 1)
            query = torch.randn(n, heads, 256, dtype=bf).to(dev)
            keys = torch.randn(length // 4, 128, dtype=bf).to(dev)
            iq = torch.randn(n, 4, 128, dtype=bf).to(dev)
            ids = select(iq, keys, length)
            torch.dlc.synchronize()
            t = time.monotonic()
            got = packed_gqa(query, cache, pages, ids, length).cpu()
            t2 = time.monotonic()
            ref = paged_gqa(query, cache, pages, ids).cpu()
            t3 = time.monotonic()
            m = metrics(got, ref)
            print(
                "packed",
                heads,
                length,
                n,
                m,
                round(t2 - t, 5),
                round(t3 - t2, 5),
                flush=True,
            )
            assert m[0] > 0.999 and m[1] < 0.02


if __name__ == "__main__":
    run()
