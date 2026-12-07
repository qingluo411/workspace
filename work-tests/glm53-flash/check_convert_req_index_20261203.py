"""Bit-exact check of convert_req_index_to_global_index (kernel #8693 fast path).

Compares torch.convert_req_index_to_global_index against the CPU reference over
decode/prefill shapes, focusing on max_num_blocks_per_req <= 128 (the new
single-permute row-gather path) and the 128/129 boundary.
"""
import argparse

import torch
import torch.dlc  # noqa: F401


def cpu_ref(req_id, block_table, token_indices, block_size):
    num_topk = token_indices.shape[1]
    max_blocks = block_table.shape[1]
    out = torch.full_like(token_indices, -1)
    valid = token_indices >= 0
    block_id = token_indices // block_size
    inblock = token_indices % block_size
    valid_block = (block_id < max_blocks) & valid
    block_id_c = block_id.clamp(0, max_blocks - 1)
    req_exp = req_id.unsqueeze(1).expand(-1, num_topk)
    base = block_table[req_exp.long(), block_id_c.long()]
    out = torch.where(valid_block, base * block_size + inblock, torch.full_like(out, -1))
    return out


def run(num_tokens, num_reqs, max_blocks, topk, block_size, mode, seed=7):
    g = torch.Generator().manual_seed(seed)
    req_id = torch.randint(0, num_reqs, (num_tokens,), dtype=torch.int32, generator=g)
    block_table = torch.randint(0, 1024, (num_reqs, max_blocks), dtype=torch.int32, generator=g)
    if mode == "dense":
        token_indices = torch.randint(0, max_blocks * block_size,
                                      (num_tokens, topk), dtype=torch.int32, generator=g)
    elif mode == "sparse_invalid":
        token_indices = torch.randint(0, max_blocks * block_size,
                                      (num_tokens, topk), dtype=torch.int32, generator=g)
        token_indices[:, ::3] = -1
        token_indices[:, : min(256, topk)] = -1
    elif mode == "boundaries":
        b = torch.arange(topk, dtype=torch.int32) % (max_blocks * block_size)
        token_indices = b.repeat(num_tokens, 1).contiguous()
        token_indices[:, topk // 2:] -= 1  # -1 and block-boundary values
    elif mode == "out_of_range":
        token_indices = torch.randint(0, max_blocks * block_size + block_size * 4,
                                      (num_tokens, topk), dtype=torch.int32, generator=g)
    else:
        raise ValueError(mode)

    ref = cpu_ref(req_id, block_table, token_indices, block_size)
    got = torch.convert_req_index_to_global_index(
        req_id.to("dlc"), block_table.to("dlc"), token_indices.to("dlc"), block_size).cpu()
    bad = (got != ref)
    n_bad = int(bad.sum())
    print(f"tok={num_tokens:4d} req={num_reqs:3d} blocks={max_blocks:4d} topk={topk:4d} "
          f"bs={block_size} mode={mode:14s} -> {'PASS' if n_bad == 0 else f'FAIL {n_bad}'}",
          flush=True)
    if n_bad:
        idx = bad.nonzero()[:5]
        for t, k in idx.tolist():
            r = int(req_id[t])
            print(f"   tok{t} k{k} idx={int(token_indices[t, k])} req={r} "
                  f"ref={int(ref[t, k])} got={int(got[t, k])}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    shapes = [
        # real decode shape: 32 tokens, 8 reqs, exactly 128 blocks -> fast path
        (32, 8, 128, 2176, 256),
        (32, 8, 128, 2048, 256),
        (32, 8, 96, 2048, 256),
        (32, 8, 127, 1001, 256),
        (64, 16, 128, 2176, 256),
        (16, 4, 128, 2048, 256),
        (8, 8, 128, 256, 256),
        (1, 1, 128, 2176, 256),
        (2, 2, 128, 2048, 256),     # dual-xys small batch
        (211, 39, 48, 1024, 256),   # static case 1
        (32, 8, 129, 2176, 256),    # slow path boundary
        (301, 8, 16, 2048, 256),
    ]
    for shape in shapes:
        for mode in ("dense", "sparse_invalid", "boundaries", "out_of_range"):
            for seed in range(args.seeds):
                run(*shape, mode=mode, seed=7 + seed)
    print("done")


if __name__ == "__main__":
    main()
