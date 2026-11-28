"""Verify the host mirror of #19 against the DLC kernel.

Covers: completed pools, tail-only tokens, negative block ids, padded rows,
multi-request batches.  Requires a free DLC device.

    python check_kpool_slots_cpu_20261128.py
"""
import argparse
from types import SimpleNamespace

import numpy as np
import torch

from vllm_cl.kpool_worker_slots import compute_slots_cpu_rows


def run_case(seed, num_reqs, pool_size=4, pools_per_block=64, max_blocks=8):
    rng = np.random.default_rng(seed)
    qlen = rng.integers(1, 9, size=num_reqs)
    before = rng.integers(0, 32, size=num_reqs)
    qsl = np.concatenate([[0], np.cumsum(qlen)]).astype(np.int64)
    seq = (before + qlen).astype(np.int64)
    T = int(qsl[-1])

    pool_table = rng.integers(0, 200, size=(num_reqs, max_blocks)).astype(np.int32)
    pool_table[rng.random(pool_table.shape) < 0.15] = -1
    tail_pages = rng.integers(0, 200, size=num_reqs).astype(np.int32)
    tail_pages[rng.random(num_reqs) < 0.15] = -1

    cm = SimpleNamespace(
        query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(seq, dtype=torch.int32),
    )
    dev = torch.device("dlc:0")
    positions = np.empty(T, dtype=np.int64)
    for r in range(num_reqs):
        positions[qsl[r]:qsl[r + 1]] = (seq[r] - qlen[r]) + np.arange(qlen[r])

    host_pool = compute_slots_cpu_rows(
        cm, num_tokens=T, role="pool",
        pool_table_np=pool_table, pool_size=pool_size,
        pools_per_block=pools_per_block,
    )
    host_tail = compute_slots_cpu_rows(
        cm, num_tokens=T, role="tail",
        tail_pages_np=tail_pages, pool_size=pool_size,
        pools_per_block=pools_per_block,
    )

    dev_pool, dev_tail = torch.dlc_kpool_slot_mapping(
        torch.tensor(qsl, dtype=torch.int32, device=dev),
        torch.tensor(qlen, dtype=torch.int32, device=dev),
        torch.tensor(positions, dtype=torch.int64, device=dev),
        torch.tensor(pool_table, dtype=torch.int32, device=dev),
        torch.tensor(tail_pages, dtype=torch.int32, device=dev),
        torch.ones(T, dtype=torch.bool, device=dev),
        torch.arange(num_reqs, dtype=torch.int64, device=dev),
        pool_size, pools_per_block, T,
    )
    dp = dev_pool.cpu().tolist()
    dt = dev_tail.cpu().tolist()
    assert host_pool == dp, f"pool mismatch seed={seed}\nhost={host_pool}\ndev ={dp}"
    assert host_tail == dt, f"tail mismatch seed={seed}\nhost={host_tail}\ndev ={dt}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=20)
    args = ap.parse_args()
    for seed in range(args.cases):
        run_case(seed, num_reqs=1 + seed % 8)
    print(f"OK: {args.cases} cases matched custom_kpool_slot_mapping")


if __name__ == "__main__":
    main()
