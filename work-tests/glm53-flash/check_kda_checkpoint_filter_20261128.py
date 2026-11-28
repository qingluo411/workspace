"""Check the H1 prefiltered checkpoint metadata against the legacy device mask.

The builder must produce exactly the rows the old per-layer
``dest = state_indices[valid]; keep = dest > 0`` logic would keep.
Runs both host-table and D2H-fallback paths.  Requires a free DLC device.
"""
from types import SimpleNamespace

import numpy as np
import torch

from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder


def build(block_table_np, use_host_table, seed=0):
    rng = np.random.default_rng(seed)
    num_reqs = 4
    seq_lens = [900, 300, 129, 64]
    qsl = [0]
    for n in seq_lens:
        qsl.append(qsl[-1] + n)
    max_blocks = 8
    bt = block_table_np(max_blocks, rng, num_reqs)
    dev = torch.device("dlc:0")
    m = SimpleNamespace(
        query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=dev),
        query_start_loc_cpu=torch.tensor(qsl, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        block_table_tensor=torch.tensor(bt, dtype=torch.int32, device=dev),
    )
    if use_host_table:
        m._dlc_block_table_np = bt
    spec = SimpleNamespace(
        block_size=256,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(prefix_match_unit=None),
        speculative_config=None,
    )
    builder = MambaPrefillCheckpointBuilder(cfg, spec)
    return builder.build(m, list(range(num_reqs))), dev


def expected_from_legacy(meta, dev):
    offsets = meta.checkpoint_offsets.to("cpu").tolist()
    state = meta.state_indices.to("cpu").tolist()
    valid = [i for i, (off, dest) in enumerate(zip(offsets, state)) if off > 0 and dest > 0]
    return valid, [state[i] for i in valid]


def main():
    # Mix of allocated ids, an unallocated (0) entry, and a row whose
    # checkpoint column lands on the 0 entry.
    def table(max_blocks, rng, num_reqs):
        bt = rng.integers(1, 200, size=(num_reqs, max_blocks)).astype(np.int32)
        bt[2, 2] = 0
        return bt

    for use_host in (True, False):
        for seed in range(6):
            meta, dev = build(table, use_host, seed)
            assert meta is not None
            exp_valid, exp_dest = expected_from_legacy(meta, dev)
            got_valid = meta.valid_indices.to("cpu").tolist()
            got_dest = meta.dest_indices.to("cpu").tolist()
            assert got_valid == exp_valid, (use_host, seed, got_valid, exp_valid)
            assert got_dest == exp_dest, (use_host, seed, got_dest, exp_dest)
            assert all(d > 0 for d in got_dest)
        print(f"host_table={use_host}: 6 seeds OK")


if __name__ == "__main__":
    main()
