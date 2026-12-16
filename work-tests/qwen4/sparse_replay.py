# SPDX-License-Identifier: Apache-2.0
"""Fixed-address Qwen4 sparse decode state for a synchronous 4K graph."""

import torch
from vllm_cl.qwen4.sparse import packed_gqa, rotate


class SparseReplay:
    def __init__(self, layer_ids, n, device):
        self.n = n
        self.device = device
        self.layers = tuple(layer_ids)
        self.keys = {}
        self.pending = {}
        self.cs = {}
        for layer in self.layers:
            self.keys[layer] = torch.zeros(
                n, 1024, 128, device=device, dtype=torch.bfloat16
            )
            self.pending[layer] = torch.zeros(
                n, 3, 128, device=device, dtype=torch.bfloat16
            )
            self.cs[layer] = torch.zeros(n, 64, device=device, dtype=torch.bfloat16)
        self.ready = torch.zeros(n, 1024, 1, device=device, dtype=torch.bool)
        self.lengths = torch.ones(n, dtype=torch.int32, device=device)
        self.live_pages = torch.zeros(n, 16, device=device, dtype=torch.bool)
        self.weights = torch.ones(n, 4, device=device, dtype=torch.float32)
        self.table = (
            torch.arange(n * 16, dtype=torch.int32, device="cpu").view(n, 16).to(device)
        )
        self.bounds = torch.arange(n + 1, dtype=torch.int32, device="cpu").to(device)
        self.dense = torch.full((n, 2051), -1, dtype=torch.int32, device=device)
        self.sparse = torch.zeros(n, 1, dtype=torch.bool, device=device)

    def prepare(self, rows, states):
        if not 1 <= len(rows) <= self.n or len(rows) != len(states):
            raise ValueError("invalid live rows")
        ends = torch.zeros(self.n, dtype=torch.int32, device="cpu")
        for i, (row, (state, _)) in enumerate(zip(rows, states, strict=True)):
            _, a, b, start, _, plan = row
            if a != i or b != i + 1 or not 0 <= start < 4096 or plan is not None:
                raise ValueError(
                    "sparse graph only handles a single 4K decode token per row without prefix"
                )
            ends[i] = start + 1
            if start < 2051:
                # Short rows in a mixed batch consume ordered indices, not KPool results.
                continue
            for layer in self.layers:
                entry = state[layer]
                if len(entry["keys"]) != start // 4:
                    raise ValueError("stale compressed graph keys")
                self.keys[layer][i, : start // 4].copy_(entry["keys"])
                if start % 4 == 3:
                    if entry["raw"].shape != (3, 128) or entry["cs"].shape != (3, 64):
                        raise ValueError("incomplete graph group history")
                    self.pending[layer][i].copy_(entry["raw"])
                    self.cs[layer][i].copy_(entry["cs"][0])
        lengths = ends[:, None]
        is_sparse = lengths >= 2052
        slots = torch.arange(1024, device="cpu")[None, :]
        ready = is_sparse & (lengths % 4 == 0) & (slots == lengths // 4 - 1)
        self.ready.copy_(ready.unsqueeze(-1))
        self.sparse.copy_(is_sparse)
        self.live_pages.copy_(torch.arange(16, device="cpu")[None, :] * 256 < lengths)
        self.lengths.copy_(torch.where(ends >= 2052, ends, 1))
        indices = torch.arange(2051, device="cpu", dtype=torch.int32)[None, :]
        self.dense.copy_(torch.where(indices < lengths, indices, -1))

    def complete(self, layer, raw, norm):
        together = torch.cat((self.pending[layer], raw[:, None, :]), dim=1)
        new = norm(together.float().mean(1).to(raw.dtype)).unsqueeze(1)
        rotated = rotate(new, self.cs[layer])
        return torch.where(self.ready, rotated, self.keys[layer])

    def attend(self, block, meta, layer, cache, q, k, v, iq, ik, cs):
        if (
            meta is None
            or meta.block_table.shape[0] < self.n
            or meta.block_table.shape[1] < 16
            or cache.shape[3] != 256
        ):
            raise ValueError(
                "sparse graph requires materialized 256-token KV pages for 4K"
            )
        layer.impl.do_kv_cache_update(
            layer,
            k.view(-1, 1, 256),
            v.clone().view(-1, 1, 256),
            cache,
            meta.slot_mapping,
        )
        keys = self.complete(block.idx, ik, block.indexer.k_layernorm)
        query = rotate(block.indexer.q_layernorm(iq.reshape(-1, 4, 128)), cs)
        selected = torch.dlc_vllm_kpool_select_topk(
            query.contiguous(),
            self.weights,
            keys.reshape(-1, 64, 128),
            self.table,
            self.bounds,
            self.lengths,
            2048,
            4,
            128**-0.5,
            1.0,
        )
        ids = torch.where(self.sparse, selected, self.dense)
        table = torch.where(self.live_pages, meta.block_table[: self.n, :16], 0)
        output = [
            packed_gqa(
                q[i : i + 1].view(1, block.num_heads, 256),
                cache,
                table[i],
                ids[i : i + 1],
                4096,
            )
            for i in range(self.n)
        ]
        return torch.cat(output).view(self.n, block.q_size)
