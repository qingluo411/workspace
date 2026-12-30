"""Check the graph's fixed-address group update against the eager reference."""

from types import SimpleNamespace

import pytest
import torch
from vllm_cl.qwen4 import sparse_replay
from vllm_cl.qwen4.sparse import append_groups
from vllm_cl.qwen4.sparse_replay import SparseReplay


def norm(x):
    return torch.nn.functional.normalize(x.float(), dim=-1).to(x.dtype)


def prepare(buffer, starts):
    device = buffer.device
    rows = []
    states = []
    expected = []
    raw = []
    for i, start in enumerate(starts):
        rows.append((str(i), i, i + 1, start, None, None))
        sequence = torch.randn(start + 1, 128, dtype=torch.bfloat16, device=device)
        cs = torch.randn(start + 1, 64, dtype=torch.bfloat16, device=device)
        entry = {}
        append_groups(sequence[:-1], cs[:-1], entry, norm, 0)
        states.append(({3: entry}, None))
        target = dict(entry)
        expected.append(append_groups(sequence[-1:], cs[-1:], target, norm, start))
        raw.append(sequence[-1])
    buffer.prepare(rows, states)
    raw += [torch.zeros_like(raw[0]) for _ in range(buffer.n - len(raw))]
    return rows, states, expected, torch.stack(raw)


@pytest.mark.parametrize("tail", range(4))
def test_group_boundaries_and_reuse(tail):
    b = SparseReplay([3], 4, "cpu")
    for starts in [
        [2051 + tail, 257, 4095, 2050],
        [4094, 1, 2051 + tail],
        [2052 + tail],
    ]:
        _, _, expected, ik = prepare(b, starts)
        actual = b.complete(3, ik, norm)
        for i, start in enumerate(starts):
            assert b.live_pages[i].sum() == start // 256 + 1
            if start >= 2051:
                n = (start + 1) // 4
                assert torch.equal(actual[i, :n], expected[i])
                assert b.lengths[i] == start + 1
                assert b.ready[i].sum() == int(start % 4 == 3)
            else:
                assert b.dense[i].ge(0).sum() == start + 1
                assert b.lengths[i] == 1
        assert not b.live_pages[len(starts) :].any()
        assert (b.dense[len(starts) :] == -1).all()


@pytest.mark.parametrize(
    "error",
    [
        "missing_key",
        "missing_raw",
        "prefix",
        "too_long",
        "wrong_row",
        "multiple",
        "empty",
    ],
)
def test_reject_stale_or_ineligible(error):
    b = SparseReplay([3], 1, "cpu")
    rows, states, _, _ = prepare(b, [2051])
    state = states[0][0][3]
    if error == "missing_key":
        state["keys"] = state["keys"][:-1]
    elif error == "missing_raw":
        state["raw"] = state["raw"][:-1]
    elif error == "empty":
        rows = []
    else:
        row = list(rows[0])
        idx, val = {
            "prefix": (5, (256,)),
            "too_long": (3, 4096),
            "wrong_row": (1, 1),
            "multiple": (2, 2),
        }[error]
        row[idx] = val
        rows[0] = tuple(row)
    with pytest.raises(ValueError):
        b.prepare(rows, states)


def test_mixed_attention_metadata(monkeypatch):
    b = SparseReplay([3], 4, "cpu")
    _, _, expected, ik = prepare(b, [2051, 4, 4095])
    kv = torch.zeros(2, 34, 1, 256, 256, dtype=torch.bfloat16)
    meta = SimpleNamespace(
        slot_mapping=torch.tensor([4, 5, 6, -1]),
        block_table=torch.arange(64).view(4, 16).int() + 1,
    )
    calls = []

    def update(layer, k, v, cache, slots):
        assert cache is kv and slots is meta.slot_mapping
        calls.append("update")

    def select(query, weights, keys, table, bounds, lengths, *args):
        assert calls == ["update"]
        assert lengths.tolist() == [2052, 1, 4096, 1]
        assert bounds.tolist() == [0, 1, 2, 3, 4]
        for i in [0, 2]:
            groups = keys[table[i].long()].reshape(-1, 128)
            assert torch.equal(groups[: len(expected[i])], expected[i])
        return torch.arange(2051, dtype=torch.int32).repeat(4, 1).flip(-1)

    def packed(q, cache, table, ids):
        assert table.shape == (8192,)
        calls.append(
            (
                int(b.live_pages[len(calls) - 1].sum()),
                int(ids.ge(0).sum()),
                int(ids[0, 0]),
            )
        )
        return q

    monkeypatch.setattr(torch, "dlc_vllm_kpool_select_topk", select, raising=False)
    monkeypatch.setattr(sparse_replay, "replay_gqa", packed)
    block = SimpleNamespace(
        idx=3,
        num_heads=4,
        q_size=1024,
        indexer=SimpleNamespace(k_layernorm=norm, q_layernorm=norm),
    )
    layer = SimpleNamespace(impl=SimpleNamespace(do_kv_cache_update=update))
    q, k, v, iq, cs = [
        torch.randn(4, d, dtype=torch.bfloat16) for d in (1024, 256, 256, 512, 64)
    ]
    assert torch.equal(b.attend(block, meta, layer, kv, q, k, v, iq, ik, cs), q)
    assert calls == ["update", (9, 2051, 2050), (1, 5, 0), (16, 2051, 2050), (0, 0, -1)]


def test_interleaved_paged_lookup(monkeypatch):
    ends = torch.tensor([2052, 4096, 0], dtype=torch.int32)
    table = torch.stack(
        (torch.arange(16, 0, -1), torch.arange(1, 17), torch.zeros(16))
    ).int()
    table[0, 9:] = -111
    offsets = sparse_replay.page_offsets(table, ends, 17)
    cache = torch.arange(17 * 512 * 256).view(17, 2, 1, 256, 256).bfloat16()
    ids = torch.arange(2051, dtype=torch.int32)[None, :]
    q = torch.zeros(1, 4, 256, dtype=torch.bfloat16)

    def custom(query, kv, idx, scale, dim):
        assert torch.equal(idx[0, :2051], ids[0]) and (idx[0, 2051:] == -1).all()
        assert kv.shape == (4096, 512)
        for i in range(16):
            expected = (
                cache[16 - i if i < 9 else 16, :, 0].transpose(0, 1).reshape(256, 512)
            )
            assert torch.equal(kv[i * 256 : (i + 1) * 256], expected)
        return query, None

    monkeypatch.setattr(torch, "dlc_sparse_attention_kv_cache", custom, raising=False)
    assert torch.equal(
        sparse_replay.replay_gqa(q, cache.transpose(0, 1), offsets[0], ids), q
    )
    for invalid in (-1, 0, 17):
        table[0, 8] = invalid
        with pytest.raises(ValueError):
            sparse_replay.page_offsets(table, ends, 17)


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize(
    "start", [2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 4092]
)
def test_verification_group_causality(width, start):
    b = SparseReplay([3], 3, "cpu", width)
    raw, cs, targets, states, rows = [], [], [], [], []
    for i, pos in enumerate([start, 17]):
        seq = torch.randn(pos + width, 128, dtype=torch.bfloat16)
        rope = torch.randn(pos + width, 64, dtype=torch.bfloat16)
        entry = {}
        append_groups(seq[:pos], rope[:pos], entry, norm, 0)
        states.append(({3: entry}, None))
        rows.append((str(i), i * width, (i + 1) * width, pos, None, None))
        raw.append(seq[pos:])
        cs.append(rope[pos:])
        targets.append(append_groups(seq[pos:], rope[pos:], dict(entry), norm, pos))
    b.prepare(rows, states)
    raw.append(torch.zeros_like(raw[0]))
    cs.append(torch.zeros_like(cs[0]))
    actual = b.complete(3, torch.cat(raw), norm, torch.cat(cs))
    if start + width >= 2052:
        assert torch.equal(actual[0, : len(targets[0])], targets[0])
    assert b.bounds.tolist() == [0, width, 2 * width, 3 * width]
    assert b.sparse.flatten().tolist() == [
        start + j >= 2052 for j in range(1, width + 1)
    ] + [False] * (2 * width)
    assert b.dense[width : 2 * width].ge(0).sum(1).tolist() == list(
        range(18, 18 + width)
    )
    assert not b.dense[2 * width :].ge(0).any()
    assert not b.ready[1:].any()


@pytest.mark.parametrize("bs,vs", [(512, 256), (1024, 256), (256, 17 * 256)])
@pytest.mark.parametrize("tiles", [False, True])
def test_pitched_draft_pages(monkeypatch, bs, vs, tiles):
    # Detect accidental reads from other layers and the unused pitch.
    store = torch.full((bs * 16 + vs + 256, 256), float("nan"), dtype=torch.bfloat16)
    kv = store.as_strided((2, 17, 1, 256, 256), (vs * 256, bs * 256, 65536, 256, 1))
    for page in range(1, 17):
        kv[0, page].fill_(page)
        kv[1, page].fill_(100 + page)
    table = torch.arange(16, 0, -1, dtype=torch.int32)[None]
    offsets = sparse_replay.page_offsets(
        table, torch.tensor([4096]), 17, *sparse_replay.cache_layout(kv), tiles=tiles
    )

    def attention(q, data, idx, scale, width):
        assert torch.isfinite(data).all()
        assert torch.equal(data[::256, 0].int(), table[0])
        assert torch.equal(data[::256, 256].int(), 100 + table[0])
        assert idx.shape == (3, 2176)
        return q, None

    monkeypatch.setattr(
        torch, "dlc_sparse_attention_kv_cache", attention, raising=False
    )
    q = torch.randn(3, 4, 256, dtype=torch.bfloat16)
    sparse_replay.replay_gqa(q, kv, offsets[0], torch.zeros(3, 2051, dtype=torch.int32))


@pytest.mark.parametrize("width", range(1, 5))
def test_batched_qsa_disjoint_ids_and_no_future_tokens(monkeypatch, width):
    monkeypatch.setenv("QWEN4_BATCHED_QSA", "1")
    b = SparseReplay([3], 4, "cpu", width)
    assert b.batched
    ids = torch.tensor([0, -1, 1, 3, 2050, 4095, 4096, -5], dtype=torch.int32).expand(
        4 * width, -1
    )
    lengths = [4096, 2052, 5, 0]
    limits = torch.tensor(
        [max(0, end - width + j + 1) for end in lengths for j in range(width)],
        dtype=torch.int32,
    )[:, None]
    packed = sparse_replay.packed_batch_ids(ids, b.bases, limits)
    for i in range(4 * width):
        assert packed[i].tolist() == [
            v + i // width * 4096 if 0 <= v < int(limits[i]) else -1
            for v in ids[i].tolist()
        ]


def test_batched_sparse_page_gather_preserves_order(monkeypatch):
    cache = torch.empty(2, 33, 1, 256, 256, dtype=torch.bfloat16)
    cache[:, 0].fill_(float("nan"))
    for i in range(1, 33):
        cache[0, i].fill_(i)
        cache[1, i].fill_(100 + i)
    table = torch.arange(32, 0, -1, dtype=torch.int32).reshape(2, 16)
    offsets = sparse_replay.page_offsets(
        table, torch.tensor([4096, 4096]), 33, *sparse_replay.cache_layout(cache)
    )
    ids = torch.full((4, 2051), -1, dtype=torch.int32)
    ids[:, 0] = torch.tensor([0, 4095, 4096, 8191])

    def attention(q, data, idx, scale, width):
        assert data.shape == (8192, 512)
        assert data[idx[:, 0].long(), 0].tolist() == [32, 17, 16, 1]
        assert data[idx[:, 0].long(), 256].tolist() == [132, 117, 116, 101]
        assert idx[:, 1:].eq(-1).all()
        return q, None

    monkeypatch.setattr(
        torch, "dlc_sparse_attention_kv_cache", attention, raising=False
    )
    sparse_replay.replay_gqa(
        torch.zeros(4, 4, 256, dtype=torch.bfloat16), cache, offsets, ids
    )


@pytest.mark.parametrize("bs,vs", [(512, 256), (1024, 256), (256, 5000 * 256)])
def test_tile_addresses_match_row_offsets_for_every_live_and_unused_page(bs, vs):
    table = torch.stack(
        [torch.arange(32, 16, -1), torch.arange(1, 17), torch.zeros(16)]
    ).int()
    ends = torch.tensor([4096, 2052, 0], dtype=torch.int32)
    table[1, 9:] = -1
    rows = sparse_replay.page_offsets(table, ends, 5000, bs, vs)
    tiles = sparse_replay.page_offsets(table, ends, 5000, bs, vs, tiles=True)
    assert tiles.shape == (3, 32)
    assert torch.equal(
        rows, (tiles[:, :, None] * 256 + torch.arange(256)).flatten(1).int()
    )
    with pytest.raises(ValueError, match="unaligned"):
        sparse_replay.page_offsets(table, ends, 5000, bs + 1, vs, tiles=True)


@pytest.mark.parametrize("capacity", (8192, 16384, 32768, 65536))
def test_long_graph_exact_groups_page_edges_and_reorder(monkeypatch, capacity):
    monkeypatch.setenv("QWEN4_TILE_GATHER", "1")
    monkeypatch.setenv("QWEN4_BATCHED_QSA", "1")
    b = SparseReplay([3], 2, "cpu", capacity=capacity)
    count = capacity // 256
    assert b.table.shape == (2, count)
    assert b.batched == (2 * capacity <= 65536)
    if b.batched:
        assert b.bases.flatten().tolist() == [0, capacity]
    assert b.offsets[3].shape == (2, count * 2)
    for starts in ([capacity - 1, 4096], [4096, capacity - 1]):
        _, _, expected, raw = prepare(b, starts)
        actual = b.complete(3, raw, norm)
        for i, start in enumerate(starts):
            size = (start + 1) // 4
            assert torch.equal(actual[i, :size], expected[i])
            assert b.live_pages[i].sum() == start // 256 + 1
            if b.batched:
                assert b.limits[i].item() == start + 1
    pages = torch.arange(count, 0, -1, dtype=torch.int32)[None]
    ends = torch.tensor([capacity], dtype=torch.int32)
    result = sparse_replay.page_offsets(
        pages, ends, count + 1, capacity=capacity, tiles=True
    )
    assert torch.equal(result[:, ::2], 2 * pages)
    assert torch.equal(result[:, 1::2], 2 * pages + 1)
    with pytest.raises(ValueError):
        sparse_replay.page_offsets(
            pages, ends + 1, count + 1, capacity=capacity, tiles=True
        )
    pages[0, -1] = 0
    with pytest.raises(ValueError, match="missing"):
        sparse_replay.page_offsets(
            pages, ends, count + 1, capacity=capacity, tiles=True
        )
    assert not SparseReplay([3], 4, "cpu", capacity=32768).batched


def test_sparse_capacity_matches_device_and_engine(monkeypatch):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=32768),
        cache_config=SimpleNamespace(block_size=256),
        parallel_config=SimpleNamespace(tensor_parallel_size=4),
    )
    monkeypatch.delenv("QWEN4_SPARSE_GRAPH_MAX", raising=False)
    monkeypatch.delenv("QWEN4_TILE_GATHER", raising=False)
    monkeypatch.setenv("QWEN4_SPARSE_GRAPH", "1")
    assert sparse_replay.graph_capacity(cfg) == 4096
    monkeypatch.setenv("QWEN4_SPARSE_GRAPH_MAX", "32768")
    with pytest.raises(ValueError, match="tile"):
        sparse_replay.graph_capacity(cfg)
    monkeypatch.setenv("QWEN4_TILE_GATHER", "1")
    assert sparse_replay.graph_capacity(cfg) == 32768
    monkeypatch.setenv("QWEN4_SPARSE_GRAPH_MAX", "65536")
    with pytest.raises(ValueError, match="fit"):
        sparse_replay.graph_capacity(cfg)
    cfg.model_config.max_model_len = 65536
    assert sparse_replay.graph_capacity(cfg) == 65536
    cfg.model_config.max_model_len = 4096
    with pytest.raises(ValueError, match="fit"):
        sparse_replay.graph_capacity(cfg)
    cfg.parallel_config.tensor_parallel_size = 8
    assert sparse_replay.graph_capacity(cfg) == 0


@pytest.mark.parametrize("depth", (1, 2, 3))
@pytest.mark.parametrize("batch", (2, 3, 4))
def test_variable_draft_groups_keep_actual_offsets(monkeypatch, depth, batch):
    from itertools import product

    monkeypatch.setenv("QWEN4_BATCHED_QSA", "1")
    width = depth + 1
    tensors = {}
    for row in range(batch):
        for tail in range(4):
            start = (2052 if row != 1 else 2048) + tail
            raw = torch.randn(start + width, 128, dtype=torch.bfloat16)
            cs = torch.randn(start + width, 64, dtype=torch.bfloat16)
            state = {}
            append_groups(raw[:start], cs[:start], state, norm, 0)
            tensors[row, tail] = (start, raw[start:], cs[start:], state)
    graphs = {}
    for j, widths in enumerate(product(range(1, width + 1), repeat=batch)):
        count = sum(widths)
        if count in (batch, batch * width):
            continue
        if count not in graphs:
            graphs[count] = SparseReplay(
                [40], batch, "cpu", width, compact_tokens=count
            )
        g = graphs[count]
        bounds, raw, cs, states, expected, rows, limits, bases = (
            [0],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        for i, n in enumerate(widths):
            start, new, rotations, state = tensors[(i + j) % batch, (i + j) % 4]
            rows.append((str(i), bounds[-1], bounds[-1] + n, start, None, None))
            bounds.append(bounds[-1] + n)
            raw.append(new[:n])
            cs.append(rotations[:n])
            states.append(({40: state}, None))
            expected.append(
                append_groups(new[:n], rotations[:n], dict(state), norm, start)
            )
            limits.extend(range(start + 1, start + n + 1))
            bases.extend([i * 4096] * n)
        g.prepare(rows, states)
        actual = g.complete(40, torch.cat(raw), norm, torch.cat(cs))
        assert g.bounds.tolist() == bounds
        assert g.limits.flatten().tolist() == limits
        assert g.bases.flatten().tolist() == bases
        assert g.sparse.flatten().tolist() == [n >= 2052 for n in limits]
        for i, reference in enumerate(expected):
            if limits[bounds[i + 1] - 1] >= 2052:
                assert torch.equal(actual[i, : len(reference)], reference)
    assert len(graphs) == batch * depth - 1


def test_reject_partial_or_padded_compact_rows(monkeypatch):
    from vllm_cl.qwen4.draft_graph import valid_layout

    monkeypatch.setenv("QWEN4_BATCHED_QSA", "1")
    g = SparseReplay([40], 2, "cpu", 4, compact_tokens=5)
    with pytest.raises(ValueError, match="incomplete"):
        g.prepare([("x", 0, 2, 5, None, None)], [({}, None)])
    desc = SimpleNamespace(num_tokens=5, num_reqs=2)
    assert valid_layout(desc, [0, 1, 5], [100, 4096], 3, 4096, True)
    for bounds, ends in [
        ([0, 1, 5], [1, 95]),
        ([0, 1, 4], [33, 64]),
        ([0, 2, 5], [100, 4097]),
        ([0, 5, 5], [100, 1024]),
        ([0, 2, 5], [100]),
    ]:
        assert not valid_layout(desc, bounds, ends, 3, 4096, True)
    assert not valid_layout(desc, [0, 1, 5], [100, 4096], 3, 4096, False)


@pytest.mark.parametrize("width", (1, 2, 3, 4))
@pytest.mark.parametrize(
    "start", (2047, 2048, 2050, 2051, 2052, 2053, 2054, 2055, 4092)
)
def test_sparse_key_commit_owns_history_and_rewinds(monkeypatch, width, start):
    from vllm_cl.qwen4.rollback import remember_group, rewind

    monkeypatch.setenv("QWEN4_REUSE_SPARSE_KEYS", "1")
    graph = SparseReplay([3], 1, "cpu", width)
    end = start + width
    x = torch.randn(end, 128, dtype=torch.bfloat16)
    cs = torch.randn(end, 64, dtype=torch.bfloat16)
    group = {}
    remember_group(group, x[:start], cs[:start], start, 3)
    append_groups(x[:start], cs[:start], group, norm, 0)
    graph.prepare([("a", 0, width, start, None, None)], [({3: group}, None)])
    raw, rotations = x[start:].clone(), cs[start:].clone()
    graph.complete(3, raw, norm, rotations)
    remember_group(group, raw, rotations, end, 3)
    used = graph.commit_group(3, 0, group, start, raw, rotations)
    assert used == (end >= 2052 and start // 4 != end // 4)
    if not used:
        append_groups(raw, rotations, group, norm, start)
    graph.completed[3].fill_(float("nan"))
    raw.fill_(float("nan"))
    rotations.fill_(float("nan"))
    for drop in range(width):
        state = {3: dict(group), "length": end}
        rewind(state, end - drop, 3)
        expected = {}
        append_groups(x[: end - drop], cs[: end - drop], expected, norm, 0)
        for name in ("keys", "cs", "raw"):
            assert (name in state[3]) == (name in expected)
            if name in expected:
                assert torch.equal(state[3][name], expected[name])


def test_sparse_commit_rejects_wrong_history(monkeypatch):
    monkeypatch.setenv("QWEN4_REUSE_SPARSE_KEYS", "1")
    graph = SparseReplay([40], 1, "cpu", 4)
    with pytest.raises(ValueError, match="key commit"):
        graph.commit_group(
            40,
            0,
            {"keys": torch.empty(510, 128)},
            2051,
            torch.empty(1, 128),
            torch.empty(1, 64),
        )
