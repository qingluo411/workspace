"""Check the graph's fixed-address group update against the eager reference."""

from types import SimpleNamespace

import pytest
import sparse_replay
import torch
from sparse_replay import SparseReplay
from vllm_cl.qwen4.sparse import append_groups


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
