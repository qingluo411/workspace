"""Invariant tests for private GDN verification pages and runner metadata."""

from types import SimpleNamespace

import pytest
import torch
from step_verifier import plan_rows, publish, verify, working_pages


def fixture(width, dim_first):
    meta = SimpleNamespace(
        num_spec_decodes=2,
        num_decodes=0,
        num_prefills=0,
        num_accepted_tokens=torch.tensor([width, 1]),
        spec_state_indices_tensor=torch.tensor([[3, 2, 4, 1], [8, 7, 5, 6]])[:, :width],
    )
    history = torch.arange(10 * 6 * 16).reshape(10, 6, 16)
    conv = history.transpose(1, 2).contiguous() if dim_first else history
    ssm = torch.arange(10 * 4 * 8 * 8).reshape(10, 4, 8, 8)
    layer = SimpleNamespace(
        linear_attn=SimpleNamespace(prefix="linear", kv_cache=(conv, ssm))
    )
    return [layer], {"linear": meta}, conv.transpose(1, 2) if dim_first else conv, ssm


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("dim_first", [True, False])
def test_compact_state(width, dim_first):
    layers, meta, history, ssm = fixture(width, dim_first)
    original = ssm.clone()
    before = history.clone()
    buf = working_pages(layers, meta, width, 2, dim_first)
    _, _, (_, scratch), _, current, pages = buf[0]
    assert torch.equal(current[1], history[3, width - 1 : width + 2]) and torch.equal(
        current[2], history[8, :3]
    )
    assert torch.equal(scratch[1], ssm[pages[0][width - 1]]) and torch.equal(
        scratch[2], ssm[8]
    )
    for step in range(width):
        current[:, :-1] = current[:, 1:].clone()
        current[:, -1].fill_(-100 - step)
        scratch.fill_(-200 - step)
        publish(buf, step)
        for i, row in enumerate(pages, 1):
            assert torch.equal(history[row[0], step : step + 3], current[i])
            for k, p in enumerate(row):
                if k > step:
                    assert torch.equal(ssm[p], original[p])
                else:
                    assert (ssm[p] == -200 - k).all()
    assert torch.equal(ssm[0], original[0]) and torch.equal(history[1], before[1])


@pytest.mark.parametrize("start", [1, 2, 510, 2050])
def test_token_history(start):
    seq = torch.arange(start + 4)
    rows = [("request", 0, 4, start, seq[max(0, start - 2) :], None)]
    for step in range(4):
        (row,) = plan_rows(rows, step)
        assert row[:4] == ("request", 0, 1, start + step)
        assert torch.equal(row[4], seq[max(0, start + step - 2) : start + step + 1])


def test_uncommitted_page_rejected():
    layers, meta, _history, _ssm = fixture(3, False)
    meta["linear"].spec_state_indices_tensor[0, 0] = 8
    with pytest.raises(ValueError):
        working_pages(layers, meta, 3, 2, False)


@pytest.mark.parametrize("fail", [False, True])
def test_restore_context_even_on_error(monkeypatch, fail):
    from vllm.model_executor.layers.mamba import mamba_utils
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    from vllm import forward_context

    layers, meta, _history, _ssm = fixture(3, False)
    old_cache = layers[0].linear_attn.kv_cache
    meta["linear"] = GDNAttentionMetadata(
        num_prefill_tokens=0,
        num_decode_tokens=0,
        num_spec_decode_tokens=6,
        num_actual_tokens=6,
        **vars(meta["linear"]),
    )
    mapping = {"test": torch.arange(6)}
    ctx = SimpleNamespace(attn_metadata=meta, slot_mapping=mapping, moe_layer_index=3)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: False)

    class Model:
        depth = 2

        def __call__(self, ids, positions, segments):
            assert (
                ctx.moe_layer_index == 3
                and ctx.attn_metadata["linear"].num_decodes == 2
            )
            assert torch.equal(ctx.slot_mapping["test"], ids)
            ctx.moe_layer_index += 1
            if fail:
                raise RuntimeError("abort")
            self.feedback = ids[:, None] * 2
            return ids[:, None]

    model = Model()
    model.layers = layers
    rows = [
        ("a", 0, 3, 4, torch.arange(5), None),
        ("b", 3, 6, 7, torch.arange(5), None),
    ]
    ids = torch.arange(6)
    if fail:
        with pytest.raises(RuntimeError, match="abort"):
            verify(model, ids, ids, rows)
    else:
        out = verify(model, ids, ids, rows)
        assert torch.equal(out.flatten(), ids) and torch.equal(
            model.feedback.flatten(), 2 * ids
        )
    assert ctx.attn_metadata is meta and ctx.slot_mapping is mapping
    assert ctx.moe_layer_index == (3 if fail else 4)
    assert layers[0].linear_attn.kv_cache is old_cache


@pytest.mark.parametrize("length", [1, 2, 3, 508, 509, 512, 1025, 2052, 2165, 3968])
@pytest.mark.parametrize("generated", [0, 1, 2, 5, 15])
def test_preemption_schedule(length, generated):
    from replay_scheduler import ReplayScheduler

    scheduler = object.__new__(ReplayScheduler)
    scheduler.num_spec_tokens = 0
    scheduler.num_prefill_lookahead = 0
    request = SimpleNamespace(num_prompt_tokens=length, num_tokens=length + generated)
    offset = 0
    widths = []
    while offset < request.num_tokens:
        limit = min(508, request.num_tokens - offset)
        width = scheduler._reserve_prefill_lookahead(request, offset, limit)
        assert 0 < width <= limit
        widths.append(width)
        offset += width
    assert (
        widths
        == [508] * (length // 508)
        + ([length % 508] if length % 508 else [])
        + [1] * generated
    )


@pytest.mark.parametrize("length", [1, 508, 509, 512, 1024, 2052, 3968])
@pytest.mark.parametrize("budget", [508, 509, 510, 511, 512])
def test_fixed_cap_with_or_without_neighbors(length, budget):
    from replay_scheduler import BoundedReplayScheduler

    scheduler = object.__new__(BoundedReplayScheduler)
    scheduler.num_spec_tokens = scheduler.num_prefill_lookahead = 0
    scheduler.scheduler_config = SimpleNamespace(long_prefill_token_threshold=508)
    request = SimpleNamespace(num_prompt_tokens=length, num_tokens=length + 5)
    actual = []
    offset = 0
    while offset < request.num_tokens:
        quota = min(request.num_tokens - offset, budget)
        count = scheduler._reserve_prefill_lookahead(request, offset, quota)
        assert 0 < count <= quota
        actual.append(count)
        offset += count
    assert (
        actual
        == [508] * (length // 508) + ([length % 508] if length % 508 else []) + [1] * 5
    )


@pytest.mark.parametrize("width", [2, 3, 4])
@pytest.mark.parametrize("dim_first", [True, False])
def test_preserve_padded_physical_pitch(width, dim_first):
    layers, meta, _, _ = fixture(width, dim_first)
    conv = torch.empty_strided((10, 6, 16), (1024, 16, 1)).normal_()
    ssm = torch.empty_strided((10, 4, 8, 8), (1024, 64, 8, 1)).normal_()
    history = conv.transpose(1, 2) if dim_first else conv
    layers[0].linear_attn.kv_cache = (history, ssm)
    buf = working_pages(layers, meta, width, 2, dim_first)
    _, _, (new_conv, new_ssm), _, current, _ = buf[0]
    assert new_conv.stride() == history.stride()
    assert new_ssm.stride() == ssm.stride()
    assert torch.equal(new_ssm[2], ssm[8])
    assert torch.equal(current[2], conv[8, :3])
    new_ssm[2].fill_(3)
    current[2].fill_(7)
    publish(buf, 0)
    assert (ssm[8] == 3).all() and (conv[8, :3] == 7).all()
