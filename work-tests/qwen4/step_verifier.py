# SPDX-License-Identifier: Apache-2.0
"""Experimental V1 verifier. Use normal one-token target calls on a uniform batch."""

import os
from dataclasses import replace

import torch


def plan_rows(rows, step):
    result = []
    for i, (req, a, b, start, ids, plan) in enumerate(rows):
        history = min(2, start)
        if not (0 <= step < b - a and len(ids) == history + b - a and plan is None):
            raise ValueError("invalid Qwen4 verification history")
        end = history + step + 1
        result.append((req, i, i + 1, start + step, ids[max(0, end - 3) : end], None))
    return result


def working_pages(layers, metadata, width, batch, dim_first):
    """Gather only previously committed history. Never read rejected state columns."""
    cache = {}
    for layer in layers:
        if not hasattr(layer, "linear_attn"):
            continue
        gdn = layer.linear_attn
        m = metadata[gdn.prefix]
        if m.num_spec_decodes != batch or m.num_prefills or m.num_decodes:
            return None
        if id(m) not in cache:
            pages = m.spec_state_indices_tensor[:batch].cpu().long().tolist()
            accepted = m.num_accepted_tokens[:batch].cpu().long().tolist()
            live = [p for row in pages for p in row[:width]]
            if (
                len(pages) != batch
                or len(accepted) != batch
                or len(set(live)) != batch * width
                or min(live) < 0
                or any(
                    not 1 <= n <= len(row)
                    for n, row in zip(accepted, pages, strict=True)
                )
            ):
                raise ValueError("invalid speculative state columns")
            cache[id(m)] = (pages, accepted)
    buffers = []
    for layer in layers:
        if not hasattr(layer, "linear_attn"):
            continue
        gdn = layer.linear_attn
        pages, accepted = cache[id(metadata[gdn.prefix])]
        original = gdn.kv_cache
        conv, ssm = original
        history = conv.transpose(1, 2) if dim_first else conv
        if os.getenv("Q_MTP_STEP_PITCH") == "1":
            current = torch.empty_strided(
                (batch + 1, 3, history.shape[-1]),
                history.stride(),
                device=history.device,
                dtype=history.dtype,
            ).zero_()
            state = torch.empty_strided(
                (batch + 1, *ssm.shape[1:]),
                ssm.stride(),
                device=ssm.device,
                dtype=ssm.dtype,
            ).zero_()
        else:
            current = history.new_zeros((batch + 1, 3, history.shape[-1]))
            state = ssm.new_zeros((batch + 1, *ssm.shape[1:]))
        for i, (row, count) in enumerate(zip(pages, accepted, strict=True), start=1):
            col = count - 1
            if (
                not 0 <= row[0] < len(history)
                or not 0 <= row[col] < len(ssm)
                or max(row[:width]) >= len(ssm)
                or max(width + 2, col + 3) > history.size(1)
            ):
                raise ValueError("GDN verifier page is out of bounds")
            current[i].copy_(history[row[0], col : col + 3])
            state[i].copy_(ssm[row[col]])
        view = current.transpose(1, 2) if dim_first else current
        buffers.append((gdn, original, (view, state), history, current, pages))
    return buffers


def publish(buffers, step):
    for _, (_, ssm), (_, state), history, current, pages in buffers:
        for i, row in enumerate(pages, start=1):
            if step == 0:
                history[row[0], :3].copy_(current[i])
            else:
                history[row[0], step + 2].copy_(current[i, -1])
            ssm[row[step]].copy_(state[i])


def run_column(model, ids, positions, step_rows):
    if len(step_rows) <= 1 or os.getenv("Q_MTP_STEP_SERIAL") != "1":
        return model(ids, positions, segments=step_rows)
    from .batch import single_request

    feedback = []

    def target(*args, **kwargs):
        out = model(*args, **kwargs)
        feedback.append(model.feedback)
        return out

    out = single_request(target, ids, positions, step_rows)
    model.feedback = torch.cat(feedback)
    return out


def verify(model, ids, positions, rows):
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    width = rows[0][2] - rows[0][1]
    batch = len(rows)
    if not 2 <= width <= model.depth + 1 or any(
        (not r[3] or r[1] != i * width or r[2] != (i + 1) * width or r[5] is not None)
        for i, r in enumerate(rows)
    ):
        return None
    ctx = get_forward_context()
    meta, slots, index = ctx.attn_metadata, ctx.slot_mapping, ctx.moe_layer_index
    if not meta:
        return None
    buffers = working_pages(model.layers, meta, width, batch, is_conv_state_dim_first())
    if not buffers:
        return None
    bounds = torch.arange(batch + 1, dtype=torch.int32, device="cpu").to(ids.device)
    compact = GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=batch,
        num_decode_tokens=batch,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=batch,
        non_spec_query_start_loc=bounds,
        non_spec_state_indices_tensor=bounds[1:].clone(),
    )
    hidden = []
    feedback = []
    try:
        for gdn, _, temp, *_ in buffers:
            gdn.kv_cache = temp
        for j in range(width):

            def column(t, step=j):
                if t is None:
                    return None
                return torch.cat(
                    [t[..., r[1] + step : r[1] + step + 1] for r in rows], -1
                ).clone()

            step_rows = plan_rows(rows, j)
            lengths = [r[3] + 1 for r in step_rows]
            seq = torch.tensor(lengths, dtype=torch.int32, device="cpu").to(ids.device)
            unique = {}
            for m in meta.values():
                if id(m) in unique:
                    continue
                if isinstance(m, GDNAttentionMetadata):
                    unique[id(m)] = compact
                else:
                    unique[id(m)] = replace(
                        m,
                        num_actual_tokens=batch,
                        max_query_len=1,
                        query_start_loc=bounds,
                        sdpa_start_loc=bounds,
                        seq_lens=seq,
                        max_seq_len=max(lengths),
                        slot_mapping=column(m.slot_mapping),
                        sdpa_attn_masks=None,
                    )
            ctx.moe_layer_index = index
            ctx.attn_metadata = {name: unique[id(m)] for name, m in meta.items()}
            ctx.slot_mapping = {name: column(s) for name, s in slots.items()}
            hidden.append(run_column(model, column(ids), column(positions), step_rows))
            feedback.append(model.feedback)
            publish(buffers, j)
    except Exception:
        ctx.moe_layer_index = index
        raise
    finally:
        ctx.attn_metadata, ctx.slot_mapping = meta, slots
        for gdn, original, *_ in buffers:
            gdn.kv_cache = original
    model.feedback = torch.stack(feedback, 1).flatten(0, 1)
    if not getattr(model, "_verified_step", False):
        print("Qwen4 sequential MTP verification", batch, width, flush=True)
        model._verified_step = True
    return torch.stack(hidden, 1).flatten(0, 1)
