"""Check page contents and QSA group selection, without changing any state."""

import os
from pathlib import Path

import torch


def audit(layer, batch, meta, q, k, v, cache, groups, iq, out, selected):
    from vllm.distributed import get_tensor_model_parallel_rank

    rank = get_tensor_model_parallel_rank()
    if len(batch) != 1 or meta is None:
        return
    row = batch[0]
    end = row.start + row.n
    if row.n == 1 and end > 3970:
        return
    size = cache.size(3)
    table = meta.block_table[0, : (end + size - 1) // size].cpu().long()
    slots = meta.slot_mapping.flatten()[: row.n].cpu().long()
    logical = torch.arange(row.start, end, device="cpu")
    want = table[logical // size] * size + logical % size
    physical = (
        cache.transpose(0, 1)
        .index_select(0, table.to(cache.device))
        .cpu()
        .transpose(1, 3)
        .reshape(-1, 2, 256)[:end]
    )
    new = torch.stack([k.reshape(-1, 256).cpu(), v.reshape(-1, 256).cpu()], 1)
    store = row.state.setdefault("audit", {})
    if row.start == 0:
        store[layer] = new
    else:
        store[layer] = torch.cat([store[layer], new])
    x = store[layer]
    bad = (x != physical).flatten(1).any(1)
    z = q[-1].reshape(-1, 256).float().cpu()
    log = [layer, rank, row.start, end, (want != slots).sum().item(), bad.sum().item()]
    if selected is not None:
        chosen = selected[-1].cpu().long()
        chosen = chosen[chosen >= 0]
        score = (iq[-1].float().cpu() @ groups[0].float().cpu().T).relu().sum(0)
        ids = chosen[:2048:4] // 4
        marked = torch.zeros(len(score), dtype=torch.bool, device="cpu")
        marked[ids] = True
        log.extend(
            [len(chosen), round((score[~marked].max() - score[marked].min()).item(), 5)]
        )
    else:
        chosen = torch.arange(end, device="cpu")
    keys, values = x[chosen].float().unbind(1)
    ref = (z @ keys.T / 16).softmax(1) @ values
    actual = out[-1].view_as(ref).float().cpu()
    log.extend([float((ref - actual).norm() / ref.norm().clamp_min(1.0e-9))])
    target = Path(os.environ["QWEN4_AUDIT"])
    with (target / f"{rank}.txt").open("a") as f:
        print(*log, file=f)
    if rank == 0 and row.n > 1:
        torch.save(
            {
                "query": z,
                "keys": keys,
                "values": values,
                "selected": chosen,
                "expected": ref,
                "actual": actual,
                "positions": logical,
            },
            target / f"{layer}-{end}.pt",
        )
