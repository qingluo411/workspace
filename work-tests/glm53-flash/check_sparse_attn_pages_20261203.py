"""Targeted sparse_attention_kv_cache correctness probe (kv-cache page counting).

CPU reference vs torch.dlc_sparse_attention_kv_cache for index patterns that
stress the page-count/negative-index paths: all-invalid rows, first/last block
invalid, topk>PAGESIZE (2176 -> spans 2 pages), pools around the 262144 and
1048576 KV-cache bucket boundaries.
"""
import argparse
import itertools
import random

import torch
import torch.dlc  # noqa: F401  (registers the dlc device/ops)


def cpu_ref(q, kv_cache, topk_indices, scale, kv_lora_rank, return_lse):
    num_tokens, num_heads, head_dim = q.shape
    ql = q[..., :kv_lora_rank]
    qp = q[..., kv_lora_rank:]
    valid = topk_indices >= 0
    idx = topk_indices.clamp(min=0)
    gathered = kv_cache.view(-1, kv_cache.shape[-1])[idx.long()]
    kc = gathered[..., :kv_lora_rank]
    kp = gathered[..., kv_lora_rank:]
    scores = (torch.einsum("bnh,bkh->bnk", ql.float(), kc.float())
              + torch.einsum("bnr,bkr->bnk", qp.float(), kp.float())) * scale
    scores = scores.masked_fill(~valid.unsqueeze(1).expand(-1, num_heads, -1), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1) if return_lse else None
    w = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    out = torch.einsum("bnk,bkl->bnl", w, kc.float())
    return out, (lse if lse is not None else torch.empty(0))


def make_indices(case, num_tokens, topk, total, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, total, (num_tokens, topk), dtype=torch.int32, generator=g)
    if case == "random":
        pass
    elif case == "all_invalid":
        idx.fill_(-1)
    elif case == "skip_first_block":
        idx[:, :256] = -1
    elif case == "skip_last_block":
        idx[:, -256:] = -1
    elif case == "half_invalid":
        idx[:, topk // 2:] = -1
    else:
        raise ValueError(case)
    return idx


def run_case(num_tokens, heads, total, topk, head_dim, rank, case, seed):
    torch.manual_seed(seed)
    q = (torch.rand(num_tokens, heads, head_dim) * 2 - 1).to(torch.bfloat16)
    kv = (torch.rand(total, head_dim) * 2 - 1).to(torch.bfloat16)
    idx = make_indices(case, num_tokens, topk, total, seed)
    scale = 0.0625
    ref, ref_lse = cpu_ref(q, kv, idx, scale, rank, True)
    qd, kvd, idxd = q.to("dlc"), kv.to("dlc"), idx.to("dlc")
    for lse in (False, True):
        out, lse_out = torch.dlc_sparse_attention_kv_cache(
            qd, kvd, idxd, scale, rank, lse, True)
        od = out.float().cpu()
        diff = (od - ref).abs()
        denom = ref.abs().clamp(min=1e-3)
        rel = (diff / denom).max().item()
        ok = torch.isfinite(od).all().item() and (diff.max().item() <= 0.05 or rel <= 0.05)
        msg = (f"tokens={num_tokens} h={heads} total={total} topk={topk} hd={head_dim} "
               f"case={case} lse={lse}: maxabs={diff.max().item():.5f} maxrel={rel:.4f} "
               f"{'PASS' if ok else 'FAIL'}")
        print(msg, flush=True)
        if not ok:
            print("  ref[0,:4]", ref[0, :4, :4].tolist(), flush=True)
            print("  got[0,:4]", od[0, :4, :4].tolist(), flush=True)
        if lse and lse_out.numel():
            ld = (lse_out.float().cpu() - ref_lse).abs().max().item()
            print(f"  lse maxabs={ld:.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    cases = ["random", "all_invalid", "skip_first_block", "skip_last_block", "half_invalid"]
    plan = [
        # (num_tokens, heads, total, topk, head_dim, rank)
        (4, 16, 66048, 2048, 576, 512),
        (4, 16, 66048, 2176, 512, 512),      # topk > PAGESIZE(2048) -> 2 pages
        (4, 32, 263144, 2048, 576, 512),     # >262144 bucket
        (4, 32, 263144, 2176, 512, 512),     # >262144 + 2 pages
        (4, 32, 2097152, 256, 512, 512),     # 2M pool, nope
        (2, 16, 1048576, 2048, 576, 512),
    ]
    if args.quick:
        plan = plan[:2]
    for (nt, h, total, topk, hd, rank), case in itertools.product(plan, cases):
        run_case(nt, h, total, topk, hd, rank, case, seed=1234)


if __name__ == "__main__":
    main()
