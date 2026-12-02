#!/usr/bin/env python3
"""Compare per-target-step kernel cost between MTP and no-MTP kernel logs.

Input: the `comparison.csv` produced by
`helper/tool.py <ansi> --split-forward --summary-top N`.

MTP splits one target step into several `custom_embedding_dense` forwards
(target verify / draft head / draft staging).  This script groups rounds by the
large target-verify forward (events >= --target-events) so MTP and no-MTP are
compared per target step, not per forward.
"""

import argparse
import collections
import csv
import os


def load(path):
    rounds = collections.defaultdict(
        lambda: {"events": 0, "ms": 0.0, "kernels": collections.Counter(),
                 "counts": collections.Counter()}
    )
    with open(path) as f:
        for row in csv.DictReader(f):
            rn = int(row["round"])
            d = rounds[rn]
            d["events"] = int(row["events"])
            d["ms"] = float(row["total_time_ms"])
            d["kernels"][row["kernel"]] += float(row["time_ms"])
            d["counts"][row["kernel"]] += int(row["count"])
    return rounds


def group_mtp(rounds, start, target_events):
    groups, cur = [], None
    for r in sorted(x for x in rounds if x >= start):
        if rounds[r]["events"] >= target_events:
            if cur:
                groups.append(cur)
            cur = [r]
        elif cur:
            cur.append(r)
    if cur:
        groups.append(cur)
    groups = [g for g in groups if sum(rounds[x]["events"] for x in g) > target_events]
    # Drop the last step if its final forward was cut off by the log window.
    return [g for g in groups if rounds[g[-1]]["events"] >= 500]


def aggregate(rounds, groups, grouped):
    ms = 0.0
    kernels = collections.Counter()
    counts = collections.Counter()
    for g in groups:
        for r in (g if grouped else [g]):
            d = rounds[r]
            ms += d["ms"]
            kernels.update(d["kernels"])
            counts.update(d["counts"])
    return ms, kernels, counts


def family(name):
    for f in (
        "allreduce", "fused_moe_w4a16", "fused_moe_bf16", "mhc_pre", "mhc_post",
        "kda_recurrent", "kda_causal_conv", "sparse_attention", "kpool_select_topk",
        "mm_ah_8_rhsT", "matmul_t_pingpong", "matmul_bf16_rhsT", "matmul_st_8",
        "reshape_offset", "index_tensor_out", "convert_element_type", "slice_16bit",
        "permute", "copy_memory", "gather_tensor", "compute_slot_mapping",
        "foreach_add", "argmax", "concat_and_cache_mla", "silu_and_mul",
        "rmsnorm", "FusedRMSNorm", "FusedAddRMSNorm", "bmm", "allgather",
        "embedding",
    ):
        if f in name:
            return f
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtp-dir", required=True)
    ap.add_argument("--nomtp-dir", required=True)
    ap.add_argument("--mtp-start", type=int, default=15)
    ap.add_argument("--nomtp-start", type=int, default=6)
    ap.add_argument("--target-events", type=int, default=1200)
    ap.add_argument("--tokens", type=int, default=128)
    args = ap.parse_args()

    mtp = load(os.path.join(args.mtp_dir, "comparison.csv"))
    nom = load(os.path.join(args.nomtp_dir, "comparison.csv"))
    mtp_groups = group_mtp(mtp, args.mtp_start, args.target_events)

    nom_rounds = [r for r in sorted(nom) if r >= args.nomtp_start]
    # no-MTP decode rounds are ~2079 events; drop a truncated tail round.
    nom_rounds = [r for r in nom_rounds if nom[r]["events"] >= 2000]

    m_ms, m_k, m_c = aggregate(mtp, mtp_groups, True)
    n_ms, n_k, n_c = aggregate(nom, nom_rounds, False)
    nm, nn = len(mtp_groups), len(nom_rounds)
    print(f"MTP:   {nm} target steps, {len(mtp) - 1} output rounds, "
          f"{m_ms/nm:.2f} ms/step, {args.tokens/nm:.2f} tok/step, "
          f"{m_ms/args.tokens:.2f} ms/token")
    print(f"noMTP: {nn} steps, {n_ms/nn:.2f} ms/step, "
          f"{n_ms/nn:.2f} ms/token (1 token/step)")
    print(f"delta: {m_ms/nm - n_ms/nn:+.2f} ms/step "
          f"({(m_ms/nm)/(n_ms/nn):.2f}x)")

    print("\nMTP phase breakdown:")
    for i, name in enumerate(("target verify", "draft head", "draft staging")):
        vals = [mtp[g[i]]["ms"] for g in mtp_groups if len(g) > i]
        print(f"  {name:14s} {sum(vals)/len(vals):6.2f} ms/step "
              f"(rounds with {len(vals)} samples)")

    mf = collections.Counter()
    nf = collections.Counter()
    mfc = collections.Counter()
    nfc = collections.Counter()
    for k, v in m_k.items():
        mf[family(k)] += v
    for k, v in n_k.items():
        nf[family(k)] += v
    for k, v in m_c.items():
        mfc[family(k)] += v
    for k, v in n_c.items():
        nfc[family(k)] += v
    rows = sorted(
        (mf[f] / nm - nf[f] / nn, f, mf[f] / nm, nf[f] / nn,
         mfc[f] / nm, nfc[f] / nn)
        for f in set(mf) | set(nf)
    )[::-1]
    print("\n%-30s %10s %10s %10s %9s %9s" %
          ("family", "MTP/step", "noMTP/step", "delta", "MTPcnt", "noMTPcnt"))
    for delta, f, a, b, ca, cb in rows:
        print("%-30s %10.3f %10.3f %+10.3f %9.1f %9.1f" %
              (f[:30], a, b, delta, ca, cb))
    print("\nsum delta: %+.2f ms/step" % sum(r[0] for r in rows))


if __name__ == "__main__":
    main()
