"""Phase-split kernel-log reports in helper/tool.py's native block format.

Phases:
  prefill : forwards containing custom_mhc_pre_prefill / custom_dlc_kda_chunk_prefill
  decode  : steady decode iterations (target verify + its drafter forwards)
  all     : everything except the weight-load preamble

Each output keeps tool.py's per-kernel block: n / cycles(share%) / ops /
GFLOPS / BAND / t_avg / crt_avg / t / crt plus the DLCTensor/Scalar
descriptors (shape/stride/offset/dtype), aggregated per (kernel, shape).

Usage:
  python3 klog_phase_report_20261128.py <log.ansi> <out_dir> <tag> [--min-decode-round N]
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

TOOL = "/root/workspace/helper/tool.py"
BOUNDARY = "custom_embedding_dense"
PREFILL_MARKS = ("custom_mhc_pre_prefill", "custom_dlc_kda_chunk_prefill", "custom_kda_causal_conv_prefill")
VERIFY = "custom_dlc_kda_recurrent_decode"
SYNC = "custom_sync_all_machine"


def load_tool():
    spec = importlib.util.spec_from_file_location("klog_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_phase(tool, metrics, out, tag, phase, extra):
    diag = tool.diagnostics_for_metrics(metrics)
    text = tool.format_report(
        metrics, diag, None,
        metadata=[f"phase={phase}", f"tag={tag}",
                  f"excluded={SYNC} (profiling-only DLCCL sync)", *extra],
    )
    out.write_text(text)
    total = sum(m.cycles for m in metrics)
    print(f"  {phase:<8} events={len(metrics):>6} cycles={total:>14} "
          f"t={total/tool.FREQUENCY_MHZ/1000:>10.2f}ms -> {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ansi")
    ap.add_argument("out_dir")
    ap.add_argument("tag")
    ap.add_argument("--min-decode-round", type=int, default=1)
    ap.add_argument("--all-prefill-as-request", action="store_true",
                    help="slices without the startup warmup: treat every prefill round as request prefill")
    args = ap.parse_args()

    tool = load_tool()
    metrics, _ = tool.get_kernel_launches(pathlib.Path(args.ansi))
    # profiling-only DLCCL sync kernel: keep it out of every phase share
    metrics = [m for m in metrics if m.name != SYNC]
    rounds = tool.split_forward_rounds(metrics, BOUNDARY)

    prefill, mixed, decode, allm = [], [], [], []
    other_rounds = 0
    cat = {"warmup_prefill": [0, 0], "pure_prefill": [0, 0], "mixed": [0, 0],
           "pure_decode": [0, 0], "other": [0, 0]}
    seen_verify = False

    def add_cat(name, metrics):
        cat[name][0] += len(metrics)
        cat[name][1] += sum(m.cycles for m in metrics)

    i = 0
    while i < len(rounds):
        r = rounds[i]
        i += 1
        if r.number == 0:
            continue
        names = {m.name for m in r.metrics}
        allm.extend(r.metrics)
        if VERIFY in names and (names & set(PREFILL_MARKS)):
            # spec rows batched with another request's chunk prefill
            mixed.extend(r.metrics)
            add_cat("mixed", r.metrics)
            continue
        if VERIFY in names:
            seen_verify = True
            it = list(r.metrics)
            ok = True
            for _ in range(3):
                if i >= len(rounds):
                    ok = False
                    break
                nxt = rounds[i]
                nn = {m.name for m in nxt.metrics}
                if VERIFY in nn or (nn & set(PREFILL_MARKS)):
                    ok = False
                    break
                it.extend(nxt.metrics)
                i += 1
            if ok and r.number >= args.min_decode_round:
                decode.extend(it)
                add_cat("pure_decode", it)
            else:
                other_rounds += 1
                add_cat("other", it)
            continue
        if names & set(PREFILL_MARKS):
            if not seen_verify and not args.all_prefill_as_request:
                # before the first verify round: server dummy/warmup prefill
                add_cat("warmup_prefill", r.metrics)
            else:
                prefill.extend(r.metrics)
                add_cat("pure_prefill", r.metrics)
            continue
        other_rounds += 1
        add_cat("other", r.metrics)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{args.tag}: rounds={len(rounds)}")
    write_phase(tool, prefill, out_dir / f"{args.tag}_prefill_agg.txt", args.tag, "prefill",
                [f"rounds={len([r for r in rounds if r.number])}"])
    write_phase(tool, decode, out_dir / f"{args.tag}_decode_agg.txt", args.tag, "decode",
                [f"min_decode_round={args.min_decode_round}",
                 "iteration = 1 target verify + its drafter forwards"])
    print(f"  other/capture rounds skipped: {other_rounds}")
    for k, (ev, cy) in cat.items():
        print(f"  {k:<13} events={ev:>7} t={cy/tool.FREQUENCY_MHZ/1000:>9.1f}ms")
    write_phase(tool, mixed, out_dir / f"{args.tag}_mixed_agg.txt", args.tag, "mixed",
                ["spec rows batched with another request's chunk prefill"])
    write_phase(tool, allm, out_dir / f"{args.tag}_all_no_preamble_agg.txt", args.tag, "all",
                ["preamble (weight load) excluded"])


if __name__ == "__main__":
    main()
