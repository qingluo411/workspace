"""Summarize a vLLM torch-profiler trace for GLM-5.3-Flash host overhead.

Usage:
    python hostprof_analyze_20261128.py [trace.json.gz] [--rank 0]

Prints:
  1. per execute_context window: device-job composition (copies vs launches),
     host sync stalls (aten::item / aten::copy_);
  2. aten::item sources (nearest workspace python frame) with counts/stalls;
  3. aten::copy_ sources, split into item-chain (D2H scalar) vs the rest;
  4. top device (dlc_custom) op names per window.

Absolute durations are inflated by the profiler and by DLC_SYN_PROF_CYCLE=1;
use counts and shares, not wall time, for perf conclusions.
"""
import argparse
import glob
import gzip
import json
from collections import Counter

WORKSPACE = "/root/workspace"


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)["traceEvents"]


def frame_of(ev, pymap):
    pid = ev.get("args", {}).get("External id")
    chain = []
    while pid is not None and len(chain) < 60:
        f = pymap.get(pid)
        if not f:
            break
        chain.append(f["name"])
        pid = f.get("args", {}).get("Python parent id")
    for name in chain:
        if name.startswith(WORKSPACE):
            return name.replace(WORKSPACE + "/", "")
    return chain[0] if chain else "?"


def windows(ev):
    return [
        e
        for e in ev
        if e.get("cat") == "user_annotation"
        and "execute_context" in e["name"]
        and e.get("dur", 0) > 1000
    ]


def window_report(ev):
    pymap = {e["args"]["Python id"]: e for e in ev if e.get("cat") == "python_function"}
    cpu = [e for e in ev if e.get("cat") == "cpu_op"]
    dev = [e for e in ev if e.get("cat") == "dlc_custom"]
    for a in windows(ev):
        t0, t1 = a["ts"], a["ts"] + a["dur"]
        dv = [e for e in dev if t0 <= e["ts"] < t1]
        cu = [e for e in cpu if t0 <= e["ts"] < t1]
        c = Counter(e["name"] for e in dv)
        cc = Counter(e["name"] for e in cu)
        item = [e for e in cu if e["name"] == "aten::item"]
        copy = [e for e in cu if e["name"] == "aten::copy_"]
        h2d = sum(c[n] for n in ("aten::copy", "aten::copy_after_async"))
        copies = sum(
            c[n]
            for n in (
                "aten::custom_copy_stride_general",
                "aten::custom_reshape_offset",
                "aten::copy",
            )
        )
        print(f"\n## {a['name']}")
        print(
            f"   dur={a['dur']/1000:8.1f}ms dev_jobs={len(dv)} "
            f"copy_jobs={copies} (h2d={h2d}) launch={c.get('driver.kernel_launch', 0)}"
        )
        print(
            f"   cpu aten::item={len(item)} stall={sum(e['dur'] for e in item)/1000:8.1f}ms | "
            f"aten::copy_={len(copy)} stall={sum(e['dur'] for e in copy)/1000:8.1f}ms"
        )
        # item sources
        cnt, dur = Counter(), Counter()
        for e in item:
            k = frame_of(e, pymap)
            cnt[k] += 1
            dur[k] += e["dur"]
        for k, v in cnt.most_common(6):
            print(f"     item {v:5d} {dur[k]/1000:8.1f}ms {k[:88]}")
        print("   device top:", ", ".join(f"{n}:{v}" for n, v in c.most_common(6)))


def copy_report(ev):
    pymap = {e["args"]["Python id"]: e for e in ev if e.get("cat") == "python_function"}
    copy = [e for e in ev if e.get("cat") == "cpu_op" and e["name"] == "aten::copy_"]
    lsd = sorted(
        (e["ts"], e["ts"] + e["dur"])
        for e in ev
        if e.get("cat") == "cpu_op" and e["name"] == "aten::_local_scalar_dense"
    )
    import bisect

    starts = [r[0] for r in lsd]

    def in_item(e):
        i = bisect.bisect_right(starts, e["ts"]) - 1
        return i >= 0 and e["ts"] <= lsd[i][1]

    n_in = t_in = n_out = t_out = 0
    cnt, dur = Counter(), Counter()
    for e in copy:
        if in_item(e):
            n_in += 1
            t_in += e["dur"]
        else:
            n_out += 1
            t_out += e["dur"]
            k = frame_of(e, pymap)
            cnt[k] += 1
            dur[k] += e["dur"]
    print(
        f"\n## aten::copy_ {len(copy)} total={sum(e['dur'] for e in copy)/1e6:.2f}s "
        f"D2H-scalar={n_in} ({t_in/1e6:.2f}s) other={n_out} ({t_out/1e6:.2f}s)"
    )
    for k, v in cnt.most_common(10):
        print(f"   {v:5d} {dur[k]/1e6:8.3f}s {k[:96]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--rank", type=int, default=0)
    args = ap.parse_args()
    path = args.trace or sorted(
        glob.glob(
            "/root/workspace/log/hostprof_20261128/trace/"
            f"dp0_pp0_tp{args.rank}_dcp0_ep{args.rank}_rank{args.rank}.*.pt.trace.json.gz"
        )
    )[0]
    ev = load(path)
    print(f"trace={path} events={len(ev)}")
    window_report(ev)
    copy_report(ev)


if __name__ == "__main__":
    main()
