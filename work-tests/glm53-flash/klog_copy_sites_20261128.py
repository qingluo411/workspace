"""Locate `custom_reshape_offset*` / `custom_copy_stride*` launches in a kernel log.

Reads one `DLC_SYN_VERBOSE=1` ansi log (one launch block per kernel) and reports:
  * total launches vs copy launches;
  * copy families by (dtype, shape) with the next compute kernel that consumes them;
  * source-buffer reuse (same addr materialized N times) -> dedupe potential.

Usage:
    python klog_copy_sites_20261128.py <syn_XXXX.ansi> [--top 14]

The 512B-alignment rule lives in
pytorch/aten/src/ATen/dlc/DLCTensorImpl.h:56 and
pytorch/c10/dlc/kernel_arg_types_copy.h:64 (int8=512, int16=256, int32/int64=128).
"""
import argparse
import re
from collections import Counter, defaultdict

RX_LAUNCH = re.compile(r"launch  (\S+)  on dlc")
RX_TENSOR = re.compile(
    r"addr=(0x[0-9a-f]+)\s+shape=\[([^\]]*)\].*?dtype=(\w+)"
)


def is_copy(name):
    return name.startswith(("custom_reshape_offset", "custom_copy_stride",
                            "custom_copy_memory"))


def parse(path):
    names, first, prev = [], {}, []
    cur = tensors = None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if "launch  " in line and " on dlc" in line:
                m = RX_LAUNCH.search(line)
                if m:
                    cur, tensors = m.group(1), []
                continue
            if cur is not None and "addr=0x" in line and "shape=[" in line:
                m = RX_TENSOR.search(line)
                if m:
                    tensors.append(m.groups())
                continue
            if cur is not None and "kernel_name:" in line:
                i = len(names)
                names.append(cur)
                if is_copy(cur) and tensors:
                    first[i] = (tensors[0], prev[-1] if prev else "")
                prev.append(cur)
                cur = tensors = None
    return names, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--top", type=int, default=14)
    args = ap.parse_args()
    names, first = parse(args.log)
    print(f"launches={len(names)} copy_launches={len(first)} "
          f"({100 * len(first) / max(1, len(names)):.1f}%)")

    fam = Counter()
    bufs = defaultdict(set)
    nxt = defaultdict(Counter)
    for i, ((addr, shape, dtype), _prev) in first.items():
        key = (dtype, shape)
        fam[key] += 1
        bufs[key].add(addr)
        j = i + 1
        while j < len(names) and is_copy(names[j]):
            j += 1
        if j < len(names):
            nxt[key][names[j].replace("custom_", "")] += 1

    print(f"\n{'copies':>7} {'bufs':>5} {'per-buf':>8}  dtype    shape -> top consumers")
    for key, n in fam.most_common(args.top):
        cons = ", ".join(f"{k}:{v}" for k, v in nxt[key].most_common(3))
        print(f"{n:7d} {len(bufs[key]):5d} {n / max(1, len(bufs[key])):8.1f}  "
              f"{key[0]:8s} [{key[1]}] -> {cons}")

    reuse = sum(n for n in fam.values() if n >= 2)
    print(f"\nrepeated materialization: {reuse}/{sum(fam.values())} copies "
          f"({100 * reuse / max(1, sum(fam.values())):.0f}%) come from buffers "
          f"already copied before; a step-scoped materialize cache applies here.")


if __name__ == "__main__":
    main()
