"""Single-device copy benchmark. See README.md for the scope of verification."""

import argparse
import os
from statistics import median
from time import perf_counter_ns

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="dlc:0", help="dlc:N or cuda:N")
    parser.add_argument("--size-mib", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    kind, _, index = args.device.partition(":")
    if kind not in ("dlc", "cuda") or not index.isdecimal():
        parser.error("--device must be dlc:N or cuda:N")
    if min(args.iterations, args.size_mib, args.repeats) < 1 or args.warmup < 0:
        parser.error("size, iterations and repeats must be positive, warmup >= 0")
    if kind == "dlc":
        if os.getenv("DLC_SYN_USE_SIM", "0") != "0":
            parser.error("HBM measurements require real hardware (DLC_SYN_USE_SIM=0)")
        # Apply before importing torch. Some test builds select a channel on first use.
        os.environ.update(
            DLC_SKIP_VERSION_CHECK="0",
            DLC_SYN_SKIP_LAUNCH="0",
            DLC_TORCH_COPY_CHANNEL="default",
            DLC_TORCH_USE_CPU_COPY="0",
            CLTECH_TIMING_LOG="0",
        )

    import torch

    runtime = getattr(torch, kind, None)
    if (
        runtime is None
        or not runtime.is_available()
        or int(index) >= runtime.device_count()
    ):
        parser.error(f"{args.device} is unavailable")
    runtime.set_device(int(index))
    print(
        f"torch={torch.__version__} git={torch.version.git_version} {vars(args)}",
        flush=True,
    )

    nbytes = args.size_mib << 20
    host = np.random.default_rng(args.seed).integers(0, 255, nbytes, dtype=np.uint8)
    # 255 never appears in host. Reset the destination after warmup and before each batch.
    sentinel = torch.from_numpy(np.full_like(host, 255))
    src = torch.from_numpy(host).to(args.device)
    dst = torch.empty_like(src)

    def run(iterations):
        for _ in range(iterations):
            dst.copy_(src)
        runtime.synchronize()

    run(args.warmup)

    rates = []
    for trial in range(1, args.repeats + 1):
        dst.copy_(sentinel)
        runtime.synchronize()
        print(f"TIMED_BEGIN {trial}", flush=True)
        start = perf_counter_ns()
        run(args.iterations)
        elapsed_ns = perf_counter_ns() - start
        print(f"TIMED_END {trial}", flush=True)
        result = dst.cpu().numpy()
        # Compare in chunks to limit temporary host memory use.
        step = 16 << 20
        for i in range(0, nbytes, step):
            if not np.array_equal(result[i : i + step], host[i : i + step]):
                raise RuntimeError(
                    f"round {trial} mismatch in chunk starting at byte {i}"
                )
        del result
        payload = nbytes * args.iterations / elapsed_ns  # B/ns = decimal GB/s
        rates.append(payload)
        print(
            f"round={trial} full_compare=PASS seconds={elapsed_ns / 1e9:.6f} "
            f"payload_GB/s={payload:.3f} read_write_GB/s={2 * payload:.3f}",
            flush=True,
        )
    print(
        f"median payload_GB/s={median(rates):.3f} read_write_GB/s={2 * median(rates):.3f} "
        f"read_write_range_GB/s=[{2 * min(rates):.3f}, {2 * max(rates):.3f}]"
    )


if __name__ == "__main__":
    main()
