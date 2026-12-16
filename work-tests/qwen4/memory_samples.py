"""Read TYD HBM use from sysfs while this exact server process is alive."""

import argparse
import csv
import re
import time
from pathlib import Path


def identity(pid):
    try:
        info = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    except FileNotFoundError:
        return None
    return None if info[0] == "Z" else info[19]


def sample(root, pid, interval, hours):
    start = identity(pid)
    if not start or interval <= 0 or hours <= 0:
        raise ValueError("Need a live PID and positive timing parameters")
    cards = list(map(int, (root / "devices").read_text().strip().split(",")))
    sources = [
        Path(f"/sys/devices/virtual/chipltech/cltech{c}/mem_pool_free") for c in cards
    ]
    deadline = time.monotonic() + 3600 * hours
    with (root / "hbm-samples.csv").open("x") as out:
        writer = csv.writer(out)
        writer.writerow(["unix_s", "perf_s", *(f"tyd{c}_used_mb" for c in cards)])
        while identity(pid) == start:
            if time.monotonic() >= deadline:
                raise TimeoutError("HBM recorder deadline reached while server running")
            values = [
                float(re.search(r"used mem:([\d.]+)MB", p.read_text())[1])
                for p in sources
            ]
            writer.writerow([time.time(), time.perf_counter(), *values])
            out.flush()
            time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("pid", type=int)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--hours", type=float, default=12)
    args = parser.parse_args()
    sample(args.run, args.pid, args.interval, args.hours)
