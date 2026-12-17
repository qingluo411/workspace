"""Record the actual DLC libraries in the descendants of one serving process."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def snapshot(root, pid, expected=4):
    descendants = {pid}
    tasks = [
        tuple(map(int, row.split()))
        for row in subprocess.check_output(
            ["ps", "-eo", "pid=,ppid="], text=True
        ).splitlines()
    ]
    while True:
        children = {p for p, parent in tasks if parent in descendants} - descendants
        if not children:
            break
        descendants.update(children)
    hashes = {}
    processes = {}
    workers = []
    for child in sorted(descendants):
        proc = Path("/proc") / str(child)
        try:
            name = (proc / "comm").read_text().strip()
            paths = {
                row.split()[-1]
                for row in (proc / "maps").read_text().splitlines()
                if any(
                    key in row
                    for key in (
                        "libtorch_dlc.so",
                        "libc10_dlc.so",
                        "libdlccl.so",
                        "libdlc_runtime.so",
                        "libsynapse_core.so",
                        "libcustom_dlc_perf_lib.so",
                        "libhl-thunk.so",
                        "vllm_cl_C.",
                        "qwen4_hc.so",
                    )
                )
            }
        except FileNotFoundError:
            continue
        if "Worker_TP" in name:
            workers.append(child)
        processes[child] = {"name": name, "libraries": sorted(paths)}
        for path in paths:
            if not os.path.isabs(path):
                raise RuntimeError(f"unresolved object {path}")
            if path not in hashes:
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                hashes[path] = h.hexdigest()
    (root / "runtime.json").write_text(
        json.dumps(
            {"pid": pid, "workers": workers, "processes": processes, "sha256": hashes},
            indent=2,
        )
    )
    (root / "loaded-sha256.txt").write_text(
        "".join(f"{digest}  {path}\n" for path, digest in sorted(hashes.items()))
    )
    assert len(workers) == expected, workers
    for worker in workers:
        libraries = processes[worker]["libraries"]
        assert all(
            any(k in x for x in libraries)
            for k in (
                "libtorch_dlc.so",
                "libdlccl.so",
                "libsynapse_core.so",
                "libcustom_dlc_perf_lib.so",
                "vllm_cl_C.",
            )
        ), libraries
        native = (
            os.getenv("Q_NATIVE_PERF")
            or os.getenv("Q_NATIVE_HC")
            or os.getenv("Q_NATIVE_MOE")
        )
        if native:
            files = ["build/dlc_src/libcustom_dlc_perf_lib.so"]
            if os.getenv("Q_NATIVE_PERF") or os.getenv("Q_NATIVE_HC"):
                files.append("binding/qwen4_hc.so")
            for relative in files:
                expected_path = Path(native).resolve() / relative
                mapped = {
                    Path(x).resolve()
                    for x in libraries
                    if Path(x).name == expected_path.name
                }
                if mapped != {expected_path}:
                    raise RuntimeError((worker, expected_path, mapped))
        if os.getenv("Q_WHEEL"):
            assert any(
                str(Path(os.environ["Q_WHEEL"]).resolve()) in x and "vllm_cl_C." in x
                for x in libraries
            )
    print("verified runtime", workers, len(hashes), flush=True)


if __name__ == "__main__":
    snapshot(Path(sys.argv[1]), int(sys.argv[2]))
