"""Collect bounded, post-warmup Qwen4 kernel logs from the extracted team CI site.

Run from the CI directory with the same perf arguments as ci.py. The client
uses two batches of identical prompts per concurrency, with a separate warmup.
The service, graph activation checks, worker map checks and shutdown are CI's.
Use the unmodified ci.py separately for SSE timings.
"""

import argparse
import json
import sys
from pathlib import Path

from framework_matrix import request


def main():
    sys.path.insert(0, str(Path.cwd()))
    import ci
    import perf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=["perf"])
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode", choices=["fast", "mtp1", "mtp2", "mtp3"], required=True
    )
    parser.add_argument("--c", type=int, choices=[1, 2, 4], required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--framework", action="append", choices=ci.FRAMEWORK, default=[]
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.set_defaults(
        serve_only=False,
        async_input_readback=False,
        sparse_buckets=None,
        fuse=None,
        trace_fusion=False,
        single_readback=False,
        prepack_ple_conv=False,
    )
    args = parser.parse_args()
    root = args.output.resolve()
    logs = root.with_name(root.name + "-kernel")
    if not args.dry_run:
        logs.mkdir(mode=0o700, parents=True, exist_ok=False)
    make_job = ci.make_job

    def profiled_job(*params):
        cmd, env, manifest = make_job(*params)
        flags = {
            "DLC_SYN_LOG_DIR": str(logs),
            "DLC_SYN_DEBUG": "1",
            "DLC_SYN_VERBOSE": "0",
            "DLC_SYN_PROF_CYCLE": "1",
            "DLCCL_SYNC_ALL_MACHINE": "1",
            "QWEN4_GRAPH_STATS": "1",
        }
        env.update(flags)
        manifest["flags"].update(flags)
        manifest["profile"] = {
            "warmup": 16,
            "repeats": 2,
            "output": 72,
            "ids": perf.IDS,
        }
        return cmd, env, manifest

    def run(folder, url, model, c, depth):
        workers = json.loads((folder / "workers.json").read_text())
        paths = {p: logs / f"syn_{p}.ansi" for p in workers["pids"]}

        def offsets():
            return {p: path.stat().st_size for p, path in paths.items()}

        with (folder / "requests.jsonl").open("x") as out:
            for rep, length in enumerate((16, 72, 72), start=-1):
                before = offsets()
                data = request(url, model, [perf.IDS] * c, length)
                row = dict(rep=rep, before=before, after=offsets(), **data)
                print(json.dumps(row), file=out, flush=True)
                if any(
                    "!!!!!" in r["text"].replace("！", "!") for r in data["outputs"]
                ):
                    raise ValueError("abnormal output")
                print("profile", rep, c, length, flush=True)
        return {"kernel_log": str(logs), "steps": 72, "repeats": 2, "warmup": 16}

    ci.make_job = profiled_job
    perf.run = run
    ci.execute(args)


if __name__ == "__main__":
    main()
