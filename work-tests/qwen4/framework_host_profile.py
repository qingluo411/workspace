"""Worker-local Qwen4 host traces for an isolated vllm-cl test overlay.

Run ``python framework_host_profile.py stage CI_ROOT NEW_ROOT`` once, then
use framework_probes.py from NEW_ROOT. Run ``python framework_host_profile.py
analyze NEW_ROOT/host`` after service shutdown. This copies the selected site,
instruments that copy only, and never forces a device sync. Host spans include
any device waits already performed by the original implementation.
"""

import itertools
import json
import os
import shutil
from collections import defaultdict
from functools import wraps
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def install(runner):
    folder = os.getenv("QWEN4_HOST_TRACE_DIR")
    if not folder:
        return
    initialized = False
    events = []
    seq = 0

    def wrap(owner, name, label=None):
        original = getattr(owner, name)

        @wraps(original)
        def timed(*args, **kwargs):
            start = perf_counter_ns()
            out = original(*args, **kwargs)
            tag = label or name
            if tag == "readback" and out is None:
                tag = "readback.fallback"
            events.append((tag, start, perf_counter_ns()))
            return out

        setattr(owner, name, timed)

    def setup():
        from vllm_cl.qwen4 import graph, proposal_graph, proposer, readback
        from vllm_cl.qwen4.sparse_replay import SparseReplay

        for name in (
            "_prepare_inputs",
            "_build_attention_metadata",
            "_preprocess",
            "_update_states_after_model_execute",
            "_bookkeeping_sync",
            "propose_draft_token_ids",
            "_copy_draft_token_ids_to_cpu",
        ):
            wrap(runner, name)
        wrap(graph, "dispatch", "target")
        wrap(graph.DecodeBuffers, "prepare", "target.prepare")
        wrap(graph.DecodeBuffers, "commit", "target.commit")
        wrap(SparseReplay, "prepare", "sparse.prepare")
        wrap(proposer, "compact_draft")
        wrap(proposer, "compact_verification")
        wrap(proposer.Qwen4Proposer, "propose", "proposer")
        wrap(proposal_graph, "propose", "proposal.graph")
        wrap(proposal_graph.ProposalBuffers, "stage", "proposal.stage")
        wrap(proposal_graph, "commit_dense", "proposal.commit")
        wrap(readback, "readback")

    original_execute = runner.execute_model
    original_sample = runner.sample_tokens

    @wraps(original_execute)
    def execute(self, scheduler_output, *args, **kw):
        nonlocal seq, initialized
        if not initialized:
            setup()
            initialized = True
        seq += 1
        events.clear()
        start = perf_counter_ns()
        out = original_execute(self, scheduler_output, *args, **kw)
        events.append(("execute", start, perf_counter_ns()))
        return out

    @wraps(original_sample)
    def sample(self, *args, **kw):
        start = perf_counter_ns()
        out = original_sample(self, *args, **kw)
        events.append(("sample", start, perf_counter_ns()))
        n = self.input_batch.num_reqs
        row = {
            "step": seq,
            "batch": n,
            "events": events,
            "counts": self.input_batch.num_accepted_tokens_cpu_tensor[:n].tolist()
            if getattr(self, "_qwen4_readback_reported", False)
            and not self.use_async_scheduling
            and any(x[0] == "readback" for x in events)
            else None,
        }
        with (Path(folder) / f"host-{os.getpid()}.jsonl").open("a") as file:
            print(json.dumps(row), file=file)
        return out

    runner.execute_model = execute
    runner.sample_tokens = sample


def stage(source, output):
    """Prepare an isolated worker overlay without changing a release wheel."""
    source, output = source.resolve(), output.resolve()
    if output.is_relative_to(source) or not (source / "ci.py").is_file():
        raise ValueError("use the extracted CI root and a separate new directory")
    output.mkdir()
    (output / "host").mkdir()
    for name in ("ci", "gpqa", "perf", "materials", "serve", "chat_parser"):
        shutil.copy2(source / f"{name}.py", output)
    (output / "pytorch").symlink_to((source / "pytorch").resolve())
    build = output / "build"
    build.mkdir()
    for name in ("kernels", "model.json", "lane", "diamond.csv", "revisions", "wheels"):
        (build / name).symlink_to((source / "build" / name).resolve(strict=True))
    site = build / "site"
    shutil.copytree(
        source / "build/site", site, ignore=shutil.ignore_patterns("__pycache__")
    )
    plugin = site / "vllm_cl"
    shutil.copy2(__file__, plugin / "_host_profile.py")
    with (plugin / "worker/dlc_model_runner.py").open("a") as runner:
        runner.write(
            "\nfrom vllm_cl import _host_profile\n"
            f"os.environ['QWEN4_HOST_TRACE_DIR'] = {str(output / 'host')!r}\n"
            "_host_profile.install(DLCModelRunner)\n"
        )
    (output / "host/source.txt").write_text(str(source) + "\n")


def exclusive_ns(events):
    """Count each time interval once on a serial worker's host thread."""
    boundaries = sorted({stamp for _, a, b in events for stamp in (a, b)})
    totals = defaultdict(int)
    for left, right in itertools.pairwise(boundaries):
        active = [(b - a, name) for name, a, b in events if a <= left and b >= right]
        label = min(active)[1] if active else "between_execute_and_sample"
        totals[label] += right - left
    return totals


def analyze(folder):
    timeline = []
    result = {}
    for path in sorted(folder.glob("host-*.jsonl")):
        pid = int(path.stem.split("-")[1])
        grouped = defaultdict(lambda: defaultdict(list))
        counts = defaultdict(lambda: defaultdict(int))
        exclusive = defaultdict(lambda: defaultdict(int))
        last = None
        for line in path.read_text().splitlines():
            row = json.loads(line)
            events = row["events"]
            tags = {item[0] for item in events}
            kind = (
                "sparse"
                if "sparse.prepare" in tags
                else "dense"
                if "target.prepare" in tags
                else "other"
            )
            group = f"{kind}-c{row['batch']}"
            for label, begin, end in events:
                timeline.append(
                    {
                        "name": label,
                        "cat": group,
                        "ph": "X",
                        "pid": pid,
                        "tid": 0,
                        "ts": begin / 1000,
                        "dur": (end - begin) / 1000,
                        "args": {"step": row["step"]},
                    }
                )
                grouped[group][label].append((end - begin) / 1e6)
            start = next(a for name, a, _ in events if name == "execute")
            finish = next(b for name, _, b in events if name == "sample")
            spans = exclusive_ns(events)
            if sum(spans.values()) != finish - start:
                raise ValueError(f"events outside step {row['step']} for {pid}")
            for label, duration in spans.items():
                exclusive[group][label] += duration
            grouped[group]["step"].append((finish - start) / 1e6)
            if last is not None and last[0] == group and last[1] + 1 == row["step"]:
                grouped[group]["between_steps"].append((start - last[2]) / 1e6)
            last = group, row["step"], finish
            for value in row["counts"] or []:
                counts[group][value] += 1
        result[pid] = {
            g: {
                "accepted_including_bonus": counts[g],
                "exclusive_ms_per_step": {
                    label: ns / 1e6 / len(v["step"])
                    for label, ns in exclusive[g].items()
                },
                "timings_ms": {
                    key: {"n": len(d), "median": median(d)} for key, d in v.items()
                },
            }
            for g, v in grouped.items()
        }
    if len(result) != 4:
        raise ValueError(f"expected four worker traces, saw {list(result)}")
    (folder / "host.chrome.json").write_text(json.dumps({"traceEvents": timeline}))
    (folder / "host.summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("stage")
    setup.add_argument("source", type=Path)
    setup.add_argument("output", type=Path)
    sub.add_parser("analyze").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "stage":
        stage(args.source, args.output)
    else:
        analyze(args.folder)
