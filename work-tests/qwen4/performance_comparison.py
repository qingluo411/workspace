"""Audit paired TP4 graph, fused kernel and MTP measurements from one tree."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from service_comparison import read_table, samples, timing_changes
from service_report import report

KERNEL = "libcustom_dlc_perf_lib.so"
BINDING = "qwen4_hc.so"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay_evidence(log, depth):
    """Highest logged replay count per actual shape, never a capture count."""
    seen = {"dense": {}, "sparse": {}, "proposer": {}, "sparse_draft": {}}
    for sparse, n, count, live in re.findall(
        r"Qwen4 (sparse )?graph replay (\d+) (\d+) live (\d+)", log
    ):
        size, count, batch = map(int, (n, count, live))
        require(
            0 < batch <= 4 and size == batch * (depth + 1) and count > 0,
            "invalid verification replay",
        )
        group = seen["sparse" if sparse else "dense"]
        group[batch] = max(group.get(batch, 0), count)
    for n, b, d, count in re.findall(
        r"Qwen4 proposer replay (\d+) (\d+) (\d+) (\d+)", log
    ):
        size, batch, width, count = map(int, (n, b, d, count))
        require(
            0 < batch <= 4
            and width == depth
            and batch <= size <= batch * (depth + 1)
            and count > 0,
            "invalid proposal replay",
        )
        group = seen["proposer"]
        group[batch] = max(group.get(batch, 0), count)
    for index, n, b, count in re.findall(
        r"Qwen4 sparse draft replay (\d+) (\d+) (\d+) (\d+)", log
    ):
        step, size, batch, count = map(int, (index, n, b, count))
        require(
            0 <= step < depth
            and 0 < batch <= 4
            and batch <= size <= batch * (1 if step else depth + 1)
            and count > 0,
            "invalid sparse draft replay",
        )
        group = seen["sparse_draft"].setdefault(batch, {})
        group[step] = max(group.get(step, 0), count)
    return seen


def target_programs(length, depth, steps=128):
    # Prefill emits the first sample. The first complete verification row
    # appends depth + 1 inputs. The last sample need not itself be fed back.
    require(0 <= depth <= 3 and 1 < steps and length > 0, "invalid decode bounds")
    kinds = []
    if length + depth + 1 <= 2051:
        kinds.append("dense")
    if length + steps - 1 > 2051:
        kinds.append("sparse")
    return kinds


def full_batch_evidence(seen, length, concurrency, depth=3):
    kinds = target_programs(length, depth)
    return bool(kinds) and all(seen[k].get(concurrency, 0) > 0 for k in kinds)


def proposal_evidence(seen, length, concurrency, depth):
    if not depth:
        return None
    kinds = target_programs(length, depth)
    if "dense" in kinds and not seen["proposer"].get(concurrency, 0):
        return False
    if "sparse" in kinds:
        # Long inputs use individual draft graphs instead of a dense proposal.
        steps = seen["sparse_draft"].get(concurrency, {})
        return all(steps.get(i, 0) > 0 for i in range(depth))
    return bool(kinds)


def run_environment(root):
    return dict(
        line.split("=", 1)
        for line in (root / "env").read_text().splitlines()
        if "=" in line
    )


def mtp_switches(baseline, trial):
    """Permit only MTP-specific flags and a different local HTTP port."""
    allowed = {
        "Q_MTP",
        "QWEN4_COMPACT_GRAPH",
        "QWEN4_COMPACT_SPARSE_DRAFT",
        "QWEN4_DEFER_DRAFT",
        "QWEN4_DRAFT_GRAPH",
        "QWEN4_MIXED_PROPOSALS",
        "QWEN4_PROPOSER_GRAPH",
        "QWEN4_STATIC_INDICES",
        "QWEN4_VERIFY_GRAPH",
    }
    changed = {
        k for k in baseline.keys() | trial.keys() if baseline.get(k) != trial.get(k)
    } - {"Q_PORT"}
    require(not (baseline.keys() & allowed), "speculation in the fused baseline")
    require(
        "Q_MTP" in changed and changed <= allowed,
        ("unrelated switches", sorted(changed - allowed)),
    )
    return {k: trial[k] for k in sorted(changed)}


def manifest(root, candidate, *, screen=False):
    env = run_environment(root)
    args = json.loads((root / "command.json").read_text())

    def pop(flag):
        at = args.index(flag)
        value = args[at + 1]
        del args[at : at + 2]
        return value

    pop("--port")
    depth = 0
    if "--speculative-config" in args:
        spec = json.loads(pop("--speculative-config"))
        depth = spec["num_speculative_tokens"]
        require(
            spec
            == {
                "method": "mtp",
                "num_speculative_tokens": depth,
                "disable_padded_drafter_batch": True,
            },
            spec,
        )
    require(
        (
            depth in (1, 2, 3) or (depth == 0 and bool(env.get("Q_NATIVE_PERF")))
            if candidate
            else depth == 0
        )
        and int(env.get("Q_MTP", 0)) == depth,
        "unexpected MTP policy",
    )
    graph = json.loads(pop("--compilation-config"))
    require(
        graph.pop("cudagraph_capture_sizes") == [i * (depth + 1) for i in range(1, 5)],
        "graph shapes",
    )
    require(
        graph["cudagraph_mode"] == "FULL_DECODE_ONLY"
        and "--no-enable-prefix-caching" in args
        and "--no-async-scheduling" in args,
        "target configuration",
    )
    log = (root / "server.log").read_text()
    require(
        "server status 0" in (root / "log").read_text()
        and not (root / "abnormal.jsonl").exists(),
        "unhealthy run",
    )
    require(
        re.search(r"Qwen4 (?:sparse )?graph replay \d+ \d+ live \d+", log)
        and not re.search(
            r"Device assert|DLC_ASSERT|Traceback \(most recent call last\)", log
        ),
        "missing real replay or server error",
    )
    if depth:
        require(
            "Qwen4 proposer replay" in log or "Qwen4 sparse draft replay" in log,
            "missing draft replay",
        )
    if env.get("Q_SHUTDOWN_TIMEOUT"):
        require(
            "all workers exited gracefully" in log and "force killing" not in log,
            "incomplete service shutdown",
        )
    if env.get("QWEN4_FUSED_GREEDY") == "1":
        require("Qwen4 greedy graph sample" in log, "unused graph sampler")
    for name in ("mix", "inject"):
        if int(env.get(f"QWEN4_HC_{name.upper()}_LIMIT", 0)):
            require(f"Qwen4 HC {name} active" in log, f"unused HC {name}")
    settings = {
        k: v
        for k, v in env.items()
        if k.startswith(
            ("DLC_SYN_", "DLCCL_", "VLLM_USE_", "DLC_SKIP_", "OMP_", "VLLM_ENABLE_")
        )
    }
    identities = {
        k: (root / k).read_text().strip() for k in ("engine", "base", "tree", "devices")
    }
    require(
        len(set(identities["devices"].split(","))) == 4, "need distinct TP4 devices"
    )
    workload = json.loads((root / "workload.json").read_text())
    ids = json.loads((root.parent / "R1-retrieval/cases.json").read_text())[1]["ids"]
    require(
        workload
        == {
            "input_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "temperature": 0,
            "ignore_eos": True,
            "steps": 64 if screen else 128,
            "warm": 1 if screen else 5,
            "rounds": 1 if screen else 3,
            "reps": 8 if screen else 32,
        },
        "workload mismatch",
    )
    runtime = json.loads((root / "runtime.json").read_text())
    require(len(set(runtime["workers"])) == 4, "worker count")
    hashes = runtime["sha256"]
    require(
        hashes
        == {
            p: d
            for d, p in (
                s.split(None, 1)
                for s in (root / "loaded-sha256.txt").read_text().splitlines()
            )
        },
        "runtime hash manifest",
    )
    for pid in runtime["workers"]:
        paths = runtime["processes"][str(pid)]["libraries"]
        require(set(paths) == set(hashes), f"inconsistent libraries on worker {pid}")
    libraries = {Path(p).name: d for p, d in hashes.items()}
    require(
        len(libraries) == len(hashes)
        and len(libraries) == 8 + int(BINDING in libraries),
        "duplicate or missing mapped library",
    )
    private = {KERNEL: libraries.pop(KERNEL)}
    if BINDING in libraries:
        private[BINDING] = libraries.pop(BINDING)
    if candidate and (
        env.get("Q_NATIVE_HC") or env.get("Q_NATIVE_PERF") or env.get("Q_NATIVE_MOE")
    ):
        mode = (
            "perf"
            if env.get("Q_NATIVE_PERF")
            else "moe"
            if env.get("Q_NATIVE_MOE")
            else "hc"
        )
        listed = {
            Path(p).name: d
            for d, p in (
                line.split(None, 1)
                for line in (root / f"{mode}.sha256").read_text().splitlines()
            )
        }
        require(
            private
            == {
                k: listed[k] for k in ([KERNEL] if mode == "moe" else [KERNEL, BINDING])
            },
            "unexpected candidate kernel or binding",
        )
        if mode != "moe":
            require("Qwen4 HC norm active" in log, "unused HC kernel")
        if mode != "hc":
            require("Qwen4 fixed MoE active" in log, "unused fixed MoE kernel")
    else:
        require(
            len(private) == 1
            and "/usr/local/chipltech/synapse/lib/" + KERNEL in hashes,
            "stock kernels required",
        )
    return (
        dict(
            args=args,
            graph=graph,
            settings=settings,
            **identities,
            workload=workload,
            libraries=libraries,
        ),
        private,
        depth,
    )


def acceptance(root, depth):
    data = {}
    for line in (root / "acceptance-http.jsonl").read_text().splitlines():
        record = json.loads(line)
        key = record["input"], record["concurrency"]
        delta = {
            k: record["after"][k] - record["before"][k]
            for k in ("drafts", "draft_tokens", "accepted_tokens")
        }
        require(
            key not in data and all(record[k] == v for k, v in delta.items()),
            "inconsistent counters",
        )
        require(
            0 <= delta["accepted_tokens"] <= delta["draft_tokens"]
            and 0 < delta["draft_tokens"] <= depth * delta["drafts"],
            "invalid acceptance",
        )
        data[key] = delta
    return data


def compare(target, candidate, require_all=False, *, isolate_mtp=False):
    a, baseline, base_depth = manifest(target, isolate_mtp)
    b, optimized, depth = manifest(candidate, True)
    require(a == b, ("mismatched comparison", [k for k in a if a[k] != b[k]]))
    if isolate_mtp:
        require(base_depth == 0 and depth > 0, "expected fused target versus MTP")
        require(
            baseline == optimized and BINDING in baseline, "different fused kernels"
        )
        switches = mtp_switches(run_environment(target), run_environment(candidate))
    acc = acceptance(candidate, depth) if depth else {}
    evidence = [
        replay_evidence((root / "server.log").read_text(), d)
        for root, d in ((target, 0), (candidate, depth))
    ]
    for root in (target, candidate):
        report(root, require_all)
    base, trial = map(read_table, (target, candidate))
    rows_a, rows_b = map(samples, (target, candidate))
    require(
        base
        and base.keys() == trial.keys() == rows_a.keys() == rows_b.keys()
        and (not depth or acc.keys() == base.keys()),
        "unpaired or incomplete cells",
    )
    output = []
    for key in sorted(base):
        n, c = key
        histories = []
        for raw in (rows_a[key], rows_b[key]):
            require(sorted(raw) == list(range(-5, 96 // c)), "batch coverage")
            history = Counter(
                seq for i, batch in raw.items() if i >= 0 for seq in batch
            )
            require(
                sum(history.values()) == 96 and all(len(seq) == 128 for seq in history),
                "incomplete output",
            )
            histories.append(history)
        left, right = histories
        fields = ("median_round_tok_s", "ttft_p95_ms", "tpot_p50_ms", "peak_used_mb")
        metrics = [{k: float(table[key][k]) for k in fields} for table in (base, trial)]
        delta = {k: 100 * (metrics[1][k] / metrics[0][k] - 1) for k in fields}
        replayed = [
            full_batch_evidence(e, n, c, d) for e, d in zip(evidence, (0, depth))
        ]
        proposer = proposal_evidence(evidence[1], n, c, depth)
        timing = timing_changes(*(delta[k] for k in fields[:3]))
        graph_hit = all(replayed) and proposer is not False
        row = dict(
            input=n,
            concurrency=c,
            baseline=metrics[0],
            candidate=metrics[1],
            change_pct={k: round(v, 3) for k, v in delta.items()},
            **timing,
            full_batch_target_replay=replayed,
            full_batch_proposer_replay=proposer,
            passes_graph_timing=timing["passes_timing"] if graph_hit else False,
            unique_sequences=[len(left), len(right)],
            overlap=sum((left & right).values()),
            **acc.get(key, {}),
        )
        print(json.dumps(row))
        output.append(row)
    result = {
        "target": target.name,
        "candidate": candidate.name,
        "common": a,
        "replay_lower_bounds": evidence,
        "depth": depth,
        "baseline_libraries": baseline,
        "candidate_libraries": optimized,
        "results": output,
    }
    name = "performance-comparison.json"
    if isolate_mtp:
        result["mtp_switches"] = switches
        name = "mtp-comparison.json"
    (candidate / name).write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("target", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--require-all", action="store_true")
    parser.add_argument(
        "--isolate-mtp",
        action="store_true",
        help="compare against fast with identical fused kernels and non-MTP settings",
    )
    opts = parser.parse_args()
    compare(opts.target, opts.candidate, opts.require_all, isolate_mtp=opts.isolate_mtp)
