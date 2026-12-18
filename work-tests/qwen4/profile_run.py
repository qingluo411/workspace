"""Launch a Qwen4 TYD test or a foreground loopback service with isolated settings."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
WS = TOOLS.parents[1]
ROOT = WS / "data/qwen4-integration"
SYSTEM = Path("/usr/local/chipltech")


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument(
        "profile", choices=("eager", "target", "fast", "mtp1", "mtp2", "mtp3")
    )
    parser.add_argument(
        "case",
        choices=(
            "smoke",
            "draft",
            "prefix",
            "preempt",
            "long",
            "continuation",
            "qualify",
            "media",
            "api",
            "serve",
            "media-serve",
            "bench",
            "screen",
        ),
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--wheel", type=Path, help="wheel directory with unpacked and SHA256SUMS"
    )
    source.add_argument("--patch", type=Path, help="exported plugin source patch")
    parser.add_argument("--native", type=Path, default=ROOT / "native/inject02")
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--port", type=int, default=18878)
    parser.add_argument("--lengths", type=int, nargs="+", default=[128])
    parser.add_argument(
        "--concurrency", type=int, choices=(1, 2, 4), nargs="+", default=[1]
    )
    parser.add_argument("--async-scheduling", action="store_true")
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--native-chat", action="store_true")
    parser.add_argument(
        "--api-batches",
        type=int,
        help="mixed API batches, rotating 1/2/4 simultaneous requests (default 6)",
    )
    parser.add_argument("--static-indices", action="store_true")
    parser.add_argument("--tile-gather", action="store_true")
    parser.add_argument("--batched-qsa", action="store_true")
    parser.add_argument("--reuse-sparse-keys", action="store_true")
    parser.add_argument("--compact-sparse-draft", action="store_true")
    parser.add_argument("--resume-prompt", action="store_true")
    parser.add_argument(
        "--sparse-capacity", type=int, choices=(4096, 8192, 16384, 32768, 65536)
    )
    parser.add_argument("--long-cases", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cards = args.devices.split(",")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
        parser.error("expected a single new run name")
    if (
        len(set(cards)) != len(cards)
        or len(cards) not in (4, 8)
        or not all(re.fullmatch("[0-7]", c) for c in cards)
    ):
        parser.error("expected four or eight distinct TYD devices")
    if len(cards) == 8 and (
        args.profile not in ("eager", "target")
        or args.case not in ("smoke", "draft")
        or args.prefix
        or args.async_scheduling
        or args.resume_prompt
    ):
        parser.error("TP8 profiles cover synchronous eager or target smoke/draft only")
    if not 1 <= args.port <= 65535 or not all(1 <= n <= 3968 for n in args.lengths):
        parser.error("invalid port or input length")
    if len(set(args.lengths)) < len(args.lengths) or len(set(args.concurrency)) < len(
        args.concurrency
    ):
        parser.error("duplicate benchmark cell")
    if (
        args.tile_gather or args.batched_qsa or args.reuse_sparse_keys
    ) and args.profile in ("eager", "target"):
        parser.error("QSA options require the sparse graph profile")
    if args.sparse_capacity and (
        args.case not in ("long", "continuation", "serve") or not args.tile_gather
    ):
        parser.error(
            "custom graph capacity requires tile gather with long, continuation or serve"
        )
    if args.sparse_capacity == 65536 and args.case != "serve":
        parser.error("64K is supported by the text service, long fixtures stop at 32K")
    if args.case == "continuation" and args.prefix:
        parser.error("continuation checks require a cold run without prefix caching")
    if args.long_cases != 1 and args.case != "long":
        parser.error("--long-cases only applies to the long case")
    if args.compact_sparse_draft and (
        not args.profile.startswith("mtp")
        or not args.batched_qsa
        or not args.tile_gather
    ):
        parser.error("compact sparse draft requires MTP, tile gather and batched QSA")
    if args.static_indices and not args.profile.startswith("mtp"):
        parser.error("static speculative indices require an MTP profile")
    if args.profile == "eager" and args.async_scheduling:
        parser.error("the eager recovery profile uses synchronous scheduling")
    if args.api_batches is not None and (args.case != "api" or args.api_batches < 1):
        parser.error("--api-batches requires a positive count and the api case")
    if args.native_chat and args.case not in ("api", "serve"):
        parser.error("native chat requires the text API or foreground server")
    if args.case == "bench" and (args.async_scheduling or args.prefix):
        parser.error(
            "paired timing requires synchronous scheduling without prefix hits"
        )
    return args


def prepare(args, inherited):
    # A prior experiment may have exported library paths, debugging patches,
    # or sampler and graph switches. Build each profile from a known baseline.
    env = {
        k: v
        for k, v in inherited.items()
        if not k.startswith(
            (
                "Q_",
                "QWEN4_",
                "DLC_",
                "DLCCL_",
                "VLLM_",
                "PYTORCH_DLC_",
            )
        )
        and k not in {"Q", "WS", "PYTHONPATH", "LD_PRELOAD"}
    }
    env.update(
        WS=str(WS),
        Q=str(ROOT),
        Q_MODEL="/data/models/Qwen4-35B-A3B",
        CUSTOM_KERNEL_PATH=str(SYSTEM / "synapse/lib"),
        LD_LIBRARY_PATH=":".join(
            str(SYSTEM / name)
            for name in (
                "dlccl/lib",
                "simulator/lib",
                "synapse/lib",
                "kernel",
                "bluejay/build",
            )
        ),
        DLC_TPU_VERSION="2",
        DLC_VISIBLE_DEVICES=args.devices,
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        Q_HBM="1",
        Q_CUSTOM_OPS='["none"]',
        Q_SNAPSHOT="1",
        Q_PORT=str(args.port),
        Q_SHUTDOWN_TIMEOUT="20",
    )
    if args.case in ("smoke", "draft", "continuation", "media"):
        env["Q_VERIFY_RUNTIME"] = "1"
    if args.wheel:
        env["Q_WHEEL"] = str(args.wheel.resolve())
    else:
        env["Q_SOURCE_PATCH"] = str(args.patch.resolve())
    if args.profile != "eager":
        env.update(
            Q_GRAPH="1",
            DLC_SYN_GRAPH_CACHE="1",
            QWEN4_GRAPH_STATS="0" if args.case == "bench" else "1",
        )
    if args.profile not in ("eager", "target"):
        env.update(
            Q_NATIVE_PERF=str(args.native.resolve()),
            QWEN4_HC_MIX_LIMIT="1024",
            QWEN4_HC_INJECT_LIMIT="256",
            QWEN4_FUSED_GREEDY="1",
            QWEN4_DEFER_QSA="1",
            Q_SPARSE_REPLAY="1",
        )
    if args.profile.startswith("mtp"):
        env.update(
            Q_MTP=args.profile[-1],
            QWEN4_VERIFY_GRAPH="1",
            QWEN4_DRAFT_GRAPH="1",
            QWEN4_PROPOSER_GRAPH="1",
            QWEN4_COMPACT_GRAPH="1",
            QWEN4_MIXED_PROPOSALS="1",
            QWEN4_DEFER_DRAFT="1",
        )
    if args.tile_gather:
        env["QWEN4_TILE_GATHER"] = "1"
    if args.batched_qsa:
        env["QWEN4_BATCHED_QSA"] = "1"
    if args.reuse_sparse_keys:
        env["QWEN4_REUSE_SPARSE_KEYS"] = "1"
    if args.compact_sparse_draft:
        env["QWEN4_COMPACT_SPARSE_DRAFT"] = "1"
    if args.resume_prompt or args.async_scheduling:
        env["QWEN4_RESUME_PROMPT"] = "1"
    if args.static_indices:
        env["QWEN4_STATIC_INDICES"] = "1"
    if args.async_scheduling:
        env["Q_ASYNC"] = "1"
    cmd = [
        "bash",
        str(TOOLS / "run.sh"),
        args.name,
        "--length",
        {"long": "32768", "continuation": "32768", "qualify": "4097"}.get(
            args.case, "4096"
        ),
        "--budget",
        "512",
        "--steps",
        "32",
    ]
    if args.prefix or args.case in ("prefix", "preempt", "long", "media"):
        env["Q_PREFIX"] = "1"
        cmd.append("--prefix")
    if args.case in ("api", "serve", "bench", "screen"):
        env.update(Q_API="1", Q_DRAIN_OUTPUT="1", VLLM_ENABLE_V1_MULTIPROCESSING="1")
    if args.native_chat:
        env["Q_NATIVE_CHAT"] = "1"
    if args.case in ("bench", "screen"):
        formal = args.case == "bench"
        env.update(
            Q_BENCH="1",
            Q_ONLY_BENCH="1",
            Q_WARM="5" if formal else "1",
            Q_ROUNDS="3" if formal else "1",
            Q_REPS="32" if formal else "8",
            Q_OUTPUT="128" if formal else "64",
            Q_LENGTHS=json.dumps(args.lengths),
            Q_CONCURRENCY=json.dumps(args.concurrency),
        )
    elif args.case == "serve":
        env.update(Q_SERVE="1", Q_HBM="0", QWEN4_GRAPH_STATS="0")
        if args.sparse_capacity:
            env["QWEN4_SPARSE_GRAPH_MAX"] = str(args.sparse_capacity)
            env["Q_SERVE_LENGTH"] = str(args.sparse_capacity)
            cmd[cmd.index("--length") + 1] = str(args.sparse_capacity)
    elif args.case == "media-serve":
        env.update(Q_MEDIA_HTTP="serve", Q_HBM="0", QWEN4_GRAPH_STATS="0")
    elif args.case == "api":
        env.update(Q_HTTP_FEATURES="1", Q_PROTOCOL="1", Q_TOOL_WORKFLOW="1")
        if args.api_batches is not None:
            env["Q_API_BATCHES"] = str(args.api_batches)
    elif args.case == "media":
        env.update(Q_MEDIA_HTTP="check", Q_MEDIA_PREFIX_CHECK="1")
    elif args.case in ("long", "continuation"):
        if args.case == "continuation":
            env["Q_LONG_CONTINUATION"] = "1"
        env.update(
            Q_LONG="1", Q_LONG_N=str(args.long_cases), Q_LONG_CHAT="1", Q_TIMEOUT="2400"
        )
        if args.sparse_capacity:
            env["QWEN4_SPARSE_GRAPH_MAX"] = str(args.sparse_capacity)
    elif args.case == "prefix":
        env["Q_PREFIX_SUITE"] = "1"
    elif args.case != "smoke":
        env["Q_" + args.case.upper()] = "1"
    return cmd, env


def main():
    args = parse()
    cmd, env = prepare(args, os.environ)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "cmd": cmd,
                    "settings": {
                        k: v
                        for k, v in env.items()
                        if k.startswith(("Q_", "QWEN4_", "DLC_", "VLLM_"))
                    },
                },
                indent=2,
            )
        )
        return
    if args.case in ("serve", "media-serve"):
        # Keep the launch PID stable so SIGTERM reaches the service owner.
        os.chdir(WS)
        os.execve("/bin/bash", cmd, env)
    subprocess.run(cmd, env=env, check=True, cwd=WS)
    if args.case in ("api", "bench", "screen"):
        from service_report import report

        run = ROOT / "runs" / args.name
        if "server status 0" not in (run / "log").read_text() or re.search(
            r"Device assert|DLC_ASSERT|Traceback \(most recent call last\)",
            (run / "server.log").read_text(),
        ):
            raise RuntimeError(f"inspect {run}/server.log")
        report(run)
        if args.case == "api" and args.api_batches is not None:
            records = [
                json.loads(line)
                for line in (run / "api.jsonl").read_text().splitlines()
            ]
            sizes = [len(r) for name, r in records if name == "mixed"]
            if sizes != [(1, 2, 4)[i % 3] for i in range(args.api_batches)]:
                raise RuntimeError("incomplete mixed API batch sequence")
            if args.api_batches >= 100:
                from acceptance import api_checks

                (run / "mixed-summary.json").write_text(
                    json.dumps(api_checks(run), indent=2, allow_nan=False)
                )


if __name__ == "__main__":
    main()
