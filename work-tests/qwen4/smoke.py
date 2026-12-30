"""Qwen4 real-checkpoint V1 run. Call from the isolated child shell."""

import argparse
import json
import os
import time
from pathlib import Path


def main():
    from vllm import LLM, SamplingParams

    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--max-seqs", type=int, default=4)
    p.add_argument(
        "--inputs", type=json.loads, default=[[16, 11, 220, 17, 11, 220, 18, 11]]
    )
    p.add_argument("--cases", type=Path)
    p.add_argument("--indices", type=json.loads)
    p.add_argument("--suite", action="store_true")
    p.add_argument("--prefix", action="store_true")
    args = p.parse_args()
    if args.cases:
        cases = json.loads(args.cases.read_text())
        args.inputs = [cases[i]["ids"] for i in args.indices]
    replay_schedule = os.getenv("Q_REPLAY_SCHEDULER") == "1"
    alignment = os.getenv("Q_M5_ALIGNMENT")
    if alignment:
        from m5_chunks import settings

        if (
            args.prefix
            or replay_schedule
            or any(
                os.getenv(k)
                for k in (
                    "Q_MTP",
                    "Q_ASYNC",
                    "Q_MEDIA",
                    "Q_GRAPH",
                    "Q_NO_CAPTURE",
                    "Q_STRICT_ROWS",
                    "Q_FIXED",
                )
            )
        ):
            raise ValueError("Use isolated synchronous eager text for aligned prefill")
        aligned = settings(alignment, args.budget, args.max_seqs)
    if replay_schedule and (
        args.prefix
        or os.getenv("Q_MTP")
        or os.getenv("Q_ASYNC")
        or args.budget <= args.max_seqs
    ):
        raise ValueError(
            "Qwen4 replay schedule needs synchronous, non-speculative requests without prefix reuse"
        )
    start = time.monotonic()
    model = LLM(
        model=os.environ["Q_MODEL"],
        dtype="bfloat16",
        speculative_config=(
            {
                "method": "mtp",
                "num_speculative_tokens": int(os.environ["Q_MTP"]),
                "disable_padded_drafter_batch": os.getenv("Q_ASYNC") != "1",
            }
            if os.getenv("Q_MTP")
            else None
        ),
        seed=123,
        logits_processors=["forced_decode:Teacher"]
        if os.getenv("Q_FORCED_DIR")
        else None,
        enable_prompt_embeds=bool(os.getenv("Q_MEDIA") or os.getenv("Q_MEDIA_HTTP")),
        disable_log_stats=not bool(os.getenv("Q_DRAFT") or os.getenv("Q_PREEMPT")),
        tensor_parallel_size=len(
            os.environ.get("DLC_VISIBLE_DEVICES", "0,1,2,3").split(",")
        ),
        max_model_len=args.length,
        max_num_batched_tokens=args.budget,
        max_num_seqs=args.max_seqs,
        **(
            aligned
            if alignment
            else {
                "scheduler_cls": "replay_scheduler.BoundedReplayScheduler"
                if os.getenv("Q_STRICT_ROWS") == "1"
                else "replay_scheduler.ReplayScheduler"
                if replay_schedule
                else "vllm_cl.qwen4.scheduler.Qwen4Scheduler",
                "long_prefill_token_threshold": args.budget - args.max_seqs
                if replay_schedule
                else 512,
            }
            if os.getenv("Q_FIXED") == "1" or replay_schedule
            else {}
        ),
        block_size=256,
        enable_prefix_caching=args.prefix,
        **({"mamba_cache_mode": "align"} if args.prefix else {}),
        enforce_eager=not bool(os.getenv("Q_GRAPH") or os.getenv("Q_NO_CAPTURE")),
        **(
            {
                "compilation_config": {
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                    # Match the eager shared-expert SiLU rounding in graph mode.
                    "custom_ops": json.loads(os.getenv("Q_CUSTOM_OPS", '["none"]')),
                    "cudagraph_capture_sizes": [
                        i * (1 + int(os.getenv("Q_MTP", "0")))
                        for i in range(1, args.max_seqs + 1)
                    ],
                }
            }
            if os.getenv("Q_GRAPH")
            else {"compilation_config": {"mode": 0, "cudagraph_mode": "NONE"}}
            if os.getenv("Q_NO_CAPTURE")
            else {}
        ),
        trust_remote_code=True,
        mamba_ssm_cache_dtype="bfloat16",
        async_scheduling=os.getenv("Q_ASYNC") == "1",
        gpu_memory_utilization=0.8,
        kernel_config={"enable_jit_warmup": False},
    )
    cfg = model.llm_engine.vllm_config
    effective = {
        "mtp_depth": (
            cfg.speculative_config.num_speculative_tokens if cfg.speculative_config else 0
        ),
        "capture_sizes": cfg.compilation_config.cudagraph_capture_sizes,
        "async_requested": os.getenv("Q_ASYNC") == "1",
        "async_effective": bool(cfg.scheduler_config.async_scheduling),
        "enforce_eager": cfg.model_config.enforce_eager,
        "cudagraph_mode": str(cfg.compilation_config.cudagraph_mode),
        "compilation_mode": str(cfg.compilation_config.mode),
        "custom_ops": list(cfg.compilation_config.custom_ops),
        "prefix": cfg.cache_config.enable_prefix_caching,
        "mamba_mode": str(cfg.cache_config.mamba_cache_mode),
        "mamba_ssm_dtype": str(cfg.cache_config.mamba_ssm_cache_dtype),
        "max_num_batched_tokens": cfg.scheduler_config.max_num_batched_tokens,
        "long_prefill_token_threshold": cfg.scheduler_config.long_prefill_token_threshold,
        "scheduler_cls": str(cfg.scheduler_config.scheduler_cls),
    }
    (args.run / "effective.json").write_text(json.dumps(effective, indent=2))
    print("Qwen4 ready", time.monotonic() - start, effective, flush=True)
    if effective["async_requested"] != effective["async_effective"]:
        raise RuntimeError("Qwen4 scheduling changed after platform validation")
    if os.getenv("Q_VERIFY_RUNTIME") == "1":
        from runtime import snapshot

        snapshot(args.run, os.getpid(), expected=cfg.parallel_config.tensor_parallel_size)
    p = SamplingParams(
        temperature=0, max_tokens=args.steps, ignore_eos=True, logprobs=5
    )
    if os.getenv("Q_STABILITY"):
        from batch_stability import run

        return run(model, args)
    if os.getenv("Q_PREEMPT"):
        from preemption import run

        return run(model, args)
    if os.getenv("Q_ROLLBACK_DIR"):
        from rollback_trace import run

        return run(model, args)
    if os.getenv("Q_STEP_TRACE"):
        from step_trace import run

        return run(model, args)
    if os.getenv("Q_FORCED_DIR"):
        from forced_decode import run

        return run(model, args)
    if os.getenv("Q_MEDIA_HTTP"):
        from media_http import run

        return run(model, args)
    if os.getenv("Q_MEDIA") == "local":
        from media import generate

        return generate(model, args)
    if os.getenv("Q_MEDIA"):
        from media_replay import run

        return run(model, args)
    if os.getenv("Q_DRAFT"):
        from draft import run

        return run(model, args)
    if os.environ.get("Q_QUALIFY") == "1":
        from qualification import replay

        return replay(model, args)
    if os.environ.get("Q_ISOLATION") == "1":
        from isolation import run

        run(model, args)
    if os.environ.get("Q_LONG") == "1":
        from long_context import run

        return run(model, args)
    if args.prefix and os.environ.get("Q_PREFIX_SUITE") == "1":
        from prefix_check import run

        return run(model, args)
    if args.suite:
        if os.environ.get("QWEN4_TRACE_DIR"):
            model.generate([{"prompt_token_ids": ids} for ids in args.inputs], p)
        from suite import run_suite

        return run_suite(model, args)
    begin = time.monotonic()
    outputs = model.generate([{"prompt_token_ids": ids} for ids in args.inputs], p)
    rows = []
    for o in outputs:
        t = o.outputs[0]
        rows.append(
            {
                "text": t.text,
                "ids": list(t.token_ids),
                "stop": t.finish_reason,
                "logp": [{k: v.logprob for k, v in d.items()} for d in t.logprobs],
            }
        )
    print("Qwen4 result", time.monotonic() - begin, repr(rows)[:400], flush=True)
    (args.run / "result.json").write_text(
        json.dumps(rows, ensure_ascii=False, allow_nan=False)
    )


if __name__ == "__main__":
    main()
