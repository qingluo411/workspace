"""Hy4-flash-Mix DLC: long-context chunked prefill smoke.

Example:
  PYTHONPATH=<isolated-site> VLLM_PLUGINS=dlc,dlc_patches \
    python -B smoke_longctx.py --lengths 8192,16384,32768,65536
"""

import argparse
import os
import time

MODEL = "/data/models/Hy4-flash-Mix"


def parse_lengths(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lengths",
        default=os.environ.get("HY4_LONGCTX_LENGTHS", "8192,16384,32768,65536"),
    )
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--max-num-batched-tokens", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--logprobs", type=int, default=0)
    args = parser.parse_args()
    lengths = parse_lengths(args.lengths)
    for length in lengths:
        if length + args.max_tokens > args.max_model_len:
            raise ValueError(
                f"prompt {length} + max_tokens {args.max_tokens} exceeds "
                f"max_model_len {args.max_model_len}"
            )

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL,
        tokenizer=None,
        trust_remote_code=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=1,
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        block_size=256,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
    )
    sampling_kwargs = {"temperature": 0.0, "max_tokens": args.max_tokens}
    if args.logprobs:
        sampling_kwargs["logprobs"] = args.logprobs
    sampling = SamplingParams(**sampling_kwargs)

    for length in lengths:
        prompt_ids = [1000 + (i % 5000) for i in range(length)]
        start = time.perf_counter()
        output = llm.generate({"prompt_token_ids": prompt_ids}, sampling)[0]
        elapsed = time.perf_counter() - start
        token_ids = list(output.outputs[0].token_ids)
        print(
            f"LONGCTX L={length} chunk={args.max_num_batched_tokens} "
            f"sec={elapsed:.2f} tokens={token_ids}",
            flush=True,
        )
        if args.logprobs and output.outputs[0].logprobs:
            step = output.outputs[0].logprobs[0]
            ranked = sorted(
                ((tok, getattr(lp, "logprob", lp)) for tok, lp in step.items()),
                key=lambda item: item[1],
                reverse=True,
            )
            print(
                "LOGPROBS",
                [(tok, round(score, 4)) for tok, score in ranked[: args.logprobs]],
                flush=True,
            )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
