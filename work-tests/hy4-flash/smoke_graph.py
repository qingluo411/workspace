"""Hy4-flash-Mix DLC: FULL_DECODE_ONLY graph lifecycle checks.

Set HY4_EAGER=1 to run the same checks with enforce_eager=True for comparison.
Covers: short decode, prefix cache hit (text), chunked prefill > 512 tokens,
4-request concurrency with mixed lengths.
"""

import os
import time

from vllm import LLM, SamplingParams

MODEL = "/data/models/Hy4-flash-Mix"


def main():
    eager = os.environ.get("HY4_EAGER") == "1"
    kw = dict(
        model=MODEL,
        tokenizer=None,
        trust_remote_code=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        block_size=256,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    if eager:
        kw["enforce_eager"] = True
    else:
        kw["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY"}
    llm = LLM(**kw)
    tag = "EAGER" if eager else "GRAPH"
    sp6 = SamplingParams(temperature=0.0, max_tokens=6)
    sp4 = SamplingParams(temperature=0.0, max_tokens=4)

    # A. short decode
    t0 = time.time()
    out = llm.generate({"prompt_token_ids": [0]}, sp6)[0]
    print(tag, "SHORT", list(out.outputs[0].token_ids), round(time.time() - t0, 2), flush=True)

    # B. prefix cache: same ~400-token prompt twice
    long_text = [1000 + (i % 5000) for i in range(400)]
    b1 = llm.generate({"prompt_token_ids": long_text}, sp4)[0]
    b2 = llm.generate({"prompt_token_ids": long_text}, sp4)[0]
    print(tag, "PREFIX1", list(b1.outputs[0].token_ids), "cached", b1.num_cached_tokens, flush=True)
    print(tag, "PREFIX2", list(b2.outputs[0].token_ids), "cached", b2.num_cached_tokens, flush=True)

    # C. chunked prefill (900 tokens -> 512 + 388) then decode
    chunk_prompt = [1000 + (i % 5000) for i in range(900)]
    t0 = time.time()
    c1 = llm.generate({"prompt_token_ids": chunk_prompt}, sp4)[0]
    print(tag, "CHUNKED", list(c1.outputs[0].token_ids), "cached", c1.num_cached_tokens,
          round(time.time() - t0, 2), flush=True)

    # D. 4-request mixed-length batch
    p64 = [1000 + (i % 5000) for i in range(64)]
    batch = [{"prompt_token_ids": p64[: 64 - i]} for i in range(4)]
    t0 = time.time()
    outs = llm.generate(batch, SamplingParams(temperature=0.0, max_tokens=8))
    print(tag, "BATCH4", round(time.time() - t0, 2),
          [list(o.outputs[0].token_ids) for o in outs], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
