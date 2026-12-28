import time

from vllm import LLM, SamplingParams

MODEL = "/data/models/Hy4-flash-Mix"


def main():
    llm = LLM(
        model=MODEL, tokenizer=None, trust_remote_code=True, skip_tokenizer_init=True,
        dtype="bfloat16", max_model_len=4096, max_num_batched_tokens=1024, max_num_seqs=4,
        tensor_parallel_size=8, enable_expert_parallel=True, block_size=256,
        gpu_memory_utilization=0.90, enforce_eager=True, enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={"method": "dfly", "num_speculative_tokens": 5},
    )
    prompts = [
        {"prompt_token_ids": [0, 356, 1265]},
        {"prompt_token_ids": [1000 + (i % 5000) for i in range(256)]},
        {"prompt_token_ids": [2000 + (i % 5000) for i in range(600)]},
        {"prompt_token_ids": [3000 + (i % 5000) for i in range(16)]},
    ]
    sp = SamplingParams(temperature=0.0, max_tokens=16)
    t = time.time()
    outs = llm.generate(prompts, sp)
    print("BATCH4 sec", round(time.time() - t, 2), flush=True)
    for i, o in enumerate(outs):
        print(i, len(o.outputs[0].token_ids), list(o.outputs[0].token_ids)[:8], "cached", o.num_cached_tokens, flush=True)
    # Repeat one prompt to exercise prefix cache with DFly.
    t = time.time()
    o = llm.generate(prompts[2], sp)[0]
    print("REPEAT cached", o.num_cached_tokens, "sec", round(time.time() - t, 2), list(o.outputs[0].token_ids)[:8], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
