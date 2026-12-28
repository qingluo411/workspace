import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = "/data/models/Hy4-flash-Mix"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    hello = tok.encode("Hello", add_special_tokens=True)
    p64 = [1000 + (i % 5000) for i in range(64)]
    long_ids = [1000 + (i % 5000) for i in range(4000)]

    llm = LLM(
        model=MODEL, tokenizer=None, trust_remote_code=True, skip_tokenizer_init=True,
        dtype="bfloat16", max_model_len=4096, max_num_batched_tokens=512, max_num_seqs=1,
        tensor_parallel_size=8, enable_expert_parallel=True, block_size=256,
        gpu_memory_utilization=0.90, enforce_eager=True, enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={"method": "dfly", "num_speculative_tokens": 5},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=32)

    t = time.time()
    o = llm.generate({"prompt_token_ids": hello}, sp)[0]
    print("HELLO32", list(o.outputs[0].token_ids), "sec", round(time.time() - t, 2), flush=True)

    t = time.time()
    o = llm.generate({"prompt_token_ids": p64}, sp)[0]
    print("P64_32", list(o.outputs[0].token_ids), "sec", round(time.time() - t, 2), flush=True)

    t = time.time()
    o = llm.generate({"prompt_token_ids": long_ids}, SamplingParams(temperature=0.0, max_tokens=8))[0]
    print("LONG4K", list(o.outputs[0].token_ids), "sec", round(time.time() - t, 2), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
