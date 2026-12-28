"""Hy4-flash-Mix DLC: candidate-wheel minimal graph smoke.

Run with PYTHONPATH pointing at an installed wheel target rather than source
directories.
"""

EXPECTED_SHORT = [2152] * 6


def main():
    from vllm import LLM, SamplingParams

    llm = LLM(
        model="/data/models/Hy4-flash-Mix",
        tokenizer=None,
        trust_remote_code=True,
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_batched_tokens=512,
        max_num_seqs=1,
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        block_size=256,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
    )
    out = llm.generate(
        {"prompt_token_ids": [0]},
        SamplingParams(temperature=0.0, max_tokens=6),
    )[0]
    ids = list(out.outputs[0].token_ids)
    print("HY4_WHEEL_SMOKE", ids, flush=True)
    assert ids == EXPECTED_SHORT, (ids, EXPECTED_SHORT)


if __name__ == "__main__":
    main()
