"""Exercise the V1 scheduler and hybrid cache with a Qwen3.6 control."""

import json
import os
import sys
from pathlib import Path


def main():
    from vllm.plugins import load_general_plugins

    from vllm import LLM, SamplingParams

    load_general_plugins()
    output = Path(sys.argv[1])
    gqa = os.getenv("Q_CONTROL") == "gqa"
    llm = LLM(
        model="/data/models/Qwen3-32B" if gqa else "/data/models/Qwen3.6-35B-A3B",
        dtype="bfloat16",
        tensor_parallel_size=4,
        max_model_len=4096,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        block_size=256,
        enable_prefix_caching=True,
        **(
            {}
            if gqa
            else {"mamba_cache_mode": "align", "mamba_ssm_cache_dtype": "bfloat16"}
        ),
        enforce_eager=True,
        trust_remote_code=True,
        async_scheduling=False,
        language_model_only=True,
        gpu_memory_utilization=0.8,
        kernel_config={"enable_jit_warmup": False},
    )
    p = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)
    prompt = "Spring, summer, autumn, winter. " * 115 + "Name the four seasons:"
    runs = []
    for prompts in [[prompt], [prompt, "1, 2, 3, 4, 5,"]]:
        runs.append(
            [
                {
                    "ids": list(t.outputs[0].token_ids),
                    "text": t.outputs[0].text,
                    "cached": t.num_cached_tokens,
                }
                for t in llm.generate(prompts, p)
            ]
        )
    print(runs, flush=True)
    output.write_text(json.dumps(runs, ensure_ascii=False))
    assert runs[0][0]["ids"] == runs[1][0]["ids"] and runs[1][0]["cached"] > 0


if __name__ == "__main__":
    main()
