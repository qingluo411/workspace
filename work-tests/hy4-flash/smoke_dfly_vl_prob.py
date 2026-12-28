"""Regression test for DFly + VL multimodal + prefix cache + probabilistic sampling + FULL DLC graph."""

import os
import time
import numpy as np
from PIL import Image
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = "/data/models/Hy4-flash-Mix"
ASYNC = os.environ.get("DFLY_ASYNC", "0") == "1"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    img_b = Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    frames = np.zeros((6, 64, 96, 3), dtype=np.uint8)
    for i in range(6):
        x = 8 + i * 12
        frames[i, 20:44, x : x + 12] = 255

    llm = LLM(
        model=MODEL,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_batched_tokens=1024,
        max_num_seqs=4,
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        block_size=256,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        disable_log_stats=True,
        async_scheduling=ASYNC,
        limit_mm_per_prompt={"image": 1, "video": 1},
        speculative_config={
            "method": "dfly",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
        },
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    )

    # 1. DFly + VL Image + Prefix Cache (greedy)
    filler = " hello world" * 320
    img_prompt = "Hello <image> world" + filler
    sp_g = SamplingParams(temperature=0.0, max_tokens=16)
    t0 = time.perf_counter()
    o1 = llm.generate({"prompt": img_prompt, "multi_modal_data": {"image": img}}, sp_g)[0]
    t1 = time.perf_counter() - t0
    o2 = llm.generate({"prompt": img_prompt, "multi_modal_data": {"image": img}}, sp_g)[0]
    o3 = llm.generate({"prompt": img_prompt, "multi_modal_data": {"image": img_b}}, sp_g)[0]
    toks1 = list(o1.outputs[0].token_ids)
    toks2 = list(o2.outputs[0].token_ids)
    print(f"DFLY_IMG1 cached={o1.num_cached_tokens} sec={t1:.2f} toks={toks1}", flush=True)
    print(f"DFLY_IMG2 cached={o2.num_cached_tokens} toks={toks2}", flush=True)
    print(f"DFLY_IMGB cached={o3.num_cached_tokens} toks={list(o3.outputs[0].token_ids)}", flush=True)
    assert o2.num_cached_tokens >= 256, f"Expected image prefix cache hit, got {o2.num_cached_tokens}"
    assert toks1 == toks2, f"IMG1 != IMG2: {toks1} vs {toks2}"

    # 2. DFly + VL Chat Image Description (natural language)
    img_chat = tok.apply_chat_template(
        [{"role": "user", "content": "<image>\nDescribe the visual pattern briefly."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    oc = llm.generate(
        {"prompt": img_chat, "multi_modal_data": {"image": img}},
        SamplingParams(temperature=0.0, max_tokens=32),
    )[0]
    print(f"DFLY_IMG_CHAT ntok={len(oc.outputs[0].token_ids)} text={oc.outputs[0].text[:140]!r}", flush=True)
    assert len(oc.outputs[0].token_ids) > 0

    # 3. DFly + VL Video
    v1 = llm.generate(
        {"prompt": "Describe <video> please", "multi_modal_data": {"video": (frames, {"fps": 24.0})}},
        SamplingParams(temperature=0.0, max_tokens=16),
    )[0]
    print(f"DFLY_VIDEO toks={list(v1.outputs[0].token_ids)}", flush=True)
    assert len(v1.outputs[0].token_ids) == 16

    # 4. DFly + Probabilistic Sampling (T=0.7, top_p=0.9) + Mixed Greedy/Random Batch
    chat_prompts = [
        tok.apply_chat_template([{"role": "user", "content": "Explain speculative decoding in two sentences."}], tokenize=False, add_generation_prompt=True),
        tok.apply_chat_template([{"role": "user", "content": "请用两句话介绍稀疏注意力机制。"}], tokenize=False, add_generation_prompt=True),
        tok.apply_chat_template([{"role": "user", "content": "Write a concise Python iterative Fibonacci function."}], tokenize=False, add_generation_prompt=True),
    ]
    sp_prob = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=48, seed=1234)
    op = llm.generate([chat_prompts[0]], sp_prob)[0]
    print(f"DFLY_PROB_B1 ntok={len(op.outputs[0].token_ids)} text={op.outputs[0].text[:160]!r}", flush=True)
    assert len(op.outputs[0].token_ids) > 0

    # Mixed batch: greedy + probabilistic (temp=0.7 top_p=0.9) + probabilistic (temp=1.0 top_k=50)
    mixed_sps = [
        SamplingParams(temperature=0.0, max_tokens=32),
        SamplingParams(temperature=0.7, top_p=0.9, max_tokens=32, seed=42),
        SamplingParams(temperature=1.0, top_k=50, max_tokens=32, seed=99),
    ]
    om = llm.generate(chat_prompts, mixed_sps)
    for i, o in enumerate(om):
        print(f"DFLY_MIXED_{i} ntok={len(o.outputs[0].token_ids)} text={o.outputs[0].text[:120]!r}", flush=True)
        assert len(o.outputs[0].token_ids) > 0

    # 5. VL Image + Probabilistic Sampling together!
    ovp = llm.generate(
        {"prompt": img_chat, "multi_modal_data": {"image": img}},
        SamplingParams(temperature=0.7, top_p=0.9, max_tokens=24, seed=77),
    )[0]
    print(f"DFLY_VL_PROB ntok={len(ovp.outputs[0].token_ids)} text={ovp.outputs[0].text[:120]!r}", flush=True)
    assert len(ovp.outputs[0].token_ids) > 0

    print("SMOKE_DFLY_VL_PROB_PASSED", flush=True)


if __name__ == "__main__":
    main()
