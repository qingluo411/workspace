import numpy as np
from PIL import Image
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = "/data/models/Hy4-flash-Mix"


def main():
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    img_b = Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=np.uint8))
    # structured video: a white square moving right on black background
    frames = np.zeros((6, 64, 96, 3), dtype=np.uint8)
    for i in range(6):
        x = 8 + i * 12
        frames[i, 20:44, x : x + 12] = 255

    filler = " hello world" * 320
    prompt = "Hello <image> world" + filler
    n_tok = len(tok.encode(prompt.replace("<image>", "")))
    print("TEXT_TOKENS_EST", n_tok, flush=True)

    llm = LLM(
        model=MODEL,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        block_size=256,
        gpu_memory_utilization=0.90,
        enforce_eager=True,
        enable_prefix_caching=True,
        limit_mm_per_prompt={"image": 1, "video": 1},
    )
    sp = SamplingParams(temperature=0.0, max_tokens=4)

    o1 = llm.generate({"prompt": prompt, "multi_modal_data": {"image": img}}, sp)[0]
    print("IMG1", list(o1.outputs[0].token_ids), "cached", o1.num_cached_tokens, flush=True)
    o2 = llm.generate({"prompt": prompt, "multi_modal_data": {"image": img}}, sp)[0]
    print("IMG2", list(o2.outputs[0].token_ids), "cached", o2.num_cached_tokens, flush=True)
    o3 = llm.generate({"prompt": prompt, "multi_modal_data": {"image": img_b}}, sp)[0]
    print("IMGB", list(o3.outputs[0].token_ids), "cached", o3.num_cached_tokens, flush=True)

    # text-only prefix baseline
    ttext = "hello world" * 320
    t1 = llm.generate({"prompt": ttext}, sp)[0]
    t2 = llm.generate({"prompt": ttext}, sp)[0]
    print("TXT1", list(t1.outputs[0].token_ids), "cached", t1.num_cached_tokens, flush=True)
    print("TXT2", list(t2.outputs[0].token_ids), "cached", t2.num_cached_tokens, flush=True)

    v1 = llm.generate(
        {"prompt": "Describe <video> please", "multi_modal_data": {"video": (frames, {"fps": 24.0})}},
        SamplingParams(temperature=0.0, max_tokens=8),
    )[0]
    print("VIDEO_SQ", list(v1.outputs[0].token_ids), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
