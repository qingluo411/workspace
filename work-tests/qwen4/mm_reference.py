"""Independent Qwen4 conditional-generation reference and M-RoPE fixtures."""

import json
import sys
from pathlib import Path

import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf


@torch.inference_mode()
def run(source, dest):
    checkpoint = "/data/models/Qwen4-35B-A3B"
    net, info = hf.Qwen4MoeForConditionalGeneration.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    net.eval()
    print("load", str(info)[:350], flush=True)
    assert not any(
        info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    for f in sorted(source.glob("*.pt")):
        r = torch.load(f, weights_only=True)
        positions, delta = net.model.get_rope_index(
            r["input_ids"],
            r["mm_token_type_ids"],
            r.get("image_grid_thw"),
            r.get("video_grid_thw"),
            r["attention_mask"],
        )
        vid = "video_grid_thw" in r
        key = "pixel_values_videos" if vid else "pixel_values"
        grid = "video_grid_thw" if vid else "image_grid_thw"
        emb = net.model.visual(r[key].bfloat16(), grid_thw=r[grid]).pooler_output
        assert len(emb) == int((r["mm_token_type_ids"] > 0).sum())
        ids = net.generate(
            **r,
            do_sample=False,
            max_new_tokens=12,
            top_p=None,
            top_k=None,
            temperature=None,
        )
        tokens = ids[0, r["input_ids"].size(-1) :].tolist()
        torch.save(
            {"features": emb, "positions": positions, "delta": delta}, dest / f.name
        )
        (dest / f.with_suffix(".json").name).write_text(json.dumps(tokens))
        print(f.stem, tuple(emb.shape), delta.tolist(), tokens, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
