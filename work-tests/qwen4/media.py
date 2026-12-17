"""Offline local images or pre-sampled short video, then generation on TYD."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch


def video_input(frames, fps):
    """Preserve the capture timeline while meeting Qwen4's two-frame minimum."""
    import math

    from transformers.video_utils import VideoMetadata

    count = len(frames)
    if not 1 <= count <= 8 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("provide 1-8 frames and a valid frame rate")
    indices = list(range(count))
    # The processor pads odd tails later but rejects T=1 in the earlier resize.
    # Repeat the same source index so the sole temporal patch is still at 0 s.
    if count == 1:
        frames = frames.repeat(2, axis=0)
        indices.append(0)
    metadata = VideoMetadata(total_num_frames=count, fps=fps, frames_indices=indices)
    return {"type": "video", "video": frames}, {
        "videos_kwargs": {"do_sample_frames": False, "video_metadata": [metadata]}
    }


def prepare(dest):
    from PIL import Image
    from transformers import AutoProcessor
    from vllm_cl.qwen4.vision import VisionEncoder

    p = argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", nargs="+", type=Path)
    source.add_argument("--video", type=Path)
    p.add_argument("--question", required=True)
    p.add_argument("--steps", type=int, default=32)
    args = p.parse_args(sys.argv[2:])
    model = os.environ["Q_MODEL"]
    if args.steps < 1 or args.steps > 4095:
        raise ValueError("output length must be in 1..4095")
    parts = []
    options = {}
    if args.images:
        for path in args.images:
            with Image.open(path) as f:
                parts.append({"type": "image", "image": f.convert("RGB")})
    else:
        import cv2
        import numpy as np

        path = args.video.resolve(strict=True)
        video = cv2.VideoCapture(str(path))
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
            frames = []
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if len(frames) >= 8:
                    raise ValueError("provide a clip with at most 8 frames")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            video.release()
        if not frames or not fps > 0:
            raise ValueError("video has no frames or missing frame rate")
        video_part, options = video_input(np.stack(frames), fps)
        parts.append(video_part)
    parts.append({"type": "text", "text": args.question})
    processor = AutoProcessor.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )
    data = processor.apply_chat_template(
        [{"role": "user", "content": parts}],
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        reasoning_effort="off",
        processor_kwargs=options,
    )
    ids = data["input_ids"]
    grid_key = "image_grid_thw" if args.images else "video_grid_thw"
    if ids.shape[1] + args.steps > 4096:
        raise ValueError("visual prompt and output exceed 4096 tokens")
    config = json.loads((Path(model) / "config.json").read_text())
    types = torch.zeros_like(ids, dtype=torch.int32)
    for i, key in enumerate(["image_token_id", "video_token_id"], 1):
        types[ids == config[key]] = i
    fields = {"input_ids": ids, "mm_token_type_ids": types, grid_key: data[grid_key]}
    grid = data[grid_key]
    assert int((types > 0).sum()) == int(grid.prod(-1).sum() // 4)
    print("native input", ids.shape[1], "grid", grid.tolist(), flush=True)
    torch.dlc.set_device(0)
    features = VisionEncoder(model, "dlc")(
        data["pixel_values" if args.images else "pixel_values_videos"], grid
    ).cpu()
    torch.save(
        {"fields": fields, "features": features, "steps": args.steps},
        dest / "prompt.pt",
    )


def generate(model, args):
    from vllm_cl.qwen4.vision import visual_prompt

    from vllm import SamplingParams

    values = torch.load(args.run / "prompt.pt", map_location="cpu", weights_only=True)
    prompt, extra = visual_prompt(values["fields"], values["features"])
    params = SamplingParams(temperature=0, max_tokens=values["steps"], extra_args=extra)
    result = model.generate([prompt], params, use_tqdm=False)[0]
    assert list(result.prompt_token_ids) == prompt["prompt_token_ids"]
    item = result.outputs[0]
    (args.run / "answer.json").write_text(
        json.dumps(
            {
                "ids": list(item.token_ids),
                "text": item.text,
                "finish_reason": item.finish_reason,
            },
            ensure_ascii=False,
        )
    )
    print("answer", item.text, flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
