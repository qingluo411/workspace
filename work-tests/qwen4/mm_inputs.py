"""Construct deterministic local visual inputs using the checkpoint's own processor."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor


def run(root):
    model = os.environ.get("Q_MODEL", "/data/models/Qwen4-35B-A3B")
    processor = AutoProcessor.from_pretrained(
        model, trust_remote_code=True, local_files_only=True
    )
    red = Image.new("RGB", (128, 96), (255, 0, 0))
    blue = Image.new("RGB", (96, 160), (0, 0, 255))
    for label, images, n in [
        ("red", [red], 0),
        ("blue", [blue], 0),
        ("both", [red, blue], 0),
        ("frames4", [], 4),
        ("frames8", [], 8),
    ]:
        parts = [{"type": "image", "image": x} for x in images]
        if n:
            frames = np.stack(
                [
                    np.array(red if i < n // 2 else blue.resize(red.size))
                    for i in range(n)
                ]
            )
            parts.append({"type": "video", "video": frames})
        question = (
            "Name the dominant color in each image, in order. Reply only with color names."
            if images
            else "Which color appears first in this video, red or blue? Reply with one word."
        )
        parts.append({"type": "text", "text": question})
        messages = [{"role": "user", "content": parts}]
        kwargs = {"videos_kwargs": {"do_sample_frames": False}} if n else {}
        data = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            reasoning_effort="off",
            processor_kwargs=kwargs,
        )
        fields = {
            k: v.cpu().contiguous()
            for k, v in data.items()
            if isinstance(v, torch.Tensor)
        }
        ids = fields["input_ids"][0]
        grid = fields["video_grid_thw" if n else "image_grid_thw"]
        c = json.loads((Path(model) / "config.json").read_text())
        types = torch.zeros_like(ids, dtype=torch.int32)
        for i, key in enumerate(["image_token_id", "video_token_id"], 1):
            types[ids == c[key]] = i
        assert int((types > 0).sum()) == int(grid.prod(-1).sum() // 4)
        fields["mm_token_type_ids"] = types[None]
        torch.save(fields, root / f"{label}.pt")
        print(
            label,
            len(ids),
            grid.tolist(),
            int((types > 0).sum()),
            {k: tuple(v.shape) for k, v in fields.items()},
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
