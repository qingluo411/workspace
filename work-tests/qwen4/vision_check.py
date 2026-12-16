"""Check all 333 visual parameters against independent official CPU features."""

import os
import sys
import time
from pathlib import Path

import torch
from compare import metrics
from vllm_cl.qwen4.vision import VisionEncoder, media_positions


def run(root, device):
    if device == "dlc":
        torch.dlc.set_device(0)
    enc = VisionEncoder(os.environ["Q_MODEL"], device)
    for f in sorted((root.parent / "M10-inputs-00").glob("*.pt")):
        data = torch.load(f, weights_only=True)
        ref = torch.load(root.parent / "R1-mm-00" / f.name, weights_only=True)
        pos, delta = media_positions(
            data["mm_token_type_ids"][0].tolist(),
            data.get("image_grid_thw", ()),
            data.get("video_grid_thw", ()),
        )
        assert (
            torch.equal(pos, ref["positions"][:, 0]) and delta == ref["delta"].item()
        ), f.name
        video = "video_grid_thw" in data
        a = time.monotonic()
        out = enc(
            data["pixel_values_videos" if video else "pixel_values"],
            data["video_grid_thw" if video else "image_grid_thw"],
        ).cpu()
        print(
            f.stem,
            tuple(out.shape),
            metrics(out, ref["features"]),
            time.monotonic() - a,
            flush=True,
        )
        torch.save({"features": out, "positions": pos, "delta": delta}, root / f.name)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
