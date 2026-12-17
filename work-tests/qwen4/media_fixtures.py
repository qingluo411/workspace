"""Synthesize stills and timed MJPEG clips for local Qwen4 verification."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def green_clip(path, frames=4, fps=2):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (224, 224)
    )
    try:
        assert writer.isOpened()
        for _ in range(frames):
            writer.write(np.full((224, 224, 3), (0, 240, 0), dtype=np.uint8))
    finally:
        writer.release()


def make(dest):
    dest.mkdir()
    for color in ("red", "blue"):
        Image.new("RGB", (224, 224), color).save(dest / f"{color}.png")
    green_clip(dest / "green.avi")


def extended(dest):
    Image.new("RGB", (384, 192), "blue").save(dest / "wide.jpg")
    for frames, fps in ((1, 1), (3, 2), (8, 4), (9, 4)):
        green_clip(dest / f"green-{frames}.avi", frames, fps)


if __name__ == "__main__":
    make(Path(sys.argv[1]))
