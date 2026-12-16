"""Synthesize lossless stills and a four-frame MJPEG clip for the file-based entry point."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def make(dest):
    dest.mkdir()
    for color in ("red", "blue"):
        Image.new("RGB", (224, 224), color).save(dest / f"{color}.png")
    writer = cv2.VideoWriter(
        str(dest / "green.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 2, (224, 224)
    )
    try:
        assert writer.isOpened()
        for _ in range(4):
            writer.write(np.full((224, 224, 3), (0, 240, 0), dtype=np.uint8))
    finally:
        writer.release()


if __name__ == "__main__":
    make(Path(sys.argv[1]))
