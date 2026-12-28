"""Recover local recording assets from the shared slide PDF and 30-second demo."""
from pathlib import Path

import fitz
import imageio_ffmpeg
from PIL import Image


def prepare():
    for folder in ("cache", "slides/proof", "demo_frames", "recordings"):
        Path(folder).mkdir(parents=True, exist_ok=True)
    with fitz.open("deliverables/CS415_Slides.pdf") as slides:
        for i, page in enumerate(slides, 1):
            image = page.get_pixmap(matrix=fitz.Matrix(1280 / page.rect.width, 720 / page.rect.height))
            image.save(f"slides/proof/{i}.png")

    # Each example has three seconds of typing followed by seven seconds of output.
    video = imageio_ffmpeg.read_frames("deliverables/Demo.mp4")
    try:
        meta = next(video)
        targets = {}
        for start, key in zip((0, 10, 20), "abc"):
            offsets = [(str(i), (i + 0.5) * 0.222) for i in range(10)]
            for label, seconds in offsets + [("input", 2.6), ("output", 6.5)]:
                index = round((start + seconds) * meta["fps"])
                targets[index] = f"demo_frames/{key}-{label}.png"
        for index, raw in enumerate(video):
            if index in targets:
                Image.frombytes("RGB", meta["size"], raw).save(targets.pop(index))
        if targets:
            raise ValueError("Demo ended before all example frames could be read")
    finally:
        video.close()


if __name__ == "__main__":
    prepare()
