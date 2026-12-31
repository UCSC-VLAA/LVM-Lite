"""Read visual prompts in RGB and export silent, browser-compatible MP4s."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

IMAGES = {".png", ".webp", ".jpg", ".jpeg"}


def read_frames(path, indices):
    """Read zero-based positions. Image folders use lexicographic filename order."""
    import cv2

    path = Path(path)
    indices = list(indices)
    if not indices or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError("Supply non-negative integer frame indices")
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir() or path.suffix.lower() in IMAGES:
        files = (
            sorted(f for f in path.iterdir() if f.is_file() and f.suffix.lower() in IMAGES)
            if path.is_dir()
            else [path]
        )
        if max(indices) >= len(files):
            raise ValueError(f"Found {len(files)} images, requested frame {max(indices)}")
        frames = []
        for i in indices:
            with Image.open(files[i]) as im:
                frames.append(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
    else:
        from decord import VideoReader, cpu

        reader = VideoReader(str(path), num_threads=1, ctx=cpu(0))
        if max(indices) >= len(reader):
            raise ValueError(f"Found {len(reader)} frames, requested frame {max(indices)}")
        frames = reader.get_batch(indices).asnumpy()
    return np.stack([cv2.resize(x, (256, 256), interpolation=cv2.INTER_LINEAR) for x in frames])


def write_video(output, frames, fps):
    """Write a new file without publishing incomplete output."""
    import imageio_ffmpeg

    output = Path(output)
    if output.suffix.lower() != ".mp4" or not math.isfinite(fps) or not 0 < fps <= 120:
        raise ValueError("Use an .mp4 output and an FPS in (0, 120]")
    if output.exists():
        raise FileExistsError(output)
    if frames.dtype != np.uint8 or frames.shape[1:] != (256, 256, 3) or not len(frames):
        raise ValueError("Expected RGB uint8 frames of shape [T,256,256,3]")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        file = Path(tmp) / "out.mp4"
        stream = imageio_ffmpeg.write_frames(
            str(file),
            (256, 256),
            fps=fps,
            codec="libx264",
            pix_fmt_out="yuv420p",
            output_params=["-movflags", "+faststart", "-threads", "2"],
        )
        try:
            next(stream)
            for frame in frames:
                stream.send(np.ascontiguousarray(frame))
        finally:
            stream.close()
        from decord import VideoReader

        if not file.exists() or len(VideoReader(str(file), num_threads=1)) != len(frames):
            raise IOError("Failed to encode all MP4 frames")
        output.hardlink_to(file)
