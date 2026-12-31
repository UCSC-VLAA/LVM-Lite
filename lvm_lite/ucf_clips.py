"""Create one verified 16-frame clip per UCF-101 split 1 test video."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .ucf101 import LIST_SHA256, check_videos


def sample_indices(length: int, rng: np.random.RandomState) -> list[int]:
    """Reconstruct the one-segment sampler, including the short-video branch."""
    if length < 1:
        raise ValueError("A video must contain at least one frame")
    if length <= 64:
        steps = length // 4
        points = np.linspace(0, length, num=steps)
        points = np.pad(points, (0, 16 - steps), constant_values=length)
        return np.clip(points, 0, length - 1).astype(np.int64).tolist()
    end = int(rng.randint(64, length))
    start = end - 64
    points = np.linspace(start, end, num=16)
    return np.clip(points, start, end - 1).astype(np.int64).tolist()


def read_names(path: Path) -> list[str]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LIST_SHA256:
        raise ValueError("Expected the ordered test01 list from lvm_lite.ucf101")
    return raw.decode("ascii").splitlines()


def clip_record(name: str, reader, rng: np.random.RandomState, *, decode: bool = False) -> dict:
    length = len(reader)
    indices = sample_indices(length, rng)
    if len(indices) != 16 or not 0 <= min(indices) <= max(indices) < length:
        raise ValueError(f"Invalid frame indices for {name}")
    if decode:
        reader.seek(0)
        frames = reader.get_batch(indices)
        if len(frames.shape) != 4 or frames.shape[0] != 16 or frames.shape[-1] != 3:
            raise ValueError(f"Unexpected Decord batch for {name} with shape {frames.shape}")
    return {"path": name, "length": length, "indices": indices}


def encode_manifest(records: list[dict], seed: int) -> bytes:
    doc = {
        "split_sha256": LIST_SHA256,
        "seed": seed,
        "rng": "numpy.random.RandomState",
        "prompt_frames": 5,
        "clips": records,
    }
    return (json.dumps(doc, separators=(",", ":")) + "\n").encode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="UCF-101 class directories")
    parser.add_argument("--list", required=True, type=Path, help="Ordered split 1 test manifest")
    parser.add_argument("--output", required=True, type=Path, help="New JSON file")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--decode", action="store_true", help="Read each 16-frame batch with Decord"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    names = read_names(args.list)
    check_videos(args.root, names, decode=False)
    try:
        from decord import VideoReader, cpu
    except ImportError:
        parser.error("Install decord==0.6.0 to read UCF-101 videos")
    rng = np.random.RandomState(args.seed)
    records = []
    for name in names:
        reader = VideoReader(str(args.root / name), num_threads=1, ctx=cpu(0))
        records.append(clip_record(name, reader, rng, decode=args.decode))
    data = encode_manifest(records, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(data)
    print(json.dumps({"clips": len(records), "sha256": hashlib.sha256(data).hexdigest()}))


if __name__ == "__main__":
    main()
