"""One-shot ADE20K and Cityscapes prompts with optional shared VQ codes."""

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image

# Original Cityscapes label IDs, not contiguous training IDs. RGB values match
# the Cityscapes class definitions and the experiment's TensorFlow color map.
# Copyright 2018 The TensorFlow Authors. Adapted under Apache-2.0.
# https://github.com/tensorflow/models/blob/master/research/deeplab/utils/get_dataset_colormap.py
CITY_COLORS = np.array(
    [
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (0, 0, 0),
        (111, 74, 0),
        (81, 0, 81),
        (128, 64, 128),
        (244, 35, 232),
        (250, 170, 160),
        (230, 150, 140),
        (70, 70, 70),
        (102, 102, 156),
        (190, 153, 153),
        (180, 165, 180),
        (150, 100, 100),
        (150, 120, 90),
        (153, 153, 153),
        (153, 153, 153),
        (250, 170, 30),
        (220, 220, 0),
        (107, 142, 35),
        (152, 251, 152),
        (70, 130, 180),
        (220, 20, 60),
        (255, 0, 0),
        (0, 0, 142),
        (0, 0, 70),
        (0, 60, 100),
        (0, 0, 90),
        (0, 0, 110),
        (0, 80, 100),
        (0, 0, 230),
        (119, 11, 32),
    ],
    dtype=np.uint8,
)
TASKS = ("ade20k-d", "ade20k-g", "cityscapes-d", "cityscapes-g")


@dataclass(frozen=True)
class Episode:
    task: str
    support: tuple[Path, Path]
    queries: list[tuple[Path, Path]]

    @property
    def generation(self):
        return self.task.endswith("-g")

    def inputs(self):
        """Sequence of (path, is_mask) items, excluding each query's target."""
        rgb, mask = self.support
        pair = [(rgb, False), (mask, True)]
        yield from reversed(pair) if self.generation else pair
        for query in self.queries:
            yield query[int(self.generation)], self.generation


def episode(task, root, support=None, limit=0):
    """Build a stable train/val split. A filename pins the demonstration."""
    if task not in TASKS or limit < 0:
        raise ValueError(f"Expected a task in {TASKS} and a nonnegative limit")
    root = Path(root)
    ade = task.startswith("ade20k")

    def pairs(train):
        if ade:
            split = "training" if train else "validation"
            folder = root / "images" / split
            for image in sorted(folder.glob("ADE*.jpg")):
                yield image, root / "annotations" / split / (image.stem + ".png")
        else:
            split = "train" if train else "val"
            for image in sorted((root / "leftImg8bit" / split).glob("*/*_leftImg8bit.png")):
                name = image.name.removesuffix("_leftImg8bit.png") + "_gtFine_labelIds.png"
                yield image, root / "gtFine" / split / image.parent.name / name

    train = list(pairs(True))
    val = list(pairs(False))
    if not train or not val:
        raise ValueError("Expected training and validation images in the original dataset layout")
    if support is not None:
        train = [pair for pair in train if pair[0].name == support]
        if len(train) != 1:
            raise ValueError("Supply one unique training image filename for --support")
    elif ade:
        # The original used os.listdir order. Sort before shuffling for portability.
        random.Random(42).shuffle(train)
    if limit:
        val = val[:limit]
    for _, label in [train[0], *val]:
        if not label.is_file():
            raise FileNotFoundError(label)
    return Episode(task, train[0], val)


def palette(task):
    if task.startswith("ade20k"):
        from ..palette import ade_colors

        return ade_colors()
    # Raw ID 255 (license plate) is black. Rows 34..255 are ignored labels.
    return np.pad(CITY_COLORS, ((0, 256 - len(CITY_COLORS)), (0, 0)))


def _pixels(path, is_mask, colors):
    with Image.open(path) as image:
        if is_mask:
            ids = np.array(image.resize((256, 256), Image.Resampling.NEAREST))
            if ids.ndim != 2 or ids.dtype != np.uint8 or ids.max() >= len(colors):
                raise ValueError(f"Expected original, single-channel label IDs in {path.name}")
            array = colors[ids]
        else:
            array = np.array(image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))
    return torch.from_numpy(array).permute(2, 0, 1).float().div_(255)


def _fingerprint(model, dataset, colors):
    """Bind cached grids to all inputs, preprocessing, palette, and VQ weights."""
    vq_id = getattr(model, "vq_sha256", None)
    if not vq_id:
        raise ValueError("Caching requires the verified tokenizer SHA-256")
    digest = hashlib.sha256(f"lvm-v1|{vq_id}|{dataset.task}".encode())
    digest.update(colors.tobytes())
    for path, _ in dataset.inputs():
        digest.update(path.name.encode())
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def _check_codes(codes, total):
    if codes.shape != (total, 256) or codes.dtype != np.uint16 or codes.max() >= 8192:
        raise ValueError("Invalid cached visual token grid")


@torch.inference_mode()
def _codes(model, dataset, code_cache, batch_size):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    colors = palette(dataset.task)
    entries = list(dataset.inputs())
    path = None
    if code_cache is not None:
        fingerprint = _fingerprint(model, dataset, colors)
        path = Path(code_cache) / f"{dataset.task}-{fingerprint}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                codes = saved["codes"]
                _check_codes(codes, len(entries))
                if saved["fingerprint"].item() != fingerprint:
                    raise ValueError("Wrong cache metadata")
                return torch.from_numpy(codes.astype(np.int64)), path

    batch_size = min(batch_size, 8)
    chunks = []
    for start in range(0, len(entries), batch_size):
        batch = entries[start : start + batch_size]
        images = torch.stack([_pixels(p, mask, colors) for p, mask in batch])
        codes = model.encode(images.to(model.device))
        if (
            codes.shape != (len(batch), 256)
            or codes.dtype not in (torch.int32, torch.int64)
            or codes.min() < 0
            or codes.max() >= 8192
        ):
            raise ValueError("Invalid tokenizer output")
        chunks.append(codes.cpu().long())
        if start % (batch_size * 50) == 0 and len(entries) >= 100:
            print(f"{dataset.task} encoded {start + len(batch)}/{len(entries)}", flush=True)
    grids = torch.cat(chunks)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            with tmp.open("wb") as f:
                np.savez(f, codes=grids.numpy().astype(np.uint16), fingerprint=fingerprint)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return grids, path


def prepare_codes(model, task, root, code_cache, *, support=None, limit=0, batch_size=8):
    """Run the tokenizer once. Both 1B and 3B can reuse the same prepared grids."""
    if code_cache is None:
        raise ValueError("Provide a cache directory")
    data = episode(task, root, support, limit)
    grids, path = _codes(model, data, code_cache, batch_size)
    return {
        "task": task,
        "support": data.support[0].name,
        "count": len(data.queries),
        "cache": str(path),
        "grids": len(grids),
    }


def iter_prompts(model, task, root, *, support=None, limit=0, batch_size=8, code_cache=None):
    """Yield raw [B,768] prompt IDs on the model device plus RGB and mask paths."""
    data = episode(task, root, support, limit)
    grids, _ = _codes(model, data, code_cache, batch_size)
    demo = grids[:2].reshape(1, 512)
    for i in range(0, len(data.queries), batch_size):
        pairs = data.queries[i : i + batch_size]
        query = grids[i + 2 : i + 2 + len(pairs)]
        ids = torch.cat((demo.expand(len(pairs), -1), query), dim=1)
        yield ids.to(model.device), [p[0] for p in pairs], [p[1] for p in pairs]
