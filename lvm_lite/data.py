"""Verify ADEChallengeData2016 evaluation images and original single-channel labels."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

# Support images identified from the appendix illustration for each direction.
SUPPORT = {"ade20k-d": "ADE_train_00006336.jpg", "ade20k-g": "ADE_train_00017378.jpg"}
ADE_SHA256 = "06acf1e628d6dcf765a8a4536ff860a82e15c12059a4fbbe97ca1fb6b20c4379"


def verify_ade(root, *, exact=True):
    """Validate every official validation pair and both example training pairs.

    Hash the original bytes in D, G support order, then validation order.
    Within each pair the JPEG precedes the unmodified label PNG.
    """
    root = Path(root)
    names = [f"ADE_val_{i:08d}.jpg" for i in range(1, 2001)]
    actual = sorted(p.name for p in (root / "images/validation").glob("ADE*.jpg"))
    if actual != names:
        raise ValueError(
            f"Expected the 2,000 validation JPEGs in numeric order, found {len(actual)}"
        )
    digest = hashlib.sha256()
    counts = np.zeros(151, dtype=np.int64)
    for split, files in (("training", SUPPORT.values()), ("validation", names)):
        for name in files:
            rgb = root / "images" / split / name
            mask = root / "annotations" / split / (rgb.stem + ".png")
            with Image.open(rgb) as image, Image.open(mask) as label:
                image.load()
                ids = np.array(label)
                if (
                    image.size != label.size
                    or ids.ndim != 2
                    or ids.dtype != np.uint8
                    or ids.max() > 150
                ):
                    raise ValueError(f"Unexpected ADE image or original label IDs for {name}")
                if split == "validation":
                    counts += np.bincount(ids.ravel(), minlength=151)
            digest.update(rgb.read_bytes())
            digest.update(mask.read_bytes())
    if exact and digest.hexdigest() != ADE_SHA256:
        raise ValueError("Evaluation images differ from the recorded ADEChallengeData2016 files")
    return {
        "pairs": len(names),
        "sha256": digest.hexdigest(),
        "all_pixels": int(counts.sum()),
        "foreground_pixels": int(counts[1:].sum()),
        "classes": int(np.count_nonzero(counts[1:])),
    }


ARCHIVE_SHA256 = "7ff1be44964418441f542a7cc1e1a650e7dc0fc275f5d23252bc9bbdbc977b29"
ARCHIVE_URL = "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip"


def download_ade(root):
    """Cache the verified evaluation subset without retaining the full training set."""
    from ._weights import prepare

    root = Path(root)
    if root.exists():
        return verify_ade(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as work:
        archive = Path(work) / "ADEChallengeData2016.zip"
        prepare(archive, ARCHIVE_URL, ARCHIVE_SHA256, max_bytes=2 * 1024**3)
        return extract_ade(archive, root)


def extract_ade(archive, root):
    """Stage only the two demonstrations and validation pairs from the official ZIP."""
    from zipfile import ZipFile

    root = Path(root)
    if root.exists():
        raise FileExistsError("Choose a new directory for the evaluation subset")
    root.parent.mkdir(parents=True, exist_ok=True)
    with Path(archive).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the official ADEChallengeData2016 ZIP")
        source.seek(0)
        with TemporaryDirectory(dir=root.parent) as work, ZipFile(source) as data:
            temp = Path(work) / "ADEChallengeData2016"
            val = [f"ADE_val_{i:08d}.jpg" for i in range(1, 2001)]
            for split, names in (("training", SUPPORT.values()), ("validation", val)):
                for folder, ext in (("images", ".jpg"), ("annotations", ".png")):
                    target = temp / folder / split
                    target.mkdir(parents=True)
                    for name in names:
                        path = target / Path(name).with_suffix(ext)
                        member = path.relative_to(work).as_posix()
                        path.write_bytes(data.read(member))
            report = verify_ade(temp)
            temp.rename(root)
    return report
