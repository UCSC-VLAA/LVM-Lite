"""Prepare the official UCF-101 test videos and a deterministic clip list."""

import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np

from .ucf101 import URL as SPLIT_URL
from .ucf101 import manifest, read_split
from .ucf_clips import encode_manifest, sample_indices

URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101.rar"
SIZE = 6_932_971_618
RAR_SHA = "ca8dfadb4c891cb11316f94d52b6b0ac2a11994e67a0cae227180cd160bd8e55"
FILES_SHA = "1bcb69905ccd4179f7479cef89fdd1d27314a1fe8d020538673350ebee05a4ee"
CLIPS_SHA = "d9faf3fb911edbc1fa531c8791e8eae38b3ff8760f169ec29e7f0ee3b6366e46"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_archive(target):
    """Retrieve disjoint ranges with short retries and verify the whole file."""
    if target.is_file():
        if digest(target) != RAR_SHA:
            raise ValueError("UCF101.rar checksum mismatch")
        return
    with TemporaryDirectory(dir=target.parent) as tmp:
        partial = Path(tmp) / "partial.rar"
        with partial.open("wb") as f:
            f.truncate(SIZE)

        def fetch(start):
            stop = min(SIZE, start + 64 * 1024 * 1024)
            req = Request(
                URL, headers={"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
            )
            for attempt in range(5):
                try:
                    with urlopen(req, timeout=90) as r, partial.open("r+b") as f:
                        if (
                            r.status != 206
                            or r.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{SIZE}"
                        ):
                            raise OSError(
                                "Official server did not return the requested range. Supply --archive instead."
                            )
                        f.seek(start)
                        while f.tell() < stop:
                            block = r.read(min(1024**2, stop - f.tell()))
                            if not block:
                                raise OSError("incomplete range")
                            f.write(block)
                    return
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)

        with ThreadPoolExecutor(6) as pool:
            starts = range(0, SIZE, 64 * 1024 * 1024)
            for i, _ in enumerate(pool.map(fetch, starts), 1):
                if i % 10 == 0:
                    print(f"UCF-101 archive {i}/{len(starts)} chunks", flush=True)
        if digest(partial) != RAR_SHA:
            raise ValueError("Unexpected UCF-101 archive digest")
        partial.rename(target)


def extract(archive, root, names):
    import libarchive

    if digest(archive) != RAR_SHA:
        raise ValueError("Expected the official UCF101.rar")
    remaining = set(names)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "UCF-101"
        with libarchive.file_reader(str(archive)) as data:
            for entry in data:
                name = entry.pathname.replace(chr(92), "/").removeprefix("UCF-101/")
                if name not in remaining:
                    continue
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    for block in entry.get_blocks():
                        f.write(block)
                remaining.remove(name)
        if remaining:
            raise ValueError(f"Missing {len(remaining)} test videos in archive")
        stage.rename(root)


def prepare(work, root=None, archive=None, split=None, workers=4):
    from decord import VideoReader, cpu

    work = Path(work)
    work.mkdir(exist_ok=True, parents=True)
    if split is None and (work / "splits.zip").is_file():
        split = work / "splits.zip"
    if split:
        raw = Path(split).read_bytes()
    else:
        with urlopen(SPLIT_URL, timeout=60) as response:
            raw = response.read(2**20)
    names = read_split(raw)
    if not (work / "splits.zip").exists():
        (work / "splits.zip").write_bytes(raw)
    if root is None:
        root = work / "UCF-101"
        if not root.exists():
            if archive is None:
                archive = work / "UCF101.rar"
                download_archive(archive)
            extract(archive, root, names)
    root = Path(root)

    def inspect(name):
        path = root / name
        sha = digest(path)
        reader = VideoReader(str(path), num_threads=1, ctx=cpu(0))
        return sha, len(reader)

    records = []
    hashes = []
    rng = np.random.RandomState(42)
    with ThreadPoolExecutor(workers) as pool:
        for name, (sha, length) in zip(names, pool.map(inspect, names), strict=True):
            records.append(dict(path=name, length=length, indices=sample_indices(length, rng)))
            hashes.append(f"{sha}  {name}\n")
    filelist = "".join(hashes).encode("ascii")
    clips = encode_manifest(records, 42)
    if hashlib.sha256(filelist).hexdigest() != FILES_SHA:
        raise ValueError("Video bytes differ from official split 1")
    if hashlib.sha256(clips).hexdigest() != CLIPS_SHA:
        raise ValueError("Clip manifest differs. Check the Decord version.")
    for name, content in (
        ("test01.txt", manifest(names)),
        ("clips.json", clips),
        ("files.sha256", filelist),
    ):
        dst = work / name
        if dst.exists() and dst.read_bytes() != content:
            raise FileExistsError(f"Conflicting file: {dst}")
        dst.write_bytes(content)
    print(
        f"Verified {len(records)} UCF-101 videos and 60,528 indices. Clip SHA-256 {CLIPS_SHA}",
        flush=True,
    )
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--root", type=Path, help="Existing UCF-101 folder containing class folders")
    src.add_argument("--archive", type=Path, help="Original UCF101.rar")
    src.add_argument("--download", action="store_true", help="Obtain the original archive from UCF")
    p.add_argument(
        "--split", type=Path, help="Local official split ZIP. If omitted, fetch it from UCF"
    )
    args = p.parse_args()
    prepare(args.work, args.root, args.archive, args.split)


if __name__ == "__main__":
    main()
