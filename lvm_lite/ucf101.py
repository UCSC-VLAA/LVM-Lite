"""Prepare the UCF-101 split 1 test list and optionally check local videos."""

import argparse
import hashlib
import io
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"
ARCHIVE_SHA256 = "5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27"
LIST_SHA256 = "ef9f6cd3fa26e969d61b8dd72c1ebdcb3f477cdece02ef6c3a92f674c75fb040"


def read_split(archive: bytes) -> list[str]:
    """Verify the official ZIP before accessing any member. Preserve filename case."""
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Unrecognized UCF-101 split archive. Check the source and SHA-256.")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        test = z.read("ucfTrainTestlist/testlist01.txt").decode("ascii").splitlines()
        train = z.read("ucfTrainTestlist/trainlist01.txt").decode("ascii").splitlines()
    train_names = {row.split()[0] for row in train}
    if len(train_names) != 9537 or train_names.intersection(test):
        raise ValueError("Unexpected training split or train/test overlap")
    if len(test) != 3783 or len(set(test)) != 3783 or len({s.split("/")[0] for s in test}) != 101:
        raise ValueError("Unexpected test split")
    if hashlib.sha256(manifest(test)).hexdigest() != LIST_SHA256:
        raise ValueError("Test list differs from the expected ordered split")
    return test


def manifest(names: list[str]) -> bytes:
    return ("\n".join(names) + "\n").encode("ascii")


def check_videos(root: Path, names: list[str], decode: bool) -> None:
    """Check every listed AVI. Decoding checks length without selecting a clip."""
    missing = []
    for name in names:
        video = root / name
        if not video.is_file() or video.stat().st_size == 0:
            missing.append(name)
    if missing:
        raise ValueError(f"{len(missing)} missing or empty files, including {missing[:3]}")

    if decode:
        for name in names:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-f",
                    "avi",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=nb_read_frames",
                    "-of",
                    "csv=p=0",
                    str((root / name).resolve()),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            count = result.stdout.strip()
            if result.returncode or result.stderr or not count.isdigit() or int(count) < 16:
                raise ValueError(f"Cannot decode at least 16 frames cleanly in {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="Original recognition splits ZIP")
    source.add_argument("--download", action="store_true", help="Fetch split metadata from UCF")
    parser.add_argument(
        "--output", required=True, type=Path, help="New text file for the test list"
    )
    parser.add_argument("--root", type=Path, help="Check files below a local UCF-101 directory")
    parser.add_argument("--decode", action="store_true", help="Count decoded frames with ffprobe")
    args = parser.parse_args()
    if args.decode and not args.root:
        parser.error("--decode requires --root")
    if args.download:
        with urllib.request.urlopen(URL, timeout=30) as response:
            archive = response.read(1 << 20)
    else:
        archive = args.archive.read_bytes()
    names = read_split(archive)
    check = "manifest only"
    if args.root:
        check_videos(args.root, names, args.decode)
        check = "decoded at least 16 frames" if args.decode else "nonempty files"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(manifest(names))
    print(json.dumps(dict(split="test01", count=len(names), sha256=LIST_SHA256, checked=check)))


if __name__ == "__main__":
    main()
