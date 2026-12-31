"""Download pinned scoring networks without leaving partial files in the cache."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def verify(stream, expected):
    """Check the opened bytes and rewind so a scorer can read the same file."""
    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
        raise ValueError(f"Unexpected checkpoint SHA-256 for {Path(stream.name).name}")
    stream.seek(0)


def prepare(path, url, expected, *, max_bytes=None):
    path = Path(path)
    if path.exists():
        with path.open("rb") as stream:
            verify(stream, expected)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with urlopen(url, timeout=90) as response, staged.open("wb") as dest:
            while block := response.read(1 << 20):
                if max_bytes is not None and dest.tell() + len(block) > max_bytes:
                    raise ValueError(f"Oversized checkpoint download for {path.name}")
                dest.write(block)
        with staged.open("rb") as stream:
            verify(stream, expected)
        staged.replace(path)
    return path
