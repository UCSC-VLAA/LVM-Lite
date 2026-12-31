"""Audit official Kinetics-600 and Something-Something V2 validation metadata."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

TXT_SHA = "a7655b88dbf768659b491ef6ae9ebf42883b3c831f1bd27747196ed667c74535"
CSV_SHA = "4c5e920336e73d991a63305ebf6b1f9036ee50283bfc1a7d53c684f55c1ddfab"
ZIP_SHA = "8e9859f2862c3626dd1cd013dbc0bccccc12ab48d7c18812e3f302988d6f2c0c"
VAL_SHA = "fbdd69ac72b40b9e3ed3aaf484e1575777152565caed693b0ced2d4959fd3958"
CLIP = re.compile(r"[A-Za-z0-9_-]{11}_(\d{6})_(\d{6})\.mp4")


def verified(raw, digest):
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Metadata differs from the pinned SHA-256 {digest}")
    return raw


def parse_listing(lines):
    """Parse the recursive directory listing without counting directory names."""
    if not lines or lines[0] != "val:":
        raise ValueError("Expected val: header")
    labels, headers, names = [], [], []
    for line in lines[1:]:
        if not line.strip():
            continue
        if line.startswith("val/") and line.endswith(":"):
            headers.append(line[4:-1])
        elif not headers:
            labels.append(line)
        else:
            m = CLIP.fullmatch(line)
            if not m or int(m[2]) <= int(m[1]):
                raise ValueError("Invalid video filename in Kinetics listing")
            names.append(line)
    if not headers or labels != headers or len(set(labels)) != len(labels):
        raise ValueError("Inconsistent validation class sections")
    if not names or len(names) != len(set(names)):
        raise ValueError("Missing or duplicate clips")
    return names, len(labels)


def kinetics(txt, csv_file=None):
    lines = verified(txt.read_bytes(), TXT_SHA).decode().splitlines()
    names, classes = parse_listing(lines)
    report = {
        "txt_sha256": TXT_SHA,
        "lines": len(lines),
        "classes": classes,
        "empty_or_whitespace_lines": sum(not line.strip() for line in lines),
        "unique_clips": len(names),
        "unique_youtube_ids": len({s[:11] for s in names}),
        "matches_paper_count": len(names) == 31593,
    }
    if csv_file:
        data = verified(csv_file.read_bytes(), CSV_SHA)
        rows = list(csv.DictReader(io.StringIO(data.decode())))
        files = {
            f"{r['youtube_id']}_{int(r['time_start']):06d}_{int(r['time_end']):06d}.mp4"
            for r in rows
        }
        report.update(
            incomplete_csv_sha256=CSV_SHA,
            csv_rows=len(rows),
            csv_unique_clips=len(files),
            csv_and_txt_shared_clips=len(files.intersection(names)),
        )
    return names, report


def something(zip_file):
    with ZipFile(io.BytesIO(verified(zip_file.read_bytes(), ZIP_SHA))) as archive:
        raw = verified(archive.read("labels/validation.json"), VAL_SHA)
        records = json.loads(raw)
        ids = [r["id"] for r in records]
        distinct = set(ids)
        if len(ids) != 24777 or len(distinct) != len(ids):
            raise ValueError("Expected 24,777 unique validation IDs")
        for split in ("train", "test"):
            rows = json.loads(archive.read(f"labels/{split}.json"))
            if any(r["id"] in distinct for r in rows):
                raise ValueError(f"Validation IDs overlap with {split}")
    return [i + ".webm" for i in ids], {
        "archive_sha256": ZIP_SHA,
        "validation_sha256": VAL_SHA,
        "unique_ids": len(distinct),
        "templates": len({r["template"] for r in records}),
        "train_or_test_overlap": 0,
        "matches_paper_count": len(ids) == 24777,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinetics-txt", type=Path, help="CVD Foundation val.txt")
    parser.add_argument("--kinetics-csv", type=Path, help="Optional incomplete val.csv")
    parser.add_argument("--ssv2-zip", type=Path, help="Qualcomm labels ZIP")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if not (args.ssv2_zip or args.kinetics_txt) or (args.kinetics_csv and not args.kinetics_txt):
        parser.error("Provide --ssv2-zip or --kinetics-txt. The CSV is only for comparison.")
    results = {}
    if args.kinetics_txt:
        results["k600"] = kinetics(args.kinetics_txt, args.kinetics_csv)
    if args.ssv2_zip:
        results["ssv2"] = something(args.ssv2_zip)
    args.output.mkdir(exist_ok=False, parents=True)
    reports = {}
    for key, (names, report) in results.items():
        manifest = ("\n".join(names) + "\n").encode("ascii")
        report["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
        (args.output / f"{key}-val.txt").write_bytes(manifest)
        reports[key] = report
    summary = json.dumps(reports, indent=2)
    (args.output / "metadata.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
