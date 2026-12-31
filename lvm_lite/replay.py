"""Verify an ADE20K run offline or decode its predictions with only the VQGAN."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import ADE_SHA256, verify_ade
from .model import load_tokenizer, model_spec
from .tasks.ade import ade_confusion, ade_labels, ade_metrics
from .tasks.metrics import image_metrics


def audit(folder):
    """Check the complete run, including ordered queries and segmentation counts."""
    folder = Path(folder)
    report = json.loads((folder / "result.json").read_text())
    if report["task"] not in ("ade20k-d", "ade20k-g") or report["scale"] not in ("1b", "3b"):
        raise ValueError("Expected an ADE20K run with a supported model")
    expected = [f"ADE_val_{i:08d}.jpg" for i in range(1, 2001)]
    if report["count"] != 2000 or report["queries"] != expected:
        raise ValueError("Expected all 2,000 validation names in order")
    if report.get("dataset_sha256", ADE_SHA256) != ADE_SHA256:
        raise ValueError("Unexpected evaluation file digest")
    spec = model_spec(report["scale"])
    for key in ("llm", "vq"):
        for field in ("sha256", "repo", "revision"):
            if report["checkpoints"][key][field] != spec[key][field]:
                raise ValueError(f"Unexpected {key} checkpoint {field}")
    path = folder / "generated_codes.npy"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != report["code_digest"]:
            raise ValueError("Prediction file digest mismatch")
    codes = np.load(path, allow_pickle=False)
    if codes.shape != (2000, 256) or codes.dtype != np.uint16 or codes.max() >= 8192:
        raise ValueError("Invalid visual codes")
    stats = {"scale": report["scale"], "task": report["task"], "verified_grids": len(codes)}
    if report["task"] == "ade20k-d":
        hist = np.load(folder / "confusion.npy", allow_pickle=False)
        if hist.dtype != np.int64 or hist.shape != (151, 151) or hist.sum() != 487666546:
            raise ValueError("Unexpected confusion matrix")
        scores = ade_metrics(hist)
        if scores["scored_pixels"] != 448102043 or scores["classes_in_union"] != 150:
            raise ValueError("Invalid foreground pixel or class count")
        for key, value in scores.items():
            if not np.isclose(report[key], value, atol=1e-12, rtol=1e-12):
                raise ValueError(f"Stored {key} differs from the confusion matrix")
        stats.update(scores)
    return codes, stats


@torch.inference_mode()
def render(tokenizer, codes, task, root, output, *, weights=None):
    """Restore PNGs and recompute scores. The supplied codes are already sampled."""
    output, root = Path(output), Path(root)
    pred = output / "pred"
    output.mkdir(parents=True, exist_ok=False)
    pred.mkdir()
    hist = np.zeros((151, 151), dtype=np.int64)
    masks = task == "ade20k-d"
    reference = root / ("annotations" if masks else "images") / "validation"
    generated, targets = [], []
    for start in range(0, len(codes), 8):
        batch = torch.from_numpy(codes[start : start + 8].astype(np.int64))
        pixels = tokenizer.decode(batch)
        for index, frame in enumerate(pixels, start=start + 1):
            stem = f"ADE_val_{index:08d}"
            destination = pred / (stem + ".png")
            target = reference / (stem + (".png" if masks else ".jpg"))
            if masks:
                with Image.open(target) as f:
                    ids = np.array(f)
                values = ade_labels(frame, ids.shape)
                hist += ade_confusion(ids, values)
            else:
                values = (frame.clamp(0, 1).movedim(0, -1) * 255).byte().cpu().numpy()
            Image.fromarray(values).save(destination, compress_level=1)
            generated.append(destination)
            targets.append(target)
    result = {"count": len(codes), "task": task, "device": str(tokenizer.device)}
    if masks:
        np.save(output / "confusion.npy", hist, allow_pickle=False)
        result.update(ade_metrics(hist))
    if weights is not None and len(codes) >= 2:
        result.update(image_metrics(generated, targets, weights, device=tokenizer.device))
    (output / "replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Decode into this new directory")
    parser.add_argument("--root", type=Path, help="Validated ADEChallengeData2016 root")
    parser.add_argument("--vq-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--inception", type=Path, help="Recompute FID using this verified network")
    parser.add_argument(
        "--limit", type=int, default=0, help="Decode a prefix, 0 selects all images"
    )
    args = parser.parse_args(argv)
    codes, stats = audit(args.run)
    print(json.dumps(stats, indent=2))
    if args.output is None:
        if args.root or args.inception or args.limit or args.vq_dir:
            parser.error("Decoding requires --output")
        return
    if not args.root or not 0 <= args.limit <= len(codes) or args.output.exists():
        parser.error("Supply --root, a new --output directory and a limit from 0 to 2000")
    verify_ade(args.root)
    tok = load_tokenizer(
        model_spec(stats["scale"]), device=args.device, vq_dir=args.vq_dir, offline=args.offline
    )
    result = render(
        tok,
        codes[: args.limit or None],
        stats["task"],
        args.root,
        args.output,
        weights=args.inception,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
