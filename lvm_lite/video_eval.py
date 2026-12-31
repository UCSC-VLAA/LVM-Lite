"""Run, resume or audit the UCF-101 split 1 video prediction benchmark."""

import argparse
import gc
import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import transformers
from PIL import Image

from .fast_decode import FastDecoder
from .fvd import I3D, I3D_SHA256, fvd, prepare_i3d
from .model import load_model, load_tokenizer, model_spec, resolve_checkpoint
from .ucf_data import CLIPS_SHA, FILES_SHA, digest, prepare
from .video import decode_frames, encode_frames, get_device
from .video_io import read_frames, write_video
from .video_is import C3D_SHA256, C3DScorer, inception_stats, prepare_c3d

TOTAL = 3783
PROTOCOL = "ucf101-test01-v1"
FIELDS = {"real": 400, "pred": 400, "c3d": 101}


def jpeg95(frames):
    """Reproduce the historical JPEG intermediate without writing 121k files."""
    result = np.empty_like(frames)
    for i, frame in enumerate(frames):
        with io.BytesIO() as buf:
            Image.fromarray(frame).save(buf, format="JPEG", quality=95)
            buf.seek(0)
            with Image.open(buf) as image:
                result[i] = np.asarray(image.convert("RGB"))
    return result


def _save(path, writer):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _json(path, data):
    raw = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    _save(path, lambda f: f.write(raw))


def _files(folder, start):
    return tuple(folder / f"{start:05d}.{suffix}" for suffix in ("json", "npz", "npy"))


def _read(folder, config_sha, start, n, check_codes):
    marker, features, codes = _files(folder, start)
    info = json.loads(marker.read_text())
    if (
        info["config_sha256"] != config_sha
        or info["start"] != start
        or info["count"] != n
        or digest(features) != info["features_sha256"]
    ):
        raise ValueError(f"Invalid or mismatched batch {start}")
    if check_codes:
        if digest(codes) != info["codes_sha256"]:
            raise ValueError(f"Corrupt code grid file at batch {start}")
        values = np.load(codes, allow_pickle=False)
        if values.dtype != np.uint16 or values.shape != (n, 16, 256) or values.max() >= 8192:
            raise ValueError("Invalid saved VQ codes")
    with np.load(features, allow_pickle=False) as data:
        logits = {k: data[k] for k in FIELDS}
    for k, width in FIELDS.items():
        a = logits[k]
        if a.shape != (n, width) or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {k} logits at {start}")
    return info, logits


def _record(folder, config_sha, start, grids, logits, counters, elapsed):
    marker, features, codes = _files(folder, start)
    _save(codes, lambda f: np.save(f, grids, allow_pickle=False))
    _save(features, lambda f: np.savez_compressed(f, **logits))
    info = dict(
        start=start,
        count=len(grids),
        config_sha256=config_sha,
        codes_sha256=digest(codes),
        features_sha256=digest(features),
        affected_images=counters[1],
        replaced_tokens=counters[0],
        elapsed_s=round(elapsed, 3),
    )
    _json(marker, info)
    return info


def _identity(scale):
    spec = model_spec(scale)
    return dict(
        protocol=PROTOCOL,
        scale=scale,
        clips_sha256=CLIPS_SHA,
        files_sha256=FILES_SHA,
        llm_sha256=spec["llm"]["sha256"],
        vq_sha256=spec["vq"]["sha256"],
        i3d_sha256=I3D_SHA256,
        c3d_sha256=C3D_SHA256,
        prompt_frames=5,
        predicted_frames=11,
        jpeg_quality=95,
        temperature=1.0,
        top_k=100,
        batch_seed="42 + first zero-based row",
        legacy_zero=True,
    )


def _metrics(data, protocol):
    count = len(data["c3d"])
    metrics = {}
    if count >= 2:
        metrics["fvd16"] = fvd(data["real"], data["pred"], protocol=protocol)
        metrics["is_whole"] = inception_stats(data["c3d"], 1)[0]
    if count >= 10:
        metrics["is10"], metrics["is10_std"] = inception_stats(data["c3d"], 10)
    return metrics


def _prefix_diagnostic(data, cfg, manifest):
    """Measure the effect of taking the first 2,048 rows without changing feature extraction."""
    if cfg["count"] != TOTAL or digest(manifest) != CLIPS_SHA:
        raise ValueError(
            "The prefix diagnostic requires a full run and official seed-42 clips.json"
        )
    clips = json.loads(Path(manifest).read_text())["clips"]
    count = 2048
    classes = {clip["path"].split("/")[0] for clip in clips[:count]}
    if len(clips) != TOTAL or len(classes) != 54:
        raise ValueError("Unexpected prefix coverage")
    return {
        "diagnostic_only": True,
        "count": count,
        "class_count": len(classes),
        "selection": "first 2048 rows of testlist01, without reordering",
        "fvd_protocol": cfg["fvd_protocol"],
        "metrics": _metrics({k: v[:count] for k, v in data.items()}, cfg["fvd_protocol"]),
    }


def _settings(folder):
    """Verify the same immutable run metadata for both scoring and clip replay."""
    raw = (folder / "settings.json").read_bytes()
    cfg = json.loads(raw)
    if cfg.get("scale") not in ("1b", "3b") or any(
        cfg.get(k) != v for k, v in _identity(cfg["scale"]).items()
    ):
        raise ValueError("Unexpected model, split or protocol")
    count, size = cfg.get("count"), cfg.get("batch_size")
    if type(count) is not int or not 1 <= count <= TOTAL or type(size) is not int or size < 1:
        raise ValueError("Invalid sample count or batch size")
    if cfg.get("fvd_protocol") not in ("google", "stylegan-v"):
        raise ValueError("Unexpected FVD protocol")
    return cfg, hashlib.sha256(raw).hexdigest()


def rescore(folder, *, check_codes=False, diagnose_manifest=None):
    """Verify batch order, identity and digests. Compute metrics once across all rows."""
    folder = Path(folder)
    cfg, config_sha = _settings(folder)
    size, count = cfg["batch_size"], cfg["count"]
    batches = []
    features = []
    for i in range(0, count, size):
        report, part = _read(folder, config_sha, i, min(size, count - i), check_codes)
        batches.append(report)
        features.append(part)
    data = {k: np.concatenate([f[k] for f in features]) for k in FIELDS}
    metrics = _metrics(data, cfg["fvd_protocol"])
    extra = {}
    if diagnose_manifest is not None:
        extra["prefix_diagnostic"] = _prefix_diagnostic(data, cfg, diagnose_manifest)
    return dict(
        settings=cfg,
        settings_sha256=config_sha,
        full_split=count == TOTAL,
        batches=len(batches),
        sampled_tokens=count * 11 * 256,
        **{k: sum(x[k] for x in batches) for k in ("replaced_tokens", "affected_images")},
        batch_seconds=round(sum(x["elapsed_s"] for x in batches), 3),
        features_sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in data.items()},
        metrics=metrics,
        **extra,
    )


def predict(model, decoder, observed, seed, progress=None):
    """Only observed pixels enter this function. Never encode the reference future."""
    if observed.shape[1:] != (5, 256, 256, 3) or observed.dtype != np.uint8:
        raise ValueError("Expected exactly five RGB prompt frames per clip")
    b = len(observed)
    prompt = encode_frames(model, observed.reshape(-1, 256, 256, 3)).reshape(b, 1280)
    torch.manual_seed(seed)
    extra = dict(on_progress=progress) if isinstance(decoder, FastDecoder) else {}
    future = decoder.generate_codes(
        prompt, num_images=11, top_k=100, temperature=1.0, do_sample=True, **extra
    )
    return torch.cat((prompt, future), dim=1).reshape(b, 16, 256)


def _score(model, grids, refs, i3d, c3d, pool, chunk):
    parts = {k: [] for k in FIELDS}
    for i in range(0, len(grids), chunk):
        batch = grids[i : i + chunk]
        real = np.stack(list(pool.map(jpeg95, refs[i : i + chunk])))
        parts["real"].append(i3d(real))
        fake = decode_frames(model, batch).reshape(len(batch), 16, 256, 256, 3)
        prediction = np.stack(list(pool.map(jpeg95, fake)))
        parts["pred"].append(i3d(prediction))
        parts["c3d"].append(c3d(prediction))
    return {k: np.concatenate(v) for k, v in parts.items()}


@torch.inference_mode()
def evaluate(args, root, records, scale, size, i3d, c3d):
    out = args.output / scale
    out.mkdir(parents=True, exist_ok=True)
    device = args.device
    spec = model_spec(scale)
    model = load_model(
        spec, device=device, llm_dir=args.llm_dir, vq_dir=args.vq_dir, offline=args.offline
    )
    model.legacy_zero = True
    decoder = FastDecoder(model) if args.backend == "fast" else model
    cfg = {
        **_identity(scale),
        "count": len(records),
        "batch_size": size,
        "metric_batch": args.metric_batch,
        "device": device,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "dtype": str(next(model.llm.parameters()).dtype),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "backend": args.backend,
        "fvd_protocol": args.fvd_protocol,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    config_path = out / "settings.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != cfg:
            raise ValueError("Settings differ from existing run. Use a fresh output directory.")
    elif any(out.iterdir()):
        raise FileExistsError("Expected empty run directory")
    else:
        _json(config_path, cfg)
    config_sha = digest(config_path)
    print(json.dumps(cfg), flush=True)

    def load(row):
        return read_frames(root / row["path"], row["indices"])

    def progress(done, total):
        if done % 512 == 0 or done == total:
            print(f"{scale} offset {start} sampled {done}/{total} tokens per clip", flush=True)

    checked = False
    with ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(records), size):
            t = time.monotonic()
            rows = records[start : start + size]
            if _files(out, start)[0].is_file():
                _read(out, config_sha, start, len(rows), True)
                print(f"Verified existing batch {start}", flush=True)
                continue
            refs = np.stack(list(pool.map(load, rows)))
            if not checked and isinstance(decoder, FastDecoder):
                parity = decoder.check(encode_frames(model, refs[0, :5]).reshape(1, -1))
                _json(out / f"parity-{start:05d}.json", parity)
                print("HF parity", parity, flush=True)
                checked = True
            before = model.replaced_tokens, model.affected_images
            grids = predict(model, decoder, refs[:, :5].copy(), 42 + start, progress)
            counters = (model.replaced_tokens - before[0], model.affected_images - before[1])
            logits = _score(model, grids, refs, i3d, c3d, pool, args.metric_batch)
            stored = grids.cpu().numpy().astype(np.uint16)
            info = _record(out, config_sha, start, stored, logits, counters, time.monotonic() - t)
            _read(out, config_sha, start, len(rows), True)
            print(
                f"{scale} saved {start + len(rows)}/{len(records)} in {info['elapsed_s']}s, replacements {counters}",
                flush=True,
            )
            del refs, grids
    result = rescore(out, check_codes=True)
    _json(out / "result.json", result)
    print(json.dumps(result, allow_nan=False), flush=True)


def render_clip(folder, index, path, *, device="cpu", vq_dir=None, offline=False):
    """Replay a stored 16-frame VQ prediction using only the shared tokenizer."""
    folder = Path(folder)
    cfg, config_sha = _settings(folder)
    if not 0 <= index < cfg["count"]:
        raise ValueError("Clip index outside this run")
    size = cfg["batch_size"]
    start = index // size * size
    _read(folder, config_sha, start, min(size, cfg["count"] - start), True)
    grids = np.load(_files(folder, start)[2], allow_pickle=False)[index - start]
    tokenizer = load_tokenizer(
        model_spec(cfg["scale"]), device=device, vq_dir=vq_dir, offline=offline
    )
    frames = decode_frames(tokenizer, torch.from_numpy(grids.astype("int64")))
    write_video(path, frames, fps=6)


def main(argv=None, *, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--work", type=Path, default=Path("data/ucf101"))
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--download", action="store_true", help="Fetch official data and both detectors"
    )
    src.add_argument("--root", type=Path, help="Existing UCF-101 directory")
    src.add_argument("--archive", type=Path, help="Local official UCF101.rar")
    p.add_argument("--split", type=Path, help="Local official split ZIP")
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Check the data, detectors and models without generation",
    )
    p.add_argument("--model", choices=["1b", "3b", "both"], default="both")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--backend", choices=["fast", "hf"], default="fast")
    p.add_argument("--batch-size", type=int, help="Override per-model sizes")
    p.add_argument("--metric-batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="Debug first N videos. Default 0 for all.")
    p.add_argument("--fvd-protocol", choices=["google", "stylegan-v"], default="google")
    p.add_argument("--output", type=Path, default=Path("outputs/ucf101"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--llm-dir", type=Path)
    p.add_argument("--vq-dir", type=Path)
    p.add_argument(
        "--rescore", type=Path, help="Audit a run directory and recompute scores offline"
    )
    p.add_argument(
        "--check-codes", action="store_true", help="Also require and check saved .npy files"
    )
    p.add_argument("--render", type=Path, help="Run directory with saved codes to replay")
    p.add_argument("--index", type=int, default=0, help="Zero-based test-list row for --render")
    p.add_argument("--mp4", type=Path, help="New preview file for --render")
    p.add_argument(
        "--diagnose-2048",
        action="store_true",
        help="With --rescore, also report the first 2,048 rows using --work/clips.json",
    )
    args = p.parse_args(argv)
    if args.diagnose_2048 and not args.rescore:
        p.error("--diagnose-2048 requires --rescore on a completed full split")
    if args.render:
        if args.rescore or not args.mp4:
            p.error("Use --render with --mp4 and without --rescore")
        render_clip(
            args.render,
            args.index,
            args.mp4,
            device=get_device(args.device),
            vq_dir=args.vq_dir,
            offline=args.offline,
        )
        return
    if args.rescore:
        manifest = args.work / "clips.json" if args.diagnose_2048 else None
        result = rescore(args.rescore, check_codes=args.check_codes, diagnose_manifest=manifest)
        if (args.rescore / "result.json").is_file():
            saved = json.loads((args.rescore / "result.json").read_text())
            for key in (set(saved) | set(result)) - {"prefix_diagnostic", "metrics"}:
                if key not in saved or key not in result or saved[key] != result[key]:
                    raise ValueError(f"Stored run differs at {key}")
            metrics = saved.get("metrics")
            if (
                not isinstance(metrics, dict)
                or metrics.keys() != result["metrics"].keys()
                or not all(
                    np.isclose(v, metrics[k], atol=1e-5, rtol=1e-6)
                    for k, v in result["metrics"].items()
                )
            ):
                raise ValueError("Stored scores differ from recomputed metrics")
        print(json.dumps(result, indent=2))
        return
    if (
        not 0 <= args.limit <= TOTAL
        or min(args.workers, args.metric_batch) < 1
        or (args.batch_size is not None and args.batch_size < 1)
    ):
        p.error("Check sample limit, worker count and batch sizes")
    if args.llm_dir and args.model == "both":
        p.error("Choose one model with --llm-dir")
    if args.download and args.offline:
        p.error("Remove --download for offline runs")
    work = args.work
    if args.offline and not args.split and not (work / "splits.zip").is_file():
        p.error("Provide the split ZIP with --split")
    if not (args.download or args.root or args.archive or (work / "UCF-101").is_dir()):
        p.error("Prepare the data with --download, --root or --archive")
    args.device = get_device(args.device)
    scales = ["1b", "3b"] if args.model == "both" else [args.model]
    if args.prepare_only or args.download:
        # Fail before a multi-GB dataset transfer if checkpoint access is missing.
        for scale in scales:
            resolve_checkpoint(model_spec(scale)["llm"], args.llm_dir, offline=args.offline)
        resolve_checkpoint(model_spec(scales[0])["vq"], args.vq_dir, offline=args.offline)
    root = prepare(work, args.root, args.archive, args.split, args.workers)
    files = work / "i3d.tar.gz", work / "c3d.pt"
    if not args.download and not all(f.is_file() for f in files):
        p.error("Provide i3d.tar.gz and c3d.pt under --work or use --download")
    prepare_i3d(files[0])
    prepare_c3d(files[1])
    if args.prepare_only:
        print("Verified all video data, model files and detectors.")
        return
    i3d = I3D(files[0], args.device, protocol=args.fvd_protocol)
    c3d = C3DScorer(files[1], args.device)
    records = json.loads((work / "clips.json").read_text())["clips"][: args.limit or TOTAL]
    for scale in scales:
        size = args.batch_size or 1
        if (
            args.batch_size is None
            and args.device == "cuda"
            and torch.cuda.mem_get_info()[0] >= 70 * 1024**3
        ):
            size = 64 if scale == "1b" else 32
        evaluate(args, root, records, scale, size, i3d, c3d)
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
