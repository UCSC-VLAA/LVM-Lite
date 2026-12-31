"""FID and optional Inception Score for paired evaluation directories.

Match the original torch-fidelity feature extractor, RGB conversion, image
resolution and ten-way score split. Compute FID in float64 with a factorized
covariance formula so rank-deficient samples need no diagonal perturbation.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .._weights import prepare, verify

INCEPTION_URL = (
    "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/"
    "weights-inception-2015-12-05-6726825d.pth"
)
INCEPTION_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def prepare_inception(path):
    """Fetch and verify once during CPU preparation. Scoring never downloads."""
    return prepare(path, INCEPTION_URL, INCEPTION_SHA256)


def frechet_distance(first, second):
    """FID from N x D features, including singular sample covariances.

    For centered, normalized feature matrices A and B the covariance matrices
    are A.T @ A and B.T @ B. The sum of singular values of A @ B.T is the
    trace of the square root of their product. Use QR factors for tall inputs.
    """

    def factors(x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Expected at least two finite feature vectors")
        mu = x.mean(axis=0)
        centered = (x - mu) / np.sqrt(len(x) - 1)
        if len(centered) > centered.shape[1]:
            centered = np.linalg.qr(centered, mode="r")
        return mu, centered

    m, a = factors(first)
    n, b = factors(second)
    if m.shape != n.shape:
        raise ValueError("Feature dimensions differ")
    trace = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    value = (m - n) @ (m - n) + (a * a).sum() + (b * b).sum() - 2 * trace
    if not np.isfinite(value) or value < -1e-6:
        raise ArithmeticError("Invalid Fréchet distance")
    return max(0.0, float(value))


def _paths(source):
    if isinstance(source, (str, Path)):
        root = Path(source)
        if not root.is_dir():
            raise NotADirectoryError(root)
        source = (p for p in root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    paths = sorted(map(Path, source))
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate files in metric input")
    return paths


def _rgb(path):
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1)


@torch.inference_mode()
def image_metrics(generated, reference, weights, *, device="cpu", isc=False):
    """Score native images in sorted order. Each argument is a directory or path list.

    Inception Score is omitted for sets smaller than the original ten splits.
    Never compare small-set FID or IS to numbers for the entire benchmark.
    """
    generated, reference = _paths(generated), _paths(reference)
    if len(generated) != len(reference) or len(generated) < 2:
        raise ValueError("FID needs equal-size evaluation sets of at least two images")
    with Path(weights).open("rb") as stream:
        verify(stream, INCEPTION_SHA256)
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

    score_is = isc and len(generated) >= 10
    layers = ["2048", "logits_unbiased"] if score_is else ["2048"]
    extractor = (
        FeatureExtractorInceptionV3(
            "inception-v3-compat", layers, feature_extractor_weights_path=str(weights)
        )
        .eval()
        .to(device)
    )

    def features(paths, collect_logits):
        # Batch equal native sizes only. torch-fidelity performs its own resize.
        groups = defaultdict(list)
        for i, path in enumerate(paths):
            with Image.open(path) as image:
                groups[image.size].append(i)
        vectors = [None] * len(paths)
        logits = [None] * len(paths) if collect_logits else []
        for (width, height), indices in groups.items():
            step = max(1, min(32, 8_000_000 // (height * width)))
            for start in range(0, len(indices), step):
                ids = indices[start : start + step]
                batch = torch.stack([_rgb(paths[i]) for i in ids])
                parts = extractor(batch.to(device))
                for i, row in zip(ids, parts[0].cpu().split(1), strict=True):
                    vectors[i] = row
                if collect_logits:
                    for i, row in zip(ids, parts[1].cpu().split(1), strict=True):
                        logits[i] = row
        return torch.cat(vectors).numpy(), logits

    fake, logits = features(generated, score_is)
    real, _ = features(reference, False)
    result = {"fid": frechet_distance(fake, real), "count": len(generated)}
    if score_is:
        from torch_fidelity.metric_isc import isc_features_to_metric

        score = isc_features_to_metric(torch.cat(logits), splits=10, shuffle=True, rng_seed=2020)
        result.update(is_mean=score["inception_score_mean"], is_std=score["inception_score_std"])
    return result
