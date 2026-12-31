"""Native-resolution semantic labels and two explicitly separated ADE20K metrics."""

import numpy as np
import torch
from torch.nn import functional as F

from ..palette import ade_colors


def ade_labels(pixels, shape):
    """Nearest squared RGB palette distance. Equal colors select the first ID."""
    if pixels.shape != (3, 256, 256) or not torch.isfinite(pixels).all():
        raise ValueError("Expected finite 256-pixel RGB output")
    rgb = pixels.float().clamp(0, 1).permute(1, 2, 0).reshape(-1, 3) * 255
    colors = torch.as_tensor(ade_colors(), device=pixels.device, dtype=rgb.dtype)
    # Nearest-neighbor resize commutes with this pixelwise classification.
    labels = []
    for q in rgb.split(16384):
        distances = ((q[:, None] - colors[None]) ** 2).sum(2)
        labels.append(distances.argmin(dim=1))
    pred = torch.cat(labels).view(1, 1, 256, 256).float()
    return F.interpolate(pred, size=shape, mode="nearest")[0, 0].byte().cpu().numpy()


def ade_confusion(target, prediction):
    """Record all raw IDs, including 0 and 150. Rows are ground truth."""
    if target.ndim != 2 or target.shape != prediction.shape:
        raise ValueError("Labels must be matching single-channel images")
    for array in (target, prediction):
        if array.dtype.kind not in "iu" or not array.size or array.min() < 0 or array.max() > 150:
            raise ValueError("Expected unshifted integer ADE20K IDs in 0..150")
    ids = target.astype(np.int32) * 151 + prediction
    return np.bincount(ids.ravel(), minlength=151**2).reshape(151, 151)


def ade_metrics(hist):
    """Foreground IoU and a separate reconstruction of the historical evaluator."""
    if hist.shape != (151, 151) or np.any(hist < 0):
        raise ValueError("Expected a raw 151-by-151 confusion matrix")
    # The original code passed raw IDs directly to a 150-class evaluator.
    # This counts 0 as a category and excludes ID 150 on both axes.
    old = hist[:150, :150]
    tp = old.diagonal()
    union = old.sum(0) + old.sum(1) - tp
    present = old.sum(1) > 0
    legacy = float(np.mean(tp[present] / union[present])) if present.any() else None
    # Foreground scores exclude GT 0 only. Predicting void is still a miss.
    clean = hist.copy()
    clean[0] = 0
    hits = clean.diagonal()[1:]
    unions = (clean.sum(0) + clean.sum(1))[1:] - hits
    valid = unions > 0
    if not valid.any():
        raise ValueError("No foreground pixels")
    return {
        "legacy_miou": legacy,
        "legacy_classes": int(present.sum()),
        "miou": float((hits[valid] / unions[valid]).mean()),
        "classes_in_union": int(valid.sum()),
        "pixel_accuracy": float(hits.sum() / clean.sum()),
        "scored_pixels": int(clean.sum()),
        "void_predictions_on_valid": int(clean[1:, 0].sum()),
    }
