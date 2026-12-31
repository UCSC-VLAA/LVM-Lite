"""One-shot image synthesis and semantic segmentation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .ade import ade_confusion, ade_labels, ade_metrics
from .metrics import image_metrics
from .prompts import CITY_COLORS, episode, iter_prompts

# The 19 classes evaluated by Cityscapes, in original label ID space.
CITY_CLASSES = np.array([7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33])


def city_labels(pixels, shape):
    """Closest palette color in L1, followed by nearest-neighbor upsampling."""
    if pixels.shape != (3, 256, 256) or not torch.isfinite(pixels).all():
        raise ValueError("Expected finite 256-pixel RGB output")
    query = pixels.float().clamp(0, 1).movedim(0, -1).reshape(-1, 3) * 255
    palette = torch.as_tensor(CITY_COLORS, device=pixels.device, dtype=torch.float32)
    # Rows 34..255 repeat the color of row 0. argmin always picks the first.
    distances = (query[:, None] - palette[None]).abs().sum(dim=2)
    labels = distances.argmin(dim=1).view(1, 1, 256, 256).float()
    return F.interpolate(labels, size=shape, mode="nearest")[0, 0].byte().cpu().numpy()


def city_confusion(target, prediction):
    """Rows are ground truth. Predictions of void count as false negatives."""
    if target.shape != prediction.shape or target.ndim != 2:
        raise ValueError("Mismatched label maps")
    if not (np.isin(target, [*range(34), 255]).all() and np.isin(prediction, range(34)).all()):
        raise ValueError("Expected original Cityscapes label IDs")
    valid = np.isin(target, CITY_CLASSES)
    ids = target[valid].astype(np.int64) * 34 + prediction[valid]
    return np.bincount(ids, minlength=34**2).reshape(34, 34)


def city_metrics(hist):
    hits = hist.diagonal()[CITY_CLASSES]
    unions = (hist.sum(axis=0) + hist.sum(axis=1))[CITY_CLASSES] - hits
    present = unions > 0
    if not present.any():
        raise ValueError("No evaluable Cityscapes pixels")
    return {
        "miou": float(np.mean(hits[present] / unions[present])),
        "pixel_accuracy": float(hits.sum() / hist.sum()),
        "classes_in_union": int(present.sum()),
        "scored_pixels": int(hist.sum()),
    }


@torch.inference_mode()
def evaluate(
    model,
    task,
    root,
    output,
    *,
    support=None,
    limit=0,
    batch_size=8,
    seed=42,
    weights=None,
    code_cache=None,
    isc=False,
):
    """Generate one 256-token image per validation query and score if requested.

    Generation tasks use [mask, RGB, mask]. For segmentation use [RGB, mask,
    RGB]. Reference photos for FID are unresized, as in the original scripts.
    """
    ade = task.startswith("ade20k")
    classes = 151 if ade else 34
    data = episode(task, root, support, limit)
    out = Path(output)
    pred_dir = out / "pred"
    if (out / "result.json").exists() or (out / "confusion.npy").exists():
        raise FileExistsError("Choose a fresh output directory")
    pred_dir.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    hist = np.zeros((classes, classes), dtype=np.int64)
    generated, references = [], []
    batches = iter_prompts(
        model,
        task,
        root,
        support=support,
        limit=limit,
        batch_size=batch_size,
        code_cache=code_cache,
    )
    replaced = getattr(model, "replaced_tokens", 0)
    affected = getattr(model, "affected_images", 0)
    done = 0
    grids = []
    for ids, images, labels in batches:
        codes = model.generate_codes(ids, num_images=1, temperature=1.0, top_k=100, do_sample=True)
        grids.append(codes.cpu().numpy().astype(np.uint16))
        rendered = torch.cat([model.decode(chunk) for chunk in codes.split(8)])
        if rendered.shape != (len(images), 3, 256, 256) or not torch.isfinite(rendered).all():
            raise ValueError("Invalid generated images")
        for pixels, image, label in zip(rendered, images, labels, strict=True):
            destination = pred_dir / (image.stem + ".png")
            if data.generation:
                # torchvision ToPILImage multiplies by 255 then truncates.
                rgb = (pixels.clamp(0, 1).movedim(0, -1) * 255).byte().cpu().numpy()
                Image.fromarray(rgb).save(destination, compress_level=1)
                generated.append(destination)
                references.append(image)
            else:
                with Image.open(label) as mask:
                    target = np.array(mask)
                prediction = (ade_labels if ade else city_labels)(pixels, target.shape)
                hist += (ade_confusion if ade else city_confusion)(target, prediction)
                Image.fromarray(prediction).save(destination, compress_level=1)
                if ade:
                    generated.append(destination)
                    references.append(label)
        done += len(images)
        if done == len(images) or done == len(data.queries) or done % (batch_size * 5) == 0:
            print(f"{task} {done}/{len(data.queries)}", flush=True)
    np.save(out / "generated_codes.npy", np.concatenate(grids), allow_pickle=False)
    result = {
        "task": task,
        "count": len(data.queries),
        "support": data.support[0].name,
        "queries": [p.name for p, _ in data.queries],
        "seed": seed,
        "batch_size": batch_size,
        "temperature": 1.0,
        "top_k": 100,
        "prompt_tokens": 768,
        "generated_tokens": 256,
        "code_digest": hashlib.sha256((out / "generated_codes.npy").read_bytes()).hexdigest(),
        "nonvisual_policy": "legacy-zero" if getattr(model, "legacy_zero", False) else "error",
        "replaced_tokens": getattr(model, "replaced_tokens", 0) - replaced,
        "affected_images": getattr(model, "affected_images", 0) - affected,
    }
    if not data.generation:
        np.save(out / "confusion.npy", hist, allow_pickle=False)
        result.update(ade_metrics(hist) if ade else city_metrics(hist))
    if weights is not None and len(generated) >= 2:
        print(f"{task} extracting features for {len(generated)} pairs", flush=True)
        result.update(image_metrics(generated, references, weights, device=model.device, isc=isc))
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result
