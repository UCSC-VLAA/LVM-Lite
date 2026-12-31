"""Train a video prediction LoRA adapter on local clips or merge it for inference."""

import argparse
import hashlib
import json
import math
import random
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save
from torch import nn

from .model import OFFSET, TOKENS_PER_IMAGE, _validate_codes, load_model, model_spec

_FORMAT = "lvm-lite-qv-lora-v1"


def _base_metadata(model):
    if getattr(model, "_adapter_sha256", None):
        raise ValueError("An adapter has already been merged. Load a fresh base model")
    meta = {"format": _FORMAT}
    for name in ("llm_sha256", "vq_sha256"):
        digest = getattr(model, name, None)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Use load_model() with verified Llama and VQ checkpoints")
        meta[name] = digest
    return meta


def _targets(model, rank, alpha):
    if type(rank) is not int or rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Expected a positive integer rank and finite positive alpha")
    targets = {}
    for i, layer in enumerate(model.llm.model.layers):
        for name in ("q_proj", "v_proj"):
            parent = layer.self_attn
            linear = getattr(parent, name)
            if not isinstance(linear, nn.Linear) or rank > min(linear.weight.shape):
                raise ValueError("Expected unmodified linear layers with dimensions >= rank")
            targets[f"layers.{i}.self_attn.{name}"] = parent, name, linear
    return targets


class _LoRA(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        opts = {"device": base.weight.device, "dtype": torch.float32}
        self.a = nn.Parameter(torch.empty(rank, base.in_features, **opts))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, **opts))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x.float(), self.a), self.b)
        return self.base(x) + (self.scale * update).to(x.dtype)


def video_loss(model, codes, prompt_frames):
    """Teacher-forced cross entropy on future frames only. Codes are [B, T * 256]."""
    _validate_codes(codes)
    if type(prompt_frames) is not int or not 0 < prompt_frames * TOKENS_PER_IMAGE < codes.size(1):
        raise ValueError("Expected at least one prompt frame and one future frame")
    if codes.size(1) > model.llm.config.max_position_embeddings:
        raise ValueError("Clip exceeds the model context window")
    ids = codes.to(device=model.device, dtype=torch.long) + OFFSET
    target = ids[:, prompt_frames * TOKENS_PER_IMAGE :]
    # The last prompt token predicts the first future token. Skip the prompt
    # positions in the LM head instead of allocating a full prompt logits tensor.
    logits = model.llm(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=target.size(1)).logits
    return F.cross_entropy(logits.float().flatten(0, 1), target.reshape(-1))


def train_adapter(
    model,
    clips,
    output,
    *,
    prompt_frames=5,
    rank=8,
    alpha=16.0,
    lr=1e-4,
    gradient_checkpointing=False,
    log_every=0,
):
    """Run one AdamW step per raw-code batch and restore the original frozen base."""
    output = Path(output)
    if output.suffix != ".safetensors" or output.exists():
        raise ValueError("Choose a new .safetensors output path")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a positive finite learning rate")
    meta = _base_metadata(model)
    targets = _targets(model, rank, alpha)
    meta.update(rank=str(rank), alpha=str(alpha), prompt_frames=str(prompt_frames))
    model.vq.eval().requires_grad_(False)
    model.llm.eval().requires_grad_(False)
    params = {}
    try:
        for key, (parent, name, base) in targets.items():
            layer = _LoRA(base, rank, alpha)
            setattr(parent, name, layer)
            params[key + ".a"] = layer.a
            params[key + ".b"] = layer.b
        if gradient_checkpointing:
            # Frozen embeddings require non-reentrant checkpointing.
            model.llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.llm.train()
        optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0)
        fp16 = model.device.type == "cuda" and model.llm.dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=fp16, init_scale=1024)
        step = 0
        for step, codes in enumerate(clips, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = video_loss(model, codes, prompt_frames)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            if log_every and (step == 1 or step % log_every == 0):
                print(json.dumps({"step": step, "loss": loss.item()}), flush=True)
        if not step:
            raise ValueError("No training clips supplied")
        tensors = {key: value.detach().cpu() for key, value in params.items()}
        if not all(torch.isfinite(t).all() for t in tensors.values()):
            raise FloatingPointError("Nonfinite adapter weights")
        meta["steps"] = str(step)
        data = save(tensors, metadata=meta)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(data)
        return {"steps": step, "loss": loss.item(), "sha256": hashlib.sha256(data).hexdigest()}
    finally:
        if gradient_checkpointing:
            model.llm.gradient_checkpointing_disable()
        model.llm.eval()
        for parent, name, base in targets.values():
            setattr(parent, name, base)


@torch.no_grad()
def load_adapter(model, path, expected_sha256=None):
    """Validate a saved adapter, merge it into the loaded model once and return it."""
    metadata = _base_metadata(model)
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Adapter SHA-256 mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        if not metadata.items() <= meta.items():
            raise ValueError("Adapter format or base checkpoint SHA-256 mismatch")
        rank = int(meta.get("rank", "0"))
        alpha = float(meta.get("alpha", "0"))
        targets = _targets(model, rank, alpha)
        if set(file.keys()) != {key + suffix for key in targets for suffix in (".a", ".b")}:
            raise ValueError("Unexpected or missing adapter tensors")
        updates = []
        for key, (_, _, layer) in targets.items():
            a, b = file.get_tensor(key + ".a"), file.get_tensor(key + ".b")
            if (
                a.shape != (rank, layer.in_features)
                or b.shape != (layer.out_features, rank)
                or a.dtype != torch.float32
                or b.dtype != torch.float32
            ):
                raise ValueError(f"Invalid adapter shape or dtype for {key}")
            updates.append((layer.weight, a.to(model.device), b.to(model.device)))

    def merged(weight, a, b):
        return torch.addmm(weight.float(), b, a, alpha=alpha / rank).to(weight.dtype)

    # Check even the final cast to FP16 before touching any base parameter.
    # Recompute one update at a time to avoid holding all dense matrices.
    if not torch.stack([torch.isfinite(merged(*u)).all() for u in updates]).all():
        raise ValueError("Nonfinite merged adapter weights")
    for update in updates:
        update[0].copy_(merged(*update))
    model._adapter_sha256 = digest
    return model


def _read_manifest(path, prompt_frames, max_frames):
    records = []
    for line, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        indices = row.get("indices") if isinstance(row, dict) else None
        if (
            not isinstance(indices, list)
            or not isinstance(row.get("path"), str)
            or not row["path"]
            or not 0 < prompt_frames < len(indices) <= max_frames
            or any(type(i) is not int or i < 0 for i in indices)
            or indices != sorted(set(indices))
        ):
            raise ValueError(
                f"{path}:{line} needs a path and increasing frame indices spanning prompt and future"
            )
        clip = path.parent / row["path"]
        if not clip.exists():
            raise FileNotFoundError(clip)
        records.append((clip, indices))
    if not records:
        raise ValueError("Empty training manifest")
    return records


def _clips(model, records, steps, seed):
    from .video_io import read_frames

    rng = random.Random(seed)
    for step in range(steps):
        if step % len(records) == 0:
            rng.shuffle(records)
        path, indices = records[step % len(records)]
        frames = read_frames(path, indices)
        if len(frames) != len(indices):
            raise ValueError(f"Missing requested frames in {path}")
        pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255
        yield torch.cat([model.encode(chunk) for chunk in pixels.split(4)]).reshape(1, -1)


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--model", choices=("1b", "3b"), required=True)
    parser.add_argument(
        "--manifest", type=Path, required=True, help="Local training clips in JSONL"
    )
    parser.add_argument("--output", type=Path, required=True, help="New .safetensors adapter file")
    parser.add_argument("--prompt-frames", type=int, default=5)
    parser.add_argument("--steps", type=int, required=True, help="One clip per optimizer step")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--llm-dir", type=Path)
    parser.add_argument("--vq-dir", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.output.exists() or args.output.suffix != ".safetensors":
        parser.error("--output must be a new .safetensors path")
    spec = model_spec(args.model)
    limit = spec["llm"]["config"]["max_position_embeddings"] // TOKENS_PER_IMAGE
    records = _read_manifest(args.manifest, args.prompt_frames, limit)
    torch.manual_seed(args.seed)
    model = load_model(
        spec, device=args.device, llm_dir=args.llm_dir, vq_dir=args.vq_dir, offline=args.offline
    )
    result = train_adapter(
        model,
        _clips(model, records, args.steps, args.seed),
        args.output,
        prompt_frames=args.prompt_frames,
        rank=args.rank,
        alpha=args.alpha,
        lr=args.lr,
        gradient_checkpointing=args.gradient_checkpointing,
        log_every=10,
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
