"""Continue a visual prompt using LVM-Lite. No text encoder is used."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .fast_decode import FastDecoder
from .model import load_model, model_spec
from .video_io import read_frames, write_video


def get_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected auto, cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu or install CUDA-enabled PyTorch.")
    return device


def encode_frames(model, frames, chunk=8):
    """Convert a sequence of uncompressed RGB frames into raw grids."""
    pixels = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)
    return torch.cat(
        [model.encode(x.to(model.device, dtype=torch.float32) / 255) for x in pixels.split(chunk)]
    )


def decode_frames(model, codes, chunk=8):
    """Map raw VQ grids to RGB using the original truncation rule."""
    batches = []
    for x in codes.reshape(-1, 256).split(chunk):
        batches.append(
            model.decode(x).mul(255).byte().permute(0, 2, 3, 1).contiguous().cpu().numpy()
        )
    return np.concatenate(batches)


class VideoGenerator:
    """Load once and reuse for sequential requests. Accepts visual prompts only."""

    def __init__(
        self,
        model="1b",
        device="auto",
        llm_dir=None,
        vq_dir=None,
        offline=False,
        adapter=None,
        backend="auto",
    ):
        if model not in ("1b", "3b") or backend not in ("auto", "hf", "fast"):
            raise ValueError("Choose 1b or 3b with the auto, fast or hf backend")
        self.scale = model
        self.device = get_device(device)
        self.model = load_model(
            model_spec(model), device=self.device, llm_dir=llm_dir, vq_dir=vq_dir, offline=offline
        )
        self.adapter_sha256 = None
        if adapter is not None:
            from .finetune import load_adapter

            load_adapter(self.model, adapter)
            self.adapter_sha256 = self.model._adapter_sha256
        self.model.legacy_zero = True
        self.backend = "fast" if backend == "auto" else backend
        self.decoder = FastDecoder(self.model) if self.backend == "fast" else self.model

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        output,
        prompt_frames=5,
        new_frames=11,
        start=0,
        stride=1,
        seed=42,
        top_k=100,
        temperature=1.0,
        fps=6,
        on_progress=None,
    ):
        """Save original prompt frames plus predictions and return a JSON-compatible record."""
        output = Path(output)
        meta = output.with_suffix(".json")
        if output.exists() or meta.exists():
            raise FileExistsError("Choose a new output name for the MP4 and JSON record")
        if output.suffix.lower() != ".mp4" or not math.isfinite(fps) or not 0 < fps <= 120:
            raise ValueError("Use an .mp4 output and an FPS in (0, 120]")
        if any(type(i) is not int for i in (prompt_frames, new_frames, start, stride, top_k, seed)):
            raise ValueError("Frame, seed and top-k values must be integers")
        if not (1 <= prompt_frames <= 5 and 1 <= new_frames <= 11 and stride >= 1 and start >= 0):
            raise ValueError("Use 1–5 observed frames, 1–11 new frames, start >= 0 and stride >= 1")
        if not (0 <= seed < 2**63 and 0 <= top_k <= 8192 and 0.05 <= temperature <= 3):
            raise ValueError("Check seed, top-k (0–8192) and temperature (0.05–3)")
        indices = [start + i * stride for i in range(prompt_frames)]
        frames = read_frames(prompt, indices)
        inputs = encode_frames(self.model, frames).reshape(1, -1)
        before = self.model.replaced_tokens
        options = dict(on_progress=on_progress) if self.backend == "fast" else {}
        devices = [torch.cuda.current_device()] if self.device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            codes = self.decoder.generate_codes(
                inputs, num_images=new_frames, top_k=top_k, temperature=temperature, **options
            )
        predictions = decode_frames(self.model, codes)
        write_video(output, np.concatenate([frames, predictions]), fps)
        result = dict(
            model=self.scale,
            device=self.device,
            backend=self.backend,
            indices=indices,
            prompt_frames=prompt_frames,
            new_frames=new_frames,
            fps=fps,
            seed=seed,
            top_k=top_k,
            temperature=temperature,
            replaced_tokens=self.model.replaced_tokens - before,
            prompt_rgb_sha256=hashlib.sha256(frames.tobytes()).hexdigest(),
            llm_sha256=self.model.llm_sha256,
            vq_sha256=self.model.vq_sha256,
            adapter_sha256=self.adapter_sha256,
            torch=str(torch.__version__),
        )
        with meta.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        return result


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--model", choices=["1b", "3b"], default="1b")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--backend", choices=["auto", "fast", "hf"], default="auto")
    parser.add_argument(
        "--prompt", type=Path, required=True, help="Video, image or folder of ordered images"
    )
    parser.add_argument("--output", type=Path, required=True, help="New .mp4 file")
    parser.add_argument("--prompt-frames", type=int, default=5)
    parser.add_argument("--new-frames", type=int, default=11)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--fps", type=float, default=6)
    parser.add_argument("--offline", action="store_true")
    for flag in ("--llm-dir", "--vq-dir", "--adapter"):
        parser.add_argument(flag, type=Path)
    args = vars(parser.parse_args(argv))
    if not args["prompt"].exists():
        parser.error("Visual prompt path does not exist")
    generator = VideoGenerator(
        **{
            k: args.pop(k)
            for k in ("model", "device", "backend", "offline", "llm_dir", "vq_dir", "adapter")
        }
    )
    print(json.dumps(generator.generate(**args), indent=2))


if __name__ == "__main__":
    main()
