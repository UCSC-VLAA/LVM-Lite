"""Pinned, inference-only LVM-Lite checkpoints and batched image prompts."""

import hashlib
import json
import math
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
from safetensors.torch import load_file
from torch import Tensor
from transformers import LlamaConfig, LlamaForCausalLM

from .vqgan import VQGANModel

OFFSET = 32_000
CODEBOOK_SIZE = 8_192
TOKENS_PER_IMAGE = 256
IMAGE_SHAPE = (3, 256, 256)
_ROTARY_BUFFER = re.compile(r"model\.layers\.(\d+)\.self_attn\.rotary_emb\.inv_freq")


def model_spec(size: str) -> dict:
    """Read a fresh copy of a bundled, revision-pinned model manifest."""
    if size not in ("1b", "3b"):
        raise ValueError("Choose a 1b or 3b checkpoint")
    path = Path(__file__).parent / "configs" / f"{size}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_checkpoint(
    item: Mapping, directory: str | Path | None = None, *, offline: bool = False
) -> tuple[dict, Path]:
    """Verify a trusted checkpoint specification before any tensor deserialization.

    A local directory never needs Hub access. Remote downloads require a full
    commit hash and use the credentials configured by huggingface_hub.
    """
    filename = item.get("filename", "pytorch_model.bin")
    if Path(filename).name != filename or not filename.endswith((".bin", ".safetensors")):
        raise ValueError("Expected a single .bin or .safetensors file name")
    digest = item["sha256"].lower()
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Expected a SHA-256 hex digest for the weights")

    def resolve(name: str) -> Path:
        if directory is not None:
            return Path(directory) / name
        if not re.fullmatch(r"[a-f0-9]{40}", item["revision"]):
            raise ValueError("Pin a full Hub commit hash to download a checkpoint")
        repo = item["repo"]
        try:
            return Path(
                hf_hub_download(
                    repo_id=repo, filename=name, revision=item["revision"], local_files_only=offline
                )
            )
        except LocalEntryNotFoundError:
            raise FileNotFoundError(
                f"Missing cached {name} for {repo}. Prepare the pinned checkpoint online first "
                "or supply local checkpoint directories."
            ) from None
        except RepositoryNotFoundError:
            raise PermissionError(
                f"Cannot access {repo}. Check the repository and request access if required. "
                "Authenticate with 'hf auth login' or use local checkpoint directories."
            ) from None

    config = json.loads(resolve("config.json").read_text(encoding="utf-8"))
    if config != item["config"]:
        raise ValueError("Model configuration differs from the pinned snapshot")
    path = resolve(filename)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    return config, path


def _load_state(model: torch.nn.Module, path: Path) -> None:
    if path.suffix == ".safetensors":
        weights = load_file(str(path), device="cpu")
    else:
        weights = torch.load(
            path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path)
        )
    if not isinstance(weights, dict) or not all(
        isinstance(k, str) and isinstance(v, Tensor) for k, v in weights.items()
    ):
        raise ValueError("Expected a tensor state dictionary")

    # Transformers 4.31 persisted a derived tensor per layer. Newer versions
    # generate it on the model. Check each legacy buffer before dropping it.
    if isinstance(model, LlamaForCausalLM):
        for key in list(weights):
            match = _ROTARY_BUFFER.fullmatch(key)
            if match and int(match[1]) < model.config.num_hidden_layers:
                tensor = weights.pop(key)
                expected = model.model.rotary_emb.inv_freq.cpu()
                if (
                    not tensor.is_floating_point()
                    or tensor.shape != expected.shape
                    or not torch.allclose(tensor, expected.to(tensor.dtype), atol=1e-6, rtol=2e-3)
                ):
                    raise ValueError(f"Inconsistent RoPE frequencies in {key}")

    model.load_state_dict(weights, strict=True, assign=True)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Checkpoint left tensors uninitialized")
    model.eval().requires_grad_(False)


def load_tokenizer(
    spec: Mapping,
    *,
    device: str | torch.device = "cpu",
    vq_dir: str | Path | None = None,
    offline: bool = False,
) -> "ImageTokenizer":
    """Load the VQGAN independently to prepare visual tokens on CPU."""
    config, path = resolve_checkpoint(spec["vq"], vq_dir, offline=offline)
    if config["num_embeddings"] != CODEBOOK_SIZE:
        raise ValueError("Expected the 8192-entry codebook")
    with init_empty_weights(include_buffers=False):
        vq = VQGANModel.from_config(config)
    _load_state(vq, path)
    vq.to(device=device, dtype=torch.float32)
    return ImageTokenizer(vq, spec["vq"]["sha256"].lower())


def load_model(
    spec: Mapping,
    *,
    device: str | torch.device = "cpu",
    llm_dir: str | Path | None = None,
    vq_dir: str | Path | None = None,
    offline: bool = False,
    dtype: torch.dtype | None = None,
) -> "LVMLite":
    """Load 'llm' and 'vq' checkpoint entries from a trusted JSON manifest.

    The VQGAN runs in FP32. The Llama defaults to FP32 on CPU and its stored
    precision on GPU. Set dtype explicitly to override this behavior.
    """
    device = torch.device(device)
    if dtype is None and device.type == "cpu":
        dtype = torch.float32
    if dtype not in (None, torch.float16, torch.float32, torch.bfloat16):
        raise ValueError("Expected a floating-point model dtype")
    config, path = resolve_checkpoint(spec["llm"], llm_dir, offline=offline)
    if config.get("model_type") != "llama" or config["vocab_size"] != OFFSET + CODEBOOK_SIZE:
        raise ValueError("Expected the LVM-Lite Llama vocabulary")
    with init_empty_weights(include_buffers=False):
        llm = LlamaForCausalLM(LlamaConfig(**config))
    _load_state(llm, path)
    llm.to(device=device, dtype=dtype)

    tokenizer = load_tokenizer(spec, device=device, vq_dir=vq_dir, offline=offline)
    model = LVMLite(llm, tokenizer.vq, tokenizer.vq_sha256)
    model.llm_sha256 = spec["llm"]["sha256"].lower()
    return model


def _validate_codes(codes: Tensor, *, single: bool = False) -> None:
    if (
        codes.ndim != 2
        or not codes.numel()
        or codes.shape[1] % TOKENS_PER_IMAGE
        or (single and codes.shape[1] != TOKENS_PER_IMAGE)
    ):
        raise ValueError("Expected batches of complete 16x16 code grids")
    if codes.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer image codes")
    if not ((codes >= 0) & (codes < CODEBOOK_SIZE)).all().item():
        raise ValueError("Nonvisual token encountered (expected raw image codes 0..8191)")


class ImageTokenizer:
    """Convert between unit-range RGB image tensors and VQ codes."""

    def __init__(self, vq: VQGANModel, vq_sha256: str | None = None):
        self.vq = vq.eval()
        self.device = next(vq.parameters()).device
        self.vq_sha256 = vq_sha256

    @torch.inference_mode()
    def encode(self, pixels: Tensor) -> Tensor:
        """Encode float RGB images [B,3,256,256] in [0,1] into codes [B,256]."""
        if pixels.ndim != 4 or pixels.shape[1:] != IMAGE_SHAPE or not pixels.shape[0]:
            raise ValueError("Expected [B,3,256,256] image tensors")
        if not pixels.is_floating_point() or not ((pixels >= 0) & (pixels <= 1)).all().item():
            raise ValueError("Expected finite floating-point RGB pixels in [0,1]")
        codes = self.vq.get_code(pixels.to(device=self.device, dtype=torch.float32))
        _validate_codes(codes, single=True)
        return codes

    @torch.inference_mode()
    def decode(self, codes: Tensor) -> Tensor:
        """Decode raw codes [B,256] into RGB images [B,3,256,256] in [0,1]."""
        _validate_codes(codes, single=True)
        pixels = self.vq.decode_code(codes.to(self.device), shape=(16, 16))
        if (
            tuple(pixels.shape) != (len(codes), *IMAGE_SHAPE)
            or not torch.isfinite(pixels).all().item()
        ):
            raise ValueError("Invalid reconstructed image")
        return pixels.clamp(0, 1)


class LVMLite(ImageTokenizer):
    """Encode images, complete prompts with Llama, and decode visual tokens.

    The public methods use raw VQ codes. Only the Llama input and output carry
    the 32000 offset. Each image contributes 256 tokens with no BOS separator.
    """

    def __init__(self, llm: LlamaForCausalLM, vq: VQGANModel, vq_sha256: str | None = None):
        super().__init__(vq, vq_sha256)
        self.llm = llm.eval()
        self.legacy_zero = False
        self.replaced_tokens = 0
        self.affected_images = 0
        if self.device != next(llm.parameters()).device:
            raise ValueError("Llama and VQGAN must run on the same device")

    def _prompt_ids(self, prompt, count):
        _validate_codes(prompt)
        if prompt.shape[1] + count > self.llm.config.max_position_embeddings:
            raise ValueError("Requested sequence exceeds the model context window")
        return prompt.to(device=self.device, dtype=torch.long) + OFFSET

    def _generation_inputs(self, prompt, num_images, top_k, temperature):
        if type(num_images) is not int or num_images < 1:
            raise ValueError("num_images must be a positive integer")
        if (
            type(top_k) is not int
            or top_k < 0
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("Expected nonnegative top_k and positive finite temperature")
        count = num_images * TOKENS_PER_IMAGE
        return self._prompt_ids(prompt, count), count

    def _visual_codes(self, generated):
        """Apply the same post-sampling policy on the cached and Transformers paths."""
        codes = generated - OFFSET
        if self.legacy_zero:
            # The original evaluator substituted after sampling, before VQ decode.
            invalid = codes < 0
            self.replaced_tokens += int(invalid.sum().item())
            self.affected_images += int(invalid.reshape(-1, TOKENS_PER_IMAGE).any(1).sum().item())
            codes.clamp_min_(0)
        _validate_codes(codes)
        return codes

    @torch.inference_mode()
    def generate_codes(
        self,
        prompt: Tensor,
        *,
        num_images: int = 1,
        top_k: int = 100,
        temperature: float = 1.0,
        do_sample: bool = True,
    ) -> Tensor:
        """Generate [B,num_images*256] raw codes from [B,N*256] raw codes."""
        ids, count = self._generation_inputs(prompt, num_images, top_k, temperature)
        sampling = {"top_k": top_k, "temperature": temperature} if do_sample else {}
        sequences = self.llm.generate(
            input_ids=ids,
            max_new_tokens=count,
            do_sample=do_sample,
            return_dict_in_generate=False,
            use_cache=True,
            cache_implementation="static",
            disable_compile=True,
            pad_token_id=0,
            **sampling,
        )
        if sequences.shape != (len(ids), ids.shape[1] + count):
            raise ValueError("Generation stopped before producing complete images")
        if not torch.equal(sequences[:, : ids.shape[1]], ids):
            raise ValueError("Generation altered the input prompt")
        return self._visual_codes(sequences[:, ids.shape[1] :])

    @torch.inference_mode()
    def generate(self, images: Tensor, **kwargs) -> Tensor:
        """Complete [B,N,3,256,256] prompts, returning [B,num_images,3,256,256]."""
        if images.ndim != 5 or not images.shape[0] or not images.shape[1]:
            raise ValueError("Expected [B,N,3,256,256] image prompts")
        batch = len(images)
        prompt = self.encode(images.flatten(0, 1)).reshape(batch, -1)
        codes = self.generate_codes(prompt, **kwargs)
        return self.decode(codes.reshape(-1, TOKENS_PER_IMAGE)).reshape(batch, -1, *IMAGE_SHAPE)
