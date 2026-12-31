"""Fixed-length, unpadded LVM-Lite decoding with a preallocated KV cache.

The existing model owns all parameters. Only requests with one dense prompt
length per batch are supported. No text tokenizer or custom kernels are used.
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .model import CODEBOOK_SIZE, OFFSET


def _attention_backend(weight):
    # Avoid shape-specific cuDNN execution plans for thousands of KV lengths.
    if weight.is_cuda and weight.dtype in (torch.float16, torch.bfloat16):
        return sdpa_kernel(
            [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.MATH,
            ],
            set_priority=True,
        )
    return nullcontext()


class _Cache:
    """Store one batch of KV tensors and read only its populated prefix."""

    def __init__(self, llm, batch, capacity):
        self.llm = llm
        self.heads = llm.config.num_attention_heads
        self.width = llm.config.head_dim
        # Keep a multiple of eight for half-precision flash attention. Apply
        # RoPE before padding, and retain 1/sqrt(original_width) as the scale.
        self.pad = -self.width % 8
        weight = llm.model.embed_tokens.weight
        shape = (batch, self.heads, capacity, self.width + self.pad)
        self.kv = [(weight.new_empty(shape), weight.new_empty(shape)) for _ in llm.model.layers]
        positions = torch.arange(capacity, device=weight.device).unsqueeze(0)
        self.cos, self.sin = llm.model.rotary_emb(weight, positions)

    def _forward(self, ids, start, first=0):
        b, n = ids.shape
        end = start + n
        if start and n != 1:
            raise ValueError("After prefill, supply one token at a time")
        rows = slice(first, first + b)
        shape = (b, n, self.heads, self.width)
        cos, sin = self.cos[:, start:end], self.sin[:, start:end]
        x = self.llm.model.embed_tokens(ids)
        for layer, (keys, values) in zip(self.llm.model.layers, self.kv, strict=True):
            attn = layer.self_attn
            z = layer.input_layernorm(x)
            q = attn.q_proj(z).view(shape).transpose(1, 2)
            k = attn.k_proj(z).view(shape).transpose(1, 2)
            v = attn.v_proj(z).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if self.pad:
                q, k, v = (F.pad(t, (0, self.pad)) for t in (q, k, v))
            keys[rows, :, start:end].copy_(k)
            values[rows, :, start:end].copy_(v)
            # For a single query at the end, all keys are in its past or present.
            y = F.scaled_dot_product_attention(
                q,
                keys[rows, :, :end],
                values[rows, :, :end],
                is_causal=start == 0,
                scale=attn.scaling,
            )
            y = y[..., : self.width].transpose(1, 2).reshape(b, n, -1)
            x = x + attn.o_proj(y)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.llm.lm_head(self.llm.model.norm(x[:, -1])).float()

    def prefill(self, ids, chunk):
        # Only materialize logits for the last prompt position. Splitting
        # across the batch bounds MLP activation memory on long prompts.
        return torch.cat(
            [self._forward(ids[i : i + chunk], 0, first=i) for i in range(0, len(ids), chunk)]
        )

    def step(self, ids, position):
        return self._forward(ids, position)


def _sample(logits, top_k, temperature, do_sample):
    if not do_sample:
        return logits.argmax(-1, keepdim=True)
    if temperature != 1.0:
        logits = logits / temperature
    if 0 < top_k < logits.size(1):
        # Keep all ties at the threshold, as Transformers' top-k processor does.
        threshold = logits.topk(top_k, dim=1).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, -torch.inf)
    return torch.multinomial(logits.softmax(-1), 1)


class FastDecoder:
    """Optional decoder for the pinned, dense, unpadded Llama configurations.

    Use `decoder = FastDecoder(model)` with a loaded LVMLite instance. The
    model's legacy-zero policy and replacement counters are shared. Decode
    visual grids with the same `model.decode` as in the reference pipeline.
    """

    def __init__(self, model, *, prefill_batch_size=8):
        self.model = model
        self.llm = model.llm
        cfg = self.llm.config
        if (
            self.llm.training
            or cfg.model_type != "llama"
            or cfg.num_attention_heads != cfg.num_key_value_heads
            or cfg.hidden_size != cfg.num_attention_heads * cfg.head_dim
            or cfg.head_dim % 2
            or cfg.rope_scaling is not None
            or cfg.vocab_size != OFFSET + CODEBOOK_SIZE
            or cfg.eos_token_id != 2
        ):
            raise ValueError("Use an eval-mode LVM-Lite Llama with standard RoPE and full KV heads")
        if not isinstance(prefill_batch_size, int) or prefill_batch_size < 1:
            raise ValueError("prefill_batch_size must be a positive integer")
        self.prefill_batch_size = prefill_batch_size

    @torch.inference_mode()
    def generate_codes(
        self, prompt, *, num_images=1, top_k=100, temperature=1.0, do_sample=True, on_progress=None
    ):
        """Return unshifted visual codes [batch, num_images * 256]."""
        ids, count = self.model._generation_inputs(prompt, num_images, top_k, temperature)
        n = ids.size(1)
        cache = _Cache(self.llm, len(ids), n + count)
        outputs = ids.new_empty((len(ids), count))
        finished = torch.zeros((len(ids), 1), device=ids.device, dtype=torch.bool)
        with _attention_backend(self.llm.lm_head.weight):
            logits = cache.prefill(ids, self.prefill_batch_size)
            for i in range(count):
                picked = _sample(logits, top_k, temperature, do_sample)
                # Match HF pad_token_id=0 after EOS in shorter batch members.
                token = picked.masked_fill(finished, 0)
                outputs[:, i : i + 1].copy_(token)
                if on_progress and ((i + 1) % 32 == 0 or i + 1 == count):
                    on_progress(i + 1, count)
                if i + 1 != count:
                    finished |= token == self.llm.config.eos_token_id
                    logits = cache.step(token, n + i)
        if finished.all().item():
            raise ValueError("Generation stopped before producing complete images")
        return self.model._visual_codes(outputs)

    @torch.inference_mode()
    def check(self, prompt, *, steps=3):
        """Compare cached logits to full-prefix HF on a small batch, with no sampling."""
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be positive")
        ids = self.model._prompt_ids(prompt, steps)
        cache = _Cache(self.llm, len(ids), ids.size(1) + steps)
        deltas, similarities, matches = [], [], []
        for i in range(steps):
            reference = (
                self.llm(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            )
            with _attention_backend(self.llm.lm_head.weight):
                if i == 0:
                    actual = cache.prefill(ids, self.prefill_batch_size)
                else:
                    actual = cache.step(ids[:, -1:], ids.size(1) - 1)
            if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
                raise ValueError("Nonfinite logits during decoder check")
            deltas.append((actual - reference).abs().max().item())
            similarities.append(F.cosine_similarity(actual, reference).min().item())
            target = reference.argmax(-1, keepdim=True)
            matches.append((actual.argmax(-1, keepdim=True) == target).float().mean().item())
            ids = torch.cat((ids, target), 1)
        if min(similarities) < 0.99:
            raise ValueError(f"Decoder parity check failed, minimum cosine {min(similarities):.6f}")
        return {
            "steps": steps,
            "min_cosine": min(similarities),
            "max_abs": max(deltas),
            "greedy_agreement": sum(matches) / steps,
        }
