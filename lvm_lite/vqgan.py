# Copyright 2023 The Taming Transformers Authors and The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Inference-only adaptation of the Muse/Taming VQGAN for LVM-Lite.

The original model used a configuration mixin, training losses, and a dense
one-hot lookup. This version keeps the checkpoint's module names, uses direct
embedding lookup and implements only the attention-free f16 architecture.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class VQConfig:
    resolution: int = 256
    num_channels: int = 3
    hidden_channels: int = 128
    channel_mult: tuple[int, ...] = (1, 2, 2, 4, 6)
    num_res_blocks: int = 2
    z_channels: int = 64
    num_embeddings: int = 8192
    quantized_embed_dim: int = 64

    @classmethod
    def from_dict(cls, config: Mapping) -> "VQConfig":
        if config.get("attn_resolutions") or not config.get("no_attn_mid_block", True):
            raise ValueError("Expected the attention-free LVM-Lite VQGAN")
        if not config.get("resample_with_conv", True):
            raise ValueError("Expected convolutional resampling")
        fields = {k: config[k] for k in cls.__annotations__ if k in config}
        if "channel_mult" in fields:
            fields["channel_mult"] = tuple(fields["channel_mult"])
        result = cls(**fields)
        if (result.resolution, result.num_channels, len(result.channel_mult)) != (256, 3, 5):
            raise ValueError("Expected 256x256 RGB images and five resolution stages")
        if result.num_res_blocks < 1 or min(result.channel_mult) < 1:
            raise ValueError("Invalid VQGAN stage configuration")
        return result


def _conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, padding=1)


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(32, channels, eps=1e-6)


class _Residual(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm1 = _norm(in_channels)
        self.conv1 = _conv(in_channels, out_channels)
        self.norm2 = _norm(out_channels)
        self.conv2 = _conv(out_channels, out_channels)
        self.nin_shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        return self.conv2(F.silu(self.norm2(h))) + self.nin_shortcut(x)


class _Middle(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block_1 = _Residual(channels, channels)
        self.block_2 = _Residual(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.block_2(self.block_1(x))


class _Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        # The asymmetric right/bottom padding fixes the spatial alignment.
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class _Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = _conv(channels, channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class _Stage(nn.Module):
    def __init__(self, source: int, target: int, count: int, *, down=False, up=False):
        super().__init__()
        self.block = nn.Sequential(
            *(_Residual(source if i == 0 else target, target) for i in range(count))
        )
        self.downsample = _Downsample(target) if down else nn.Identity()
        self.upsample = _Upsample(target) if up else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.upsample(self.downsample(self.block(x)))


class _Encoder(nn.Module):
    def __init__(self, cfg: VQConfig):
        super().__init__()
        width = cfg.hidden_channels
        self.conv_in = _conv(cfg.num_channels, width)
        self.down = nn.ModuleList()
        for i, factor in enumerate(cfg.channel_mult):
            target = cfg.hidden_channels * factor
            self.down.append(
                _Stage(width, target, cfg.num_res_blocks, down=i < len(cfg.channel_mult) - 1)
            )
            width = target
        self.mid = _Middle(width)
        self.norm_out = _norm(width)
        self.conv_out = _conv(width, cfg.z_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_in(x)
        for stage in self.down:
            x = stage(x)
        return self.conv_out(F.silu(self.norm_out(self.mid(x))))


class _Decoder(nn.Module):
    def __init__(self, cfg: VQConfig):
        super().__init__()
        width = cfg.hidden_channels * cfg.channel_mult[-1]
        self.conv_in = _conv(cfg.z_channels, width)
        self.mid = _Middle(width)
        stages = []
        for i in reversed(range(len(cfg.channel_mult))):
            target = cfg.hidden_channels * cfg.channel_mult[i]
            stages.append(_Stage(width, target, cfg.num_res_blocks + 1, up=i != 0))
            width = target
        # Checkpoint indices increase from the output back to the bottleneck.
        self.up = nn.ModuleList(reversed(stages))
        self.norm_out = _norm(width)
        self.conv_out = _conv(width, cfg.num_channels)

    def forward(self, x: Tensor) -> Tensor:
        x = self.mid(self.conv_in(x))
        for stage in reversed(self.up):
            x = stage(x)
        return self.conv_out(F.silu(self.norm_out(x)))


class _Codebook(nn.Module):
    def __init__(self, cfg: VQConfig):
        super().__init__()
        self.embedding = nn.Embedding(cfg.num_embeddings, cfg.quantized_embed_dim)

    def nearest(self, x: Tensor) -> Tensor:
        # Match the released quantizer's operation order, including tie breaks.
        vectors = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        table = self.embedding.weight.t()
        norms = vectors.square().sum(1, keepdim=True) + table.square().sum(0, keepdim=True)
        distances = torch.addmm(norms, vectors, table, alpha=-2.0)
        return distances.argmin(dim=1).reshape(x.shape[0], -1)

    def lookup(self, codes: Tensor, shape: tuple[int, int]) -> Tensor:
        h, w = shape
        if h <= 0 or w <= 0 or h * w != codes.shape[1]:
            raise ValueError("Token count does not match the requested grid")
        z = self.embedding(codes)
        return z.reshape(codes.shape[0], h, w, -1).permute(0, 3, 1, 2)


class VQGANModel(nn.Module):
    """Image tokenizer with raw code IDs in [0, 8192) and no text offset."""

    def __init__(self, config: VQConfig = VQConfig()):
        super().__init__()
        self.config = config
        self.encoder = _Encoder(config)
        self.decoder = _Decoder(config)
        self.quantize = _Codebook(config)
        self.quant_conv = nn.Conv2d(config.z_channels, config.quantized_embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(config.quantized_embed_dim, config.z_channels, 1)

    @classmethod
    def from_config(cls, config: Mapping) -> "VQGANModel":
        return cls(VQConfig.from_dict(config))

    def get_code(self, pixels: Tensor) -> Tensor:
        return self.quantize.nearest(self.quant_conv(self.encoder(pixels)))

    def encode(self, pixels: Tensor) -> tuple[Tensor, Tensor]:
        codes = self.get_code(pixels)
        shape = (pixels.shape[-2] // 16, pixels.shape[-1] // 16)
        return self.quantize.lookup(codes, shape).contiguous(), codes

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(self.post_quant_conv(z))

    def decode_code(self, codes: Tensor, shape: tuple[int, int] | None = None) -> Tensor:
        side = isqrt(codes.shape[1])
        return self.decode(self.quantize.lookup(codes, shape or (side, side)))
