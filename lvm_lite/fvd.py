# RGB I3D architecture, Copyright 2017 Google Inc.
# FVD reference, Copyright 2026 The Google Research Authors.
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
"""FVD-16 with the DeepMind RGB Kinetics-400 I3D checkpoint.

Follows Google Research's frechet_video_distance protocol, including TF1
resize_bilinear and the 400 pre-softmax RGB/inception_i3d/Mean logits. Only
the checkpoint's numeric data is read. No TensorFlow runtime is required.
"""

import math
import tarfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ._weights import prepare, verify
from .tasks.metrics import frechet_distance

I3D_URL = "https://tfhub.dev/deepmind/i3d-kinetics-400/1?tf-hub-format=compressed"
I3D_SHA256 = "4df5b7f0a69d7655a098bb6a297ce5915edab9b91862070326a27c7a840775c4"


def prepare_i3d(path):
    """Fetch the official I3D archive once and verify it before use."""
    return prepare(path, I3D_URL, I3D_SHA256)


def _check_protocol(protocol):
    if protocol not in ("google", "stylegan-v"):
        raise ValueError("Expected FVD protocol 'google' or 'stylegan-v'")


def _preprocess(videos, device, protocol="google"):
    _check_protocol(protocol)
    if (
        not isinstance(videos, np.ndarray)
        or videos.dtype != np.uint8
        or videos.ndim != 5
        or videos.shape[1] != 16
        or videos.shape[-1] != 3
        or min(videos.shape) < 1
    ):
        raise ValueError("Expected uint8 RGB clips of shape [B, 16, H, W, 3]")
    x = torch.from_numpy(np.ascontiguousarray(videos)).to(device=device, dtype=torch.float32)
    if protocol == "stylegan-v":
        # The StyleGAN-V detector normalizes before half-pixel interpolation.
        b, t, h, w, _ = x.shape
        x = (x / 255.0 * 2.0 - 1.0).permute(0, 4, 1, 2, 3).reshape(b, 3 * t, h, w)
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        return x.reshape(b, 3, t, 224, 224)
    # TF1 bilinear uses source coordinates i * input_size / output_size,
    # without the half-pixel shift in torch.interpolate(align_corners=False).
    for axis in (3, 2):
        size = x.shape[axis]
        if size == 224:
            continue
        p = torch.arange(224, device=device, dtype=torch.float32) * (size / 224)
        lower = p.long()
        upper = (lower + 1).clamp_max(size - 1)
        weight = (p - lower).reshape([1] * axis + [224] + [1] * (4 - axis))
        left = x.index_select(axis, lower)
        x = left + (x.index_select(axis, upper) - left) * weight
    return (2.0 * x / 255.0 - 1.0).permute(0, 4, 1, 2, 3)


class _Weights:
    """The pinned TFHub v1 shard stores dense little-endian floats by name."""

    def __init__(self, path, device):
        with Path(path).open("rb") as f:
            verify(f, I3D_SHA256)
            with tarfile.open(fileobj=f, mode="r:gz") as archive:
                with archive.extractfile("variables/variables.data-00000-of-00001") as shard:
                    self.values = torch.tensor(
                        np.frombuffer(shard.read(), dtype="<f4"), device=device
                    )
        self.offset = 0

    def read(self, *shape):
        start = self.offset
        self.offset += math.prod(shape)
        return self.values[start : self.offset].reshape(shape)


class _Conv:
    """Conv3d, frozen batch normalization with unit scale, and ReLU."""

    def __init__(self, weights, inputs, outputs, kernel=1, stride=1):
        bias, mean, var = (weights.read(1, outputs, 1, 1, 1) for _ in range(3))
        self.scale = torch.rsqrt(var + 1e-3)
        self.shift = bias - mean * self.scale
        self.weight = weights.read(kernel, kernel, kernel, inputs, outputs).permute(4, 3, 0, 1, 2)
        self.stride = stride
        # The stride-two stem is padded explicitly by the caller.
        self.padding = kernel // 2 if stride == 1 else 0

    def __call__(self, x):
        y = F.conv3d(x, self.weight, stride=self.stride, padding=self.padding)
        return F.relu(y * self.scale + self.shift)


class _Mixed:
    """Four parallel Inception branches in checkpoint order."""

    def __init__(self, weights, inputs, a, b, c, d, e, f):
        self.direct = _Conv(weights, inputs, a)
        self.reduce1 = _Conv(weights, inputs, b)
        self.conv1 = _Conv(weights, b, c, 3)
        self.reduce2 = _Conv(weights, inputs, d)
        self.conv2 = _Conv(weights, d, e, 3)
        self.project = _Conv(weights, inputs, f)
        self.outputs = a + c + e + f

    def __call__(self, x):
        return torch.cat(
            [
                self.direct(x),
                self.conv1(self.reduce1(x)),
                self.conv2(self.reduce2(x)),
                self.project(F.max_pool3d(x, 3, stride=1, padding=1)),
            ],
            dim=1,
        )


# Each tuple lists output widths for the six convolutions in one mixed block.
_STAGES = (
    ((64, 96, 128, 16, 32, 32), (128, 128, 192, 32, 96, 64)),
    (
        (192, 96, 208, 16, 48, 64),
        (160, 112, 224, 24, 64, 64),
        (128, 128, 256, 24, 64, 64),
        (112, 144, 288, 32, 64, 64),
        (256, 160, 320, 32, 128, 128),
    ),
    ((256, 160, 320, 32, 128, 128), (384, 192, 384, 48, 128, 128)),
)


def _spatial_pool(x):
    return F.max_pool3d(F.pad(x, (0, 1, 0, 1, 0, 0)), (1, 3, 3), stride=(1, 2, 2))


class I3D:
    """Extract [B, 400] float32 features from [B, 16, H, W, 3] uint8 RGB."""

    def __init__(self, path, device="cpu", *, protocol="google"):
        _check_protocol(protocol)
        self.protocol = protocol
        self.device = torch.device(device)
        weights = _Weights(path, self.device)
        self.stem = _Conv(weights, 3, 64, 7, 2)
        self.reduce = _Conv(weights, 64, 64)
        self.expand = _Conv(weights, 64, 192, 3)
        # "Logits" sorts before "Mixed" in the TFHub checkpoint.
        self.bias = weights.read(400)
        self.classifier = weights.read(1024, 400).T
        inputs = 192
        self.stages = []
        for widths in _STAGES:
            stage = []
            for channels in widths:
                block = _Mixed(weights, inputs, *channels)
                stage.append(block)
                inputs = block.outputs
            self.stages.append(stage)
        if weights.offset != weights.values.numel():
            raise ValueError("Unexpected I3D tensor layout")

    @torch.inference_mode()
    def __call__(self, videos):
        with torch.autocast(self.device.type, enabled=False):
            x = _preprocess(videos, self.device, self.protocol)
            # TF SAME pads asymmetrically for stride two on even input sizes.
            x = _spatial_pool(self.stem(F.pad(x, (2, 3, 2, 3, 2, 3))))
            x = _spatial_pool(self.expand(self.reduce(x)))
            for index, stage in enumerate(self.stages):
                if index == 1:
                    x = F.max_pool3d(F.pad(x, (0, 1, 0, 1, 0, 1)), 3, stride=2)
                elif index == 2:
                    x = F.max_pool3d(x, 2, stride=2)
                for block in stage:
                    x = block(x)
            # 16 frames yield a final 2 x 7 x 7 feature map.
            logits = F.linear(x.mean(dim=(2, 3, 4)), self.classifier, self.bias)
            return logits.cpu().numpy()


def fvd(real_features, generated_features, *, protocol="google"):
    """Compute FVD for two sets of I3D logits with the same sample count."""
    _check_protocol(protocol)
    real, generated = np.asarray(real_features), np.asarray(generated_features)
    if real.ndim != 2 or real.shape[1] != 400 or real.shape != generated.shape:
        raise ValueError("Expected matching [N, 400] I3D features")
    score = frechet_distance(real, generated)
    if protocol == "stylegan-v":
        # StyleGAN-V uses a population covariance on both sides. Only the
        # covariance part of the distance scales by (N - 1) / N.
        delta = real.mean(axis=0, dtype=np.float64) - generated.mean(axis=0, dtype=np.float64)
        score += (float(delta @ delta) - score) / len(real)
    return score
