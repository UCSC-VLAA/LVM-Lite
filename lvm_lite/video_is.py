"""UCF-101 Inception Score with the TGANv2 C3D detector used in StyleGAN-V.

The public checkpoint is a TorchScript ZIP. Only the SHA-256-pinned raw
float32 arrays are read. No pickle or TorchScript program is executed.
See docs/video_is.md for the source and evaluation protocol.
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from ._weights import prepare, verify

C3D_URL = "https://dl.dropboxusercontent.com/s/jxpu7avzdc9n97q/c3d_ucf101.pt"
C3D_SHA256 = "5ea8cbdcba9d2156524de1b24c7d515a7bce2e4babf516a1b7bf19b04e9e1317"
_C3D_BYTES = 316_089_181


def prepare_c3d(path):
    """Download the C3D detector once or verify a local copy."""
    return prepare(path, C3D_URL, C3D_SHA256, max_bytes=_C3D_BYTES)


def _preprocess(clips, mean):
    if not isinstance(clips, np.ndarray) or clips.dtype != np.uint8:
        raise ValueError("Expected a uint8 NumPy array of RGB clips")
    if clips.ndim != 5 or clips.shape[1] != 16 or clips.shape[-1] != 3 or not clips.size:
        raise ValueError("Expected nonempty [batch,16,height,width,3] clips")
    batch, frames, height, width, _ = clips.shape
    x = torch.from_numpy(np.ascontiguousarray(clips)).to(device=mean.device, dtype=torch.float32)
    x = x.reshape(batch * frames, height, width, 3).permute(0, 3, 1, 2).contiguous()
    x = F.interpolate(x / 255 * 2 - 1, (112, 112), mode="bilinear", align_corners=True)
    x = x.reshape(batch, frames, 3, 112, 112).transpose(1, 2).contiguous()
    # The stored bias is 128 minus the cropped TGANv2 spatiotemporal mean.
    return x.flip(1) * 128 + mean


class C3DScorer:
    """Load the pinned C3D locally and map batches of 16 RGB frames to 101 logits."""

    def __init__(self, path, device="cpu"):
        self.device = torch.device(device)
        with Path(path).open("rb") as stream:
            verify(stream, C3D_SHA256)
            with ZipFile(stream) as archive:

                def tensor(index, *shape):
                    raw = archive.read(f"c3d_ucf101/data/{index}")
                    values = np.frombuffer(raw, dtype="<f4").reshape(shape)
                    return torch.from_numpy(values.copy()).to(self.device)

                self.mean = tensor(0, 3, 16, 112, 112)
                # Detector order: 1a, 2a, 3a/b, 4a/b, 5a/b, fc6/7/8.
                channels = (3, 64, 128, 256, 256, 512, 512, 512, 512)
                self.conv = [
                    (
                        tensor(2 * i + 1, cout, channels[i], 3, 3, 3),
                        tensor(2 * i + 2, cout),
                    )
                    for i, cout in enumerate(channels[1:])
                ]
                self.linear = [
                    (tensor(17, 4096, 8192), tensor(18, 4096)),
                    (tensor(19, 4096, 4096), tensor(20, 4096)),
                    (tensor(21, 101, 4096), tensor(22, 101)),
                ]

    @torch.inference_mode()
    def __call__(self, clips):
        """Return unnormalized float32 logits. Aggregate all batches before scoring."""
        with torch.autocast(self.device.type, enabled=False):
            x = _preprocess(clips, self.mean)
            for i, params in enumerate(self.conv):
                x = F.relu(F.conv3d(x, *params, padding=1))
                if i == 0:
                    x = F.max_pool3d(x, (1, 2, 2))
                elif i in (1, 3, 5, 7):
                    x = F.max_pool3d(x, 2, ceil_mode=i == 7)
            x = x.flatten(1)
            for params in self.linear[:2]:
                x = F.relu(F.linear(x, *params))
            logits = F.linear(x, *self.linear[-1]).cpu().numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite C3D logits")
        return logits


def inception_stats(logits, splits=10):
    """Return mean IS and population standard deviation across seed-42 splits."""
    scores = np.asarray(logits)
    if scores.ndim != 2 or scores.shape[1] != 101 or not np.isfinite(scores).all():
        raise ValueError("Expected finite logits of shape [N,101]")
    n = len(scores)
    if not isinstance(splits, int) or not 1 <= splits <= n or n < 2:
        raise ValueError("Need at least two videos and one or more videos per split")
    probabilities = torch.from_numpy(np.ascontiguousarray(scores, dtype=np.float32)).softmax(1)
    p = probabilities.numpy()
    np.random.RandomState(42).shuffle(p)
    values = []
    for i in range(splits):
        part = p[i * n // splits : (i + 1) * n // splits]
        marginal = part.mean(axis=0)
        # Define zero-mass terms by continuity, including an empty output class.
        logp = np.log(part, out=np.zeros_like(part), where=part > 0)
        logm = np.log(marginal, out=np.zeros_like(marginal), where=marginal > 0)
        values.append(np.exp((part * (logp - logm)).sum(axis=1).mean()))
    return float(np.mean(values)), float(np.std(values))


def inception_score(logits, splits=10):
    """Compute one IS from the entire ordered validation matrix."""
    return inception_stats(logits, splits)[0]
