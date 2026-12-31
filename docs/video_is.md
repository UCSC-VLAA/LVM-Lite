# UCF-101 video Inception Score

The [LVM-Lite chapter](https://escholarship.org/uc/item/8nh81926) specifies a UCF-101 C3D classifier. The public description leaves the precise checkpoint, shuffling, split settings and sampled clips unspecified. This implementation follows the [StyleGAN-V video IS protocol](https://github.com/universome/stylegan-v/blob/3fecd69c602e1cda204357201461c0fb0a634909/src/metrics/video_inception_score.py). Treat comparisons with the reported numbers as a reproduction under these assumptions.

## Prepare the detector once

Run the following command on a machine with network access. The downloader checks existing files too. A mismatched file raises an error and stays untouched.

```bash
python -c "from lvm_lite.video_is import prepare_c3d; prepare_c3d('weights/c3d_ucf101.pt')"
```

The [public detector](https://dl.dropboxusercontent.com/s/jxpu7avzdc9n97q/c3d_ucf101.pt) is 316,089,181 bytes. Its SHA-256 is `5ea8cbdcba9d2156524de1b24c7d515a7bce2e4babf516a1b7bf19b04e9e1317`. You can copy it to an offline machine. The scorer verifies the hash and reads only the raw parameter arrays from the archive. We checked all 22 convolution and linear arrays against the [TGANv2 v1.0 release](https://github.com/rezoo/tgan2/releases/tag/v1.0), along with the float32 bias computed from its mean file.

## Score generated clips offline

Pass ordered batches of RGB uint8 arrays with shape `[batch, 16, height, width, 3]`. Each clip should include the five prompt frames followed by all eleven predicted frames. Score the decoded RGB frames directly, before any lossy MP4 encoding.

```python
import numpy as np
from lvm_lite.video_is import C3DScorer, inception_stats

def score_batches(batches, device="cpu"):
    detector = C3DScorer("weights/c3d_ucf101.pt", device=device)  # or "cuda"
    logits = np.concatenate([detector(batch) for batch in batches])
    return inception_stats(logits, splits=10)  # mean, population standard deviation
```

The detector scales RGB to [−1, 1], resizes each frame to 112 × 112 with bilinear interpolation and aligned corners, reverses channels and applies the scaled [TGANv2 mean correction](https://github.com/pfnet-research/tgan2/blob/f892bc432da315d4f6b6ae9448f69d046ef6fe01/tgan2/models/c3d/c3d_ucf101.py). It returns 101 logits per clip. IS uses softmax, a deterministic NumPy shuffle with seed 42, and ten contiguous splits with floor-rounded boundaries. All submitted rows contribute, even when the count is uneven. We use the full selected evaluation set, without the 2,048-clip cap of the [StyleGAN-V preset](https://github.com/universome/stylegan-v/blob/3fecd69c602e1cda204357201461c0fb0a634909/src/metrics/metric_main.py).

Record the exact clip order, number of clips and split count. Keep that order when merging results across workers, then score once. For a small pipeline check with at least two videos, use `splits=1`. Small-set scores depend strongly on sample count and should stay out of benchmark comparisons.
