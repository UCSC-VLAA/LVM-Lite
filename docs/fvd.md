# Fréchet Video Distance for 16-frame predictions

Use the [UCF-101 clip manifest](ucf_clips.md) to select matched clips. Each real sample is the complete 16-frame clip. The generated sample contains the five decoded conditioning frames and eleven decoded predictions. Pass RGB frames through the same JPEG round trip used by the evaluator. Report the sample count and clip selection alongside FVD. The [published comparison](protocol.md) uses 3,783 test videos. Smaller subsets are useful for debugging.

## CPU preparation

Download the [DeepMind Kinetics-400 I3D v1 archive](https://tfhub.dev/deepmind/i3d-kinetics-400/1) once. Keep the archive intact. The loader verifies SHA-256 and reads only the packed float32 weights. The optional regression test checks CPU logits against values from the original TensorFlow graph using a synthetic clip.

```sh
export LVM_I3D_PATH=weights/i3d-kinetics-400-v1.tar.gz
python -c 'import os; from lvm_lite.fvd import prepare_i3d; prepare_i3d(os.environ["LVM_I3D_PATH"])'
OMP_NUM_THREADS=4 python -m unittest discover -s tests -p test_fvd.py
```

For offline use, transfer the verified archive to the scoring machine. Its SHA-256 is `4df5b7f0a69d7655a098bb6a297ce5915edab9b91862070326a27c7a840775c4`. The [Kaggle mirror](https://www.kaggle.com/models/deepmind/i3d-kinetics/tensorFlow1/400/1) provided the same compressed archive during verification.

## Score paired batches

Each element of `batches` is a pair of NumPy arrays of shape `[batch, 16, height, width, 3]` with dtype `uint8`. Accumulate one feature vector per video, including the last partial batch. Compute the distance once over the full sample.

```python
import numpy as np
from lvm_lite.fvd import I3D, fvd


def score_clips(batches, archive, device="cpu"):
    extract = I3D(archive, device=device)
    real, generated = [], []
    for reference, prediction in batches:
        if reference.shape != prediction.shape:
            raise ValueError("Mismatched reference and prediction batches")
        real.append(extract(reference))
        generated.append(extract(prediction))
    return fvd(np.concatenate(real), np.concatenate(generated))
```

The [implementation](../lvm_lite/fvd.py) follows the [Google Research FVD reference](https://github.com/google-research/google-research/tree/master/frechet_video_distance). It resizes frames to 224 × 224 using the TensorFlow 1 bilinear sampling grid, then scales each channel to [−1, 1]. The RGB [I3D network](https://github.com/google-deepmind/kinetics-i3d) yields 400 logits at `RGB/inception_i3d/Mean:0` before softmax. The distance uses float64 sample means and covariances with divisor N − 1. The [factorized computation](../lvm_lite/tasks/metrics.py) handles rank-deficient samples. The original experiment's exact metric code and clip random states remain unconfirmed.

### Alternative sampling grid

To match the [StyleGAN-V detector settings](https://github.com/universome/stylegan-v/blob/master/src/metrics/frechet_video_distance.py), pass `protocol="stylegan-v"` to **both** `I3D` and `fvd`. This mode scales pixels before PyTorch bilinear interpolation with `align_corners=False` and uses [population covariance](https://github.com/universome/stylegan-v/blob/master/src/metrics/metric_utils.py) with divisor N. Select the protocol before evaluation and record it with every result. Keep feature caches separate between protocols.

## Implementation check

On CPU, the PyTorch implementation and the TFHub v1 SavedModel processed the same four UCF-101 clips from zero-based positions 0, 1200, 2500 and 3705 of the seed-42 manifest. Decord supplied the 16 RGB frames per clip. OpenCV resized each frame to 256 × 256 and performed a JPEG round trip at quality 95. Across 1,600 logits the maximum absolute difference was 0.0000452 and the mean absolute difference was 0.00000812. All four top classes agreed. This check measures the feature extractor's numerical agreement. Scoring LVM-Lite still requires generated clips and the complete reference set.
