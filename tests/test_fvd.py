import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lvm_lite.fvd import I3D, _preprocess, fvd, prepare_i3d


class FVDTest(unittest.TestCase):
    def test_small_singular_covariances(self):
        features = np.zeros((3, 400))
        features[:, 0] = [-1.0, 0.0, 1.0]
        # Sample variance is 1. Doubling standard deviation adds 1, and
        # shifting an orthogonal coordinate by 3 adds another 9.
        shifted = 2.0 * features
        shifted[:, 1] = 3.0
        self.assertAlmostEqual(fvd(features, features), 0.0)
        self.assertAlmostEqual(fvd(features, shifted), 10.0)

        self.assertAlmostEqual(fvd(features, shifted, protocol="stylegan-v"), 9.0 + 2.0 / 3.0)
        with self.assertRaises(ValueError):
            fvd(features, shifted, protocol="unknown")

    def test_rejects_invalid_features(self):
        valid = np.zeros((3, 400))
        for first, second in [
            (valid[:1], valid[:1]),
            (valid, valid[:2]),
            (valid.T, valid.T),
            (valid, np.full_like(valid, np.nan)),
        ]:
            with self.assertRaises(ValueError):
                fvd(first, second)

    def test_legacy_bilinear_and_layout(self):
        clips = np.zeros((1, 16, 2, 2, 3), dtype=np.uint8)
        clips[0, 4, 1, 1, 0] = 255
        x = _preprocess(clips, "cpu")
        self.assertEqual(tuple(x.shape), (1, 3, 16, 224, 224))
        # TF1 maps output (56, 56) to input (0.5, 0.5).
        self.assertEqual(x[0, 0, 4, 56, 56].item(), -0.5)
        self.assertEqual(x[0, 0, 4, -1, -1].item(), 1.0)
        self.assertEqual(x[0, 1, 4, -1, -1].item(), -1.0)

        style = _preprocess(clips, "cpu", "stylegan-v")
        self.assertAlmostEqual(style[0, 0, 4, 56, 56].item(), 2 / 224**2 - 1, places=6)

    def test_requires_16_rgb_byte_frames(self):
        x = np.zeros((1, 16, 2, 2, 3), dtype=np.uint8)
        for invalid in (x[0], x[:0], x[:, :15], x[..., :1], x.astype(np.float32)):
            with self.assertRaises(ValueError):
                _preprocess(invalid, "cpu")

    @patch("lvm_lite._weights.urlopen", return_value=io.BytesIO(b"not an archive"))
    def test_corrupt_download_and_cache(self, download):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "i3d.tar.gz"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_i3d(path)
            self.assertEqual(list(Path(root).iterdir()), [])
            path.write_bytes(b"bad cache")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_i3d(path)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                I3D(path)
            download.assert_called_once()

    @unittest.skipUnless(os.getenv("LVM_I3D_PATH"), "Set LVM_I3D_PATH to test the real checkpoint")
    def test_official_tfhub_reference(self):
        # Captured on CPU using the pinned SavedModel, TF1 resize_bilinear and
        # the RGB/inception_i3d/Mean:0 output. No downloaded videos required.
        clips = np.arange(16 * 256 * 256 * 3, dtype=np.uint8).reshape(1, 16, 256, 256, 3)
        features = I3D(os.environ["LVM_I3D_PATH"])(clips)
        self.assertEqual(features.shape, (1, 400))
        self.assertEqual(features.dtype, np.float32)
        expected = [
            2.411025,
            3.108943,
            0.079316,
            0.968503,
            -0.590441,
            1.538075,
            0.379055,
            -0.249185,
        ]
        np.testing.assert_allclose(features[0, :8], expected, atol=2e-4)
        self.assertEqual(features.argmax(), 1)
        self.assertAlmostEqual(float(features.std()), 1.404611, places=4)
