"""Offline checks for C3D preprocessing, checkpoint policy and scoring."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from lvm_lite.video_is import (
    C3DScorer,
    _preprocess,
    inception_score,
    inception_stats,
    prepare_c3d,
)


class VideoScoreTests(unittest.TestCase):
    def test_offline_scorer_and_hash_checks(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("lvm_lite._weights.urlopen") as fetch,
        ):
            path = Path(tmp) / "weights.pt"
            with self.assertRaises(FileNotFoundError):
                C3DScorer(path)
            path.write_bytes(b"invalid")
            for call in (prepare_c3d, C3DScorer):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    call(path)
            fetch.assert_not_called()
            path.unlink()
            fetch.return_value = io.BytesIO(b"truncated transfer")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_c3d(path)
            self.assertEqual(list(path.parent.iterdir()), [])

    def test_clip_shape_color_order_frame_order_and_scaling(self):
        clips = np.zeros((1, 16, 2, 3, 3), dtype=np.uint8)
        clips[0, 0, 0, 0, 0] = 255
        clips[0, 15, -1, -1, 1] = 255
        x = _preprocess(clips, torch.tensor(8.0))
        self.assertEqual(x.shape, (1, 3, 16, 112, 112))
        self.assertEqual(x[0, :, 0, 0, 0].tolist(), [-120, -120, 136])
        self.assertEqual(x[0, :, 15, -1, -1].tolist(), [-120, 136, -120])
        self.assertAlmostEqual(float(x[0, 2, 0, 55, 0]), 136.0 - 55.0 * 256 / 111, places=4)
        for invalid in (clips[:, :15], clips[..., :2], clips.astype(float), clips[:0]):
            with self.assertRaises(ValueError):
                _preprocess(invalid, torch.tensor(0))

    def test_single_distribution_and_zero_mass_classes(self):
        logits = np.zeros((64, 101), dtype=np.float32)
        self.assertAlmostEqual(inception_score(logits), 1.0, places=5)
        logits[:32, 1] = 1000
        logits[32:, 3] = 1000
        self.assertEqual(inception_stats(logits, 1), (2.0, 0.0))

    def test_split_remainder_and_seed(self):
        values = np.random.default_rng(0).normal(size=(103, 101)).astype(np.float32)
        prob = np.exp(values)
        prob /= prob.sum(1, keepdims=True)
        shuffled = prob[np.random.RandomState(42).permutation(len(prob))]
        scores = []
        for split in np.split(shuffled, np.arange(1, 10) * 103 // 10):
            # Entropy identity for a separate calculation of mean KL.
            def entropy(p):
                return -(p * np.log(p)).sum(-1)

            scores.append(np.exp(entropy(split.mean(0)) - entropy(split).mean()))
        np.testing.assert_allclose(
            inception_stats(values), [np.mean(scores), np.std(scores)], atol=2e-6
        )

    def test_invalid_scores(self):
        for scores, count in [
            (np.zeros((3, 101)), 10),
            (np.zeros((2, 12)), 1),
            (np.full((2, 101), np.nan), 1),
            (np.zeros((1, 101)), 1),
            (np.zeros((5, 101)), 0),
        ]:
            with self.assertRaises(ValueError):
                inception_score(scores, count)
