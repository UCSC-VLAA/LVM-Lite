import unittest

import numpy as np
import torch

from lvm_lite.palette import ade_colors
from lvm_lite.tasks.ade import ade_confusion, ade_labels, ade_metrics


class ADETests(unittest.TestCase):
    def test_raw_ids_and_void(self):
        gt = np.array([[0, 1, 1, 2, 150, 150]], np.uint8)
        pred = np.array([[0, 1, 0, 150, 150, 2]], np.uint8)
        hist = ade_confusion(gt, pred)
        score = ade_metrics(hist)
        self.assertAlmostEqual(score["legacy_miou"], 0.5)
        self.assertAlmostEqual(score["miou"], (0.5 + 0 + 1 / 3) / 3)
        self.assertAlmostEqual(score["pixel_accuracy"], 0.4)
        self.assertEqual(score["scored_pixels"], 5)
        self.assertEqual(score["void_predictions_on_valid"], 1)
        self.assertEqual(int(hist.sum()), 6)

    def test_reject_shifted_ids(self):
        with self.assertRaises(ValueError):
            ade_confusion(np.array([[255]]), np.array([[1]]))

    def test_palette_tie_and_shape(self):
        self.assertTrue(np.array_equal(ade_colors()[7], ade_colors()[49]))
        value = torch.tensor(ade_colors()[49]).float().view(3, 1, 1) / 255
        output = ade_labels(value.expand(3, 256, 256), (7, 13))
        self.assertEqual(output.shape, (7, 13))
        self.assertTrue((output == 7).all())
