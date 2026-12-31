import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from lvm_lite.ucf_clips import clip_record, encode_manifest, read_names, sample_indices


class UCFClipTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(42)

    def test_short_padding_and_boundary(self):
        self.assertEqual(sample_indices(1, self.rng), [0] * 16)
        self.assertEqual(sample_indices(16, self.rng), [0, 5, 10] + [15] * 13)
        boundary = [0, 4, 8, 12, 17, 21, 25, 29, 34, 38, 42, 46, 51, 55, 59, 63]
        self.assertEqual(sample_indices(64, self.rng), boundary)
        self.assertEqual(sample_indices(65, self.rng), boundary)
        with self.assertRaises(ValueError):
            sample_indices(0, self.rng)

    def test_seed_and_rng_consumption(self):
        sample_indices(40, self.rng)
        self.assertEqual(
            sample_indices(164, self.rng),
            [51, 55, 59, 63, 68, 72, 76, 80, 85, 89, 93, 97, 102, 106, 110, 114],
        )
        self.assertEqual(
            sample_indices(123, self.rng),
            [28, 32, 36, 40, 45, 49, 53, 57, 62, 66, 70, 74, 79, 83, 87, 91],
        )

    def test_invalid_split_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"
            path.write_bytes(b"b.avi\na.avi\n")
            with self.assertRaisesRegex(ValueError, "ordered"):
                read_names(path)

    def test_optional_decode_and_json(self):
        reader = MagicMock()
        reader.__len__.return_value = 128
        reader.get_batch.return_value.shape = (16, 240, 320, 3)
        row = clip_record("clip.avi", reader, self.rng, decode=True)
        reader.seek.assert_called_once_with(0)
        reader.get_batch.assert_called_once_with(row["indices"])
        doc = json.loads(encode_manifest([row], 42))
        self.assertEqual(doc["clips"][0], row)
        self.assertEqual(doc["prompt_frames"], 5)
        reader.get_batch.return_value.shape = (15, 240, 320, 3)
        with self.assertRaisesRegex(ValueError, "Decord batch"):
            clip_record("clip.avi", reader, self.rng, decode=True)
