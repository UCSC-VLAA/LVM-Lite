import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lvm_lite.__main__ import model_spec
from lvm_lite.replay import audit, render
from lvm_lite.tasks.ade import ade_metrics


class Tokenizer:
    device = "cpu"

    def decode(self, codes):
        return torch.ones(len(codes), 3, 256, 256) / 2


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_round_trip_and_reject_modified_runs(self):
        name = self.root / "generated_codes.npy"
        np.save(name, np.zeros((2000, 256), dtype=np.uint16))
        hist = np.eye(151, dtype=np.int64)
        hist[0, 0] = 487666546 - 448102043
        hist[1, 1] += 448102043 - 150
        np.save(self.root / "confusion.npy", hist)
        result = dict(
            task="ade20k-d",
            scale="1b",
            count=2000,
            checkpoints=model_spec("1b"),
            queries=[f"ADE_val_{i:08d}.jpg" for i in range(1, 2001)],
            code_digest=hashlib.sha256(name.read_bytes()).hexdigest(),
            **ade_metrics(hist),
        )
        report = self.root / "result.json"
        report.write_text(json.dumps(result))
        self.assertEqual(audit(self.root)[1]["miou"], 1)
        for key, bad in [
            ("miou", 0.2),
            ("queries", result["queries"][::-1]),
            ("code_digest", "invalid"),
        ]:
            report.write_text(json.dumps({**result, key: bad}))
            with self.assertRaises(ValueError):
                audit(self.root)

    def test_both_directions_without_llm(self):
        codes = np.zeros((1, 256), dtype=np.uint16)
        labels = self.root / "annotations" / "validation"
        labels.mkdir(parents=True)
        name = "ADE_val_00000001.png"
        Image.new("L", (7, 5), 1).save(labels / name)
        model = Tokenizer()
        result = render(model, codes, "ade20k-d", self.root, self.root / "d")
        self.assertEqual(result["scored_pixels"], 35)
        render(model, codes, "ade20k-g", self.root, self.root / "g")
        with Image.open(self.root / "g" / "pred" / name) as image:
            self.assertEqual(image.getpixel((0, 0)), (127, 127, 127))
        with self.assertRaises(FileExistsError):
            render(model, codes, "ade20k-g", self.root, self.root / "g")
