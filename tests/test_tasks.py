"""Offline task tests. No dataset, model, or metric download is required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from lvm_lite.tasks import evaluate, image_metrics, iter_prompts, prepare_codes, prepare_inception
from lvm_lite.tasks.evaluation import city_confusion, city_labels, city_metrics
from lvm_lite.tasks.metrics import frechet_distance
from lvm_lite.tasks.prompts import CITY_COLORS, palette


class _Model:
    device = "cpu"
    vq_sha256 = "a" * 64

    def encode(self, pixels):
        return (pixels[:, 0, 0, 0] * 255).round().long()[:, None].expand(-1, 256)

    def generate_codes(self, prompt, **kwargs):
        self.options = kwargs
        return prompt[:, -256:]

    def decode(self, codes):
        return torch.full((len(codes), 3, 256, 256), 0.5)


class TaskTests(TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(threads, 2))

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = _Model()
        for rgb, label in [(7, 1), (13, 2), (23, 3), (43, 4)]:
            split = "training" if rgb == 7 else "validation"
            name = f"ADE_{rgb:03d}"
            folder = self.root / "images" / split
            masks = self.root / "annotations" / split
            folder.mkdir(parents=True, exist_ok=True)
            masks.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (11, 7), (rgb,) * 3).save(folder / (name + ".jpg"))
            Image.new("L", (11, 7), label).save(masks / (name + ".png"))

    def test_prompt_order_and_cache_across_models(self):
        cache = self.root / "codes"
        info = prepare_codes(self.model, "ade20k-g", self.root, cache, batch_size=2)
        self.assertEqual(info["grids"], 5)
        colors = palette("ade20k-g")
        second_model = _Model()
        with patch.object(second_model, "encode", side_effect=AssertionError("cache miss")):
            batches = list(
                iter_prompts(second_model, "ade20k-g", self.root, code_cache=cache, batch_size=2)
            )
        self.assertEqual([b[0].shape for b in batches], [(2, 768), (1, 768)])
        self.assertEqual(batches[0][0][0, ::256].tolist(), [colors[1, 0], 7, colors[2, 0]])
        self.assertEqual(batches[1][1][0].name, "ADE_043.jpg")
        batch, _, _ = next(iter_prompts(self.model, "ade20k-d", self.root, limit=1))
        self.assertEqual(batch[0, ::256].tolist(), [7, colors[1, 0], 13])
        second_model.vq_sha256 = "b" * 64
        other = prepare_codes(second_model, "ade20k-g", self.root, cache)
        self.assertNotEqual(info["cache"], other["cache"])
        Image.new("L", (11, 7), 9).save(self.root / "annotations/validation/ADE_013.png")
        changed = prepare_codes(self.model, "ade20k-g", self.root, cache)
        self.assertNotEqual(info["cache"], changed["cache"])

    def test_generation_sampling_and_storage(self):
        out = self.root / "run"
        info = evaluate(self.model, "ade20k-g", self.root, out, batch_size=2)
        self.assertEqual(info["count"], 3)
        self.assertEqual(
            self.model.options, dict(num_images=1, temperature=1.0, top_k=100, do_sample=True)
        )
        with Image.open(out / "pred/ADE_013.png") as img:
            self.assertEqual(img.getpixel((0, 0)), (127, 127, 127))
        with self.assertRaises(FileExistsError):
            evaluate(self.model, "ade20k-g", self.root, out)
        with self.assertRaises(ValueError):
            list(iter_prompts(self.model, "ade20k-g", self.root, support="ADE_013.jpg"))

    def test_cityscapes_ids_and_ties(self):
        rendered = torch.tensor(CITY_COLORS[18]).reshape(3, 1, 1).float() / 255
        labels = city_labels(rendered.expand(-1, 256, 256), (7, 13))
        self.assertEqual(labels.shape, (7, 13))
        self.assertTrue((labels == 17).all())
        target = np.array([[0, 7, 7, 8, 255]], dtype=np.uint8)
        pred = np.array([[8, 7, 0, 7, 8]], dtype=np.uint8)
        result = city_metrics(city_confusion(target, pred))
        self.assertEqual(result["scored_pixels"], 3)
        self.assertAlmostEqual(result["miou"], 1 / 6)
        self.assertAlmostEqual(result["pixel_accuracy"], 1 / 3)

    def test_cityscapes_layout(self):
        for split in ("train", "val"):
            rgb = self.root / "leftImg8bit" / split / "town"
            labels = self.root / "gtFine" / split / "town"
            rgb.mkdir(parents=True)
            labels.mkdir(parents=True)
            Image.new("RGB", (9, 8), (19, 19, 19)).save(rgb / "town_000_leftImg8bit.png")
            Image.new("L", (9, 8), 7).save(labels / "town_000_gtFine_labelIds.png")
        ids, _, _ = next(iter_prompts(self.model, "cityscapes-g", self.root))
        self.assertEqual(ids[0, ::256].tolist(), [128, 19, 128])
        info = evaluate(self.model, "cityscapes-d", self.root, self.root / "city")
        self.assertEqual(info["scored_pixels"], 72)

    def test_fid_algebra(self):
        x = np.array([[-1, 0], [0, 0], [1, 0]])
        self.assertAlmostEqual(frechet_distance(x, x), 0)
        self.assertAlmostEqual(frechet_distance(x, x * 3 + [2, 1]), 4 + 5)
        self.assertAlmostEqual(frechet_distance(x, x[:, ::-1]), 2)
        self.assertAlmostEqual(frechet_distance(np.eye(6)[:3], np.eye(6)[:3]), 0)
        with self.assertRaises(ValueError):
            frechet_distance(x[:1], x)
        with self.assertRaises(ValueError):
            frechet_distance(x, np.full_like(x, np.nan, dtype=float))

    def test_no_silent_download_or_mismatched_set(self):
        suspect = self.root / "inception.pth"
        suspect.write_bytes(b"untrusted")
        with self.assertRaises(ValueError):
            prepare_inception(suspect)
        with self.assertRaises(ValueError):
            image_metrics(self.root / "images/training", self.root / "images/validation", suspect)

    def test_ade20k_both_conventions(self):
        out = self.root / "ade"
        info = evaluate(self.model, "ade20k-d", self.root, out, batch_size=2)
        self.assertEqual(info["count"], 3)
        self.assertEqual(info["scored_pixels"], 3 * 11 * 7)
        self.assertEqual(info["legacy_classes"], 3)
        self.assertEqual(np.load(out / "generated_codes.npy").shape, (3, 256))
        with Image.open(out / "pred/ADE_013.png") as img:
            self.assertEqual(img.mode, "L")
            self.assertEqual(img.size, (11, 7))
