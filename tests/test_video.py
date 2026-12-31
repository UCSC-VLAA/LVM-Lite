"""Video input, token isolation, batch integrity and offline scoring checks."""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from lvm_lite import video_eval as ev
from lvm_lite.video import VideoGenerator
from lvm_lite.video_io import read_frames, write_video

CODECS = all(find_spec(k) for k in ("decord", "cv2", "imageio_ffmpeg"))


class VideoTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @skipUnless(CODECS, "Install the video extra")
    def test_mp4_roundtrip(self):
        for i in (2, 0, 1):
            Image.new("RGB", (108, 64), (10 + i * 100, 50, 15)).save(self.root / f"{i:02d}.png")
        rgb = read_frames(self.root, [0, 2, 2, 1])
        self.assertEqual(rgb[:, 0, 0, 0].tolist(), [10, 210, 210, 110])
        self.assertEqual(rgb.shape, (4, 256, 256, 3))
        path = self.root / "play.mp4"
        write_video(path, rgb, 6)
        actual = read_frames(path, [1, 3])
        np.testing.assert_allclose(actual, rgb[[1, 3]], atol=8)
        with self.assertRaises(FileExistsError):
            write_video(path, rgb, 6)
        with self.assertRaises(ValueError):
            read_frames(path, [4])

    @skipUnless(CODECS, "Install the video extra")
    def test_generation_and_sidecar(self):
        path = self.root / "sample.mp4"
        for i in range(5):
            Image.new("RGB", (32, 32), (i * 30, 150, 20)).save(self.root / f"{i}.png")
        model = Mock(
            device=torch.device("cpu"), llm_sha256="a" * 64, vq_sha256="b" * 64, replaced_tokens=0
        )
        model.encode.return_value = torch.zeros(3, 256, dtype=torch.long)
        model.generate_codes.return_value = torch.ones(1, 256, dtype=torch.long)
        model.decode.return_value = torch.full((1, 3, 256, 256), 0.95)
        with patch("lvm_lite.video.load_model", return_value=model):
            gen = VideoGenerator(backend="hf", offline=True, device="cpu")
        original_rng = torch.random.get_rng_state()
        record = gen.generate(self.root, path, prompt_frames=3, stride=2, new_frames=1)
        self.assertTrue(torch.equal(original_rng, torch.random.get_rng_state()))
        self.assertEqual(record, json.loads(path.with_suffix(".json").read_text()))
        self.assertEqual(record["indices"], [0, 2, 4])
        self.assertEqual(record["replaced_tokens"], 0)
        self.assertGreater(read_frames(path, [3]).mean(), 235)
        with self.assertRaises(FileExistsError):
            gen.generate(self.root, path)
        with self.assertRaises(ValueError):
            gen.generate(self.root, self.root / "other.mp4", stride=0)

    def test_only_five_frames_are_conditioning(self):
        model = Mock(device=torch.device("cpu"))
        model.encode.side_effect = lambda x: torch.ones(len(x), 256, dtype=torch.long)
        model.generate_codes.return_value = torch.full((2, 2816), 2, dtype=torch.long)
        rgb = np.zeros((2, 16, 256, 256, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            ev.predict(model, model, rgb, 42)
        with torch.random.fork_rng(devices=[]):
            grids = ev.predict(model, model, rgb[:, :5], 42)
        self.assertEqual(tuple(grids.shape), (2, 16, 256))
        self.assertTrue((grids[:, :5] == 1).all())
        self.assertTrue((grids[:, 5:] == 2).all())
        self.assertEqual(model.generate_codes.call_args.args[0].shape, (2, 1280))
        self.assertEqual(model.generate_codes.call_args.kwargs["num_images"], 11)

    def test_diagnostic_cannot_replace_full_scores(self):
        with self.assertRaisesRegex(ValueError, "full run"):
            ev._prefix_diagnostic({}, {"count": 2048}, self.root / "clips.json")
        fake = self.root / "clips.json"
        fake.write_text("{}")
        with self.assertRaisesRegex(ValueError, "official"):
            ev._prefix_diagnostic({}, {"count": 3783}, fake)
        fake.write_text(json.dumps({"clips": [{"path": f"{i % 54}/x.avi"} for i in range(3783)]}))
        data = {"real": np.arange(3783)}
        cfg = {"count": 3783, "fvd_protocol": "google"}
        with (
            patch.object(ev, "CLIPS_SHA", ev.digest(fake)),
            patch.object(ev, "_metrics", return_value={}) as metrics,
        ):
            out = ev._prefix_diagnostic(data, cfg, fake)
        self.assertTrue(out["diagnostic_only"])
        self.assertEqual(out["class_count"], 54)
        self.assertEqual(out["count"], 2048)
        np.testing.assert_array_equal(metrics.call_args.args[0]["real"], np.arange(2048))
        self.assertEqual(len(data["real"]), 3783)

    def test_rescore_and_replay_reject_invalid_settings_before_loading(self):
        cfg = dict(**ev._identity("3b"), count=11, batch_size=8, fvd_protocol="google")
        for bad in ({"count": 0}, {"batch_size": 0}, {"fvd_protocol": "unknown"}):
            with self.subTest(bad=bad), patch.object(ev, "load_tokenizer") as load:
                ev._json(self.root / "settings.json", cfg | bad)
                with self.assertRaises(ValueError):
                    ev.rescore(self.root)
                with self.assertRaises(ValueError):
                    ev.render_clip(self.root, 0, "preview.mp4")
                load.assert_not_called()

    def test_partial_batch_replay_and_corruption(self):
        rng = np.random.default_rng(7)
        cfg = dict(**ev._identity("3b"), count=11, batch_size=8, fvd_protocol="google")
        ev._json(self.root / "settings.json", cfg)
        checksum = ev.digest(self.root / "settings.json")
        parts = []
        for start, n in ((0, 8), (8, 3)):
            data = {k: rng.normal(size=(n, w)).astype("f4") for k, w in ev.FIELDS.items()}
            parts.append(data)
            ev._record(
                self.root,
                checksum,
                start,
                np.zeros((n, 16, 256), dtype=np.uint16),
                data,
                (2, 1),
                1.2,
            )
        result = ev.rescore(self.root, check_codes=True)
        self.assertEqual(result["batches"], 2)
        self.assertFalse(result["full_split"])
        self.assertEqual(result["replaced_tokens"], 4)
        self.assertAlmostEqual(
            result["metrics"]["fvd16"],
            ev.fvd(*[np.concatenate([d[k] for d in parts]) for k in ("real", "pred")]),
        )
        self.assertIn("is10", result["metrics"])
        with (
            patch.object(ev, "load_tokenizer"),
            patch.object(ev, "decode_frames") as decode,
            patch.object(ev, "write_video"),
        ):
            ev.render_clip(self.root, 10, "preview.mp4", offline=True)
            self.assertEqual(decode.call_args.args[1].shape, (16, 256))
            with self.assertRaises(ValueError):
                ev.render_clip(self.root, 11, "preview.mp4")
        (self.root / "00008.npy").unlink()
        self.assertEqual(result, ev.rescore(self.root))
        with self.assertRaises(FileNotFoundError):
            ev.rescore(self.root, check_codes=True)
        (self.root / "00008.npz").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "mismatched"):
            ev.rescore(self.root)
