"""Exercise the local demo without weight downloads, video codecs or a GPU."""

import io
import json
import re
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from unittest.mock import Mock

from PIL import Image

if find_spec("fastapi") and find_spec("httpx"):
    from fastapi.testclient import TestClient

    from lvm_lite.demo import create_app
else:
    TestClient = None


def _image(color):
    data = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(data, format="PNG")
    return data.getvalue()


@unittest.skipIf(TestClient is None, "Install the demo and test dependencies")
class DemoTests(unittest.TestCase):
    def setUp(self):
        self.paths = []

        def render(prompt, output, **settings):
            self.paths.append(prompt)
            self.contents = (
                [p.read_bytes() for p in sorted(prompt.iterdir())]
                if prompt.is_dir()
                else [prompt.read_bytes()]
            )
            output.write_bytes(b"result")
            return {"model": "1b", "device": "cpu", "secret": "private", "paths": ["/tmp"]}

        self.model = Mock()
        self.model.generate.side_effect = render
        self.factory = Mock(return_value=self.model)
        app = create_app(device="cpu", offline=True, factory=self.factory)
        self.client = TestClient(app, base_url="http://127.0.0.1:7860")
        self.addCleanup(self.client.close)
        self.home = self.client.get("/")
        token = re.search(r'"X-LVM-Token":"([0-9a-f]+)"', self.home.text).group(1)
        self.headers = {"X-LVM-Token": token}
        self.frame = _image("red")

    def submit(self, *files, **overrides):
        settings = dict(
            sizes=[len(f) for f in files],
            prompt_frames=len(files),
            new_frames=1,
            start=0,
            stride=1,
            seed=42,
            top_k=100,
            temperature=1.0,
            fps=6,
        )
        settings.update(overrides)
        headers = {**self.headers, "X-LVM-Settings": json.dumps(settings)}
        return self.client.post("/generate", content=b"".join(files), headers=headers)

    def test_local_page_and_rejected_requests(self):
        self.assertEqual(self.home.status_code, 200)
        self.assertIn("1B · CPU", self.home.text)
        self.assertIn("frame-ancestors 'none'", self.home.headers["Content-Security-Policy"])
        self.assertEqual(self.client.get("/", headers={"host": "other.test"}).status_code, 403)
        self.assertEqual(self.client.post("/generate").status_code, 403)
        headers = {**self.headers, "Origin": "https://other.test"}
        self.assertEqual(self.client.post("/generate", headers=headers).status_code, 403)
        self.assertEqual(self.client.get("/status").status_code, 403)
        self.factory.assert_not_called()

    def test_image_order_cleanup_and_model_reuse(self):
        images = [self.frame, _image("blue"), _image("yellow")]
        result = self.submit(*images, new_frames=11, seed=9)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.headers["content-type"], "video/mp4")
        self.assertEqual(result.content, b"result")
        report = json.loads(result.headers["X-LVM-Run"])
        self.assertEqual(report["seed"], 9)
        self.assertEqual(report["model"], "1b")
        self.assertNotIn("secret", report)
        self.assertNotIn("paths", report)
        self.assertEqual(self.contents, images)
        self.assertFalse(self.paths[0].exists())
        self.assertEqual(self.model.generate.call_args.kwargs["new_frames"], 11)
        self.assertEqual(self.model.generate.call_args.kwargs["seed"], 9)
        self.assertEqual(self.submit(self.frame).status_code, 200)
        self.factory.assert_called_once_with(model="1b", device="cpu", offline=True)

    def test_video_parameters(self):
        clip = b"RIFF1234AVI "
        response = self.submit(clip, prompt_frames=5, start=3, stride=2)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.paths[0].suffix, ".avi")
        self.assertEqual(self.contents, [clip])
        for key, value in [("start", 3), ("stride", 2), ("prompt_frames", 5)]:
            self.assertEqual(self.model.generate.call_args.kwargs[key], value)

    def test_invalid_prompts_before_model_load(self):
        for options in [
            {"new_frames": 12},
            {"seed": -1},
            {"temperature": 0},
            {"sizes": [1]},
            {"prompt_frames": 2},
            {"prompt": "/tmp/input.mp4"},
            {"top_k": True},
        ]:
            with self.subTest(options=options):
                self.assertEqual(self.submit(self.frame, **options).status_code, 400)
        for files in [
            [b"#EXTM3U"],
            [self.frame[:12]],
            [self.frame] * 6,
            [self.frame, b"RIFF1234AVI "],
        ]:
            self.assertEqual(self.submit(*files).status_code, 400)
        self.factory.assert_not_called()

    def test_error_hides_private_details_and_removes_files(self):
        def fail(prompt, **kwargs):
            self.paths.append(prompt)
            raise ValueError("sensitive text")

        self.model.generate.side_effect = fail
        response = self.submit(self.frame)
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("sensitive", response.text)
        self.assertFalse(self.paths[0].exists())
        self.assertEqual(self.client.get("/status", headers=self.headers).json(), {"stage": "idle"})

    def test_progress_and_exclusive_generation(self):
        started, release = threading.Event(), threading.Event()

        def busy(on_progress, output, **kwargs):
            on_progress(7, 256)
            started.set()
            release.wait(timeout=10)
            output.write_bytes(b"done")
            return {}

        self.model.generate.side_effect = busy
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(self.submit, self.frame)
            try:
                self.assertTrue(started.wait(timeout=5))
                state = self.client.get("/status", headers=self.headers).json()
                self.assertEqual(state, {"stage": "sampling", "done": 7, "total": 256})
                self.assertEqual(self.submit(self.frame).status_code, 409)
            finally:
                release.set()
            self.assertEqual(pending.result().status_code, 200)
