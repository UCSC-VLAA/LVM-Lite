"""CPU checks for CLI routing, checkpoint errors, and verified local caches."""

import hashlib
import io
import sys
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError

from lvm_lite import _weights, video_eval
from lvm_lite.__main__ import main
from lvm_lite.model import model_spec, resolve_checkpoint


class ReleaseTests(TestCase):
    def test_cli_dispatch_preserves_argv(self):
        original = sys.argv.copy()
        commands = dict(
            video="--prompt", benchmark="--rescore", finetune="--manifest", replay="--run"
        )
        if find_spec("fastapi") and find_spec("uvicorn"):
            commands["demo"] = "--port"
        for name, option in commands.items():
            with self.subTest(name=name), redirect_stdout(io.StringIO()) as text:
                with self.assertRaises(SystemExit) as exit_status:
                    main([name, "--help"])
                self.assertEqual(exit_status.exception.code, 0)
                self.assertIn(f"lvm-lite {name}", text.getvalue())
                self.assertIn(option, text.getvalue())
                self.assertEqual(sys.argv, original)

    def test_model_manifests(self):
        one, three = model_spec("1b"), model_spec("3b")
        self.assertEqual(one["vq"], three["vq"])
        self.assertNotEqual(one["llm"]["sha256"], three["llm"]["sha256"])
        with self.assertRaises(ValueError):
            model_spec("../configs/1b")

    def test_missing_checkpoint_guidance(self):
        item = model_spec("3b")["llm"]
        with patch("lvm_lite.model.hf_hub_download") as download:
            download.side_effect = RepositoryNotFoundError("private")
            with self.assertRaisesRegex(PermissionError, "hf auth login"):
                resolve_checkpoint(item)
            download.side_effect = LocalEntryNotFoundError("empty")
            with self.assertRaisesRegex(FileNotFoundError, "local checkpoint"):
                resolve_checkpoint(item, offline=True)
            self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_missing_access_stops_before_dataset_transfer(self):
        with (
            patch.object(video_eval, "resolve_checkpoint", side_effect=PermissionError),
            patch.object(video_eval, "prepare") as dataset,
        ):
            with self.assertRaises(PermissionError):
                video_eval.main(["--download", "--model", "3b", "--device", "cpu"])
            dataset.assert_not_called()

    def test_verified_cache_reuse_and_size_limit(self):
        blob = b"scoring fixture"
        expected = hashlib.sha256(blob).hexdigest()
        with TemporaryDirectory() as tmp, patch("lvm_lite._weights.urlopen") as fetch:
            path = Path(tmp) / "weights"
            fetch.return_value = io.BytesIO(blob)
            with self.assertRaisesRegex(ValueError, "Oversized"):
                _weights.prepare(path, "example", expected, max_bytes=len(blob) - 1)
            self.assertEqual(list(path.parent.iterdir()), [])
            fetch.return_value = io.BytesIO(blob)
            _weights.prepare(path, "example", expected, max_bytes=len(blob))
            fetch.reset_mock()
            self.assertEqual(_weights.prepare(path, "example", expected), path)
            self.assertEqual(path.read_bytes(), blob)
            fetch.assert_not_called()
