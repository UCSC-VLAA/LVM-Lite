import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lvm_lite.ucf101 import check_videos, manifest, read_split


class UCF101Test(unittest.TestCase):
    def test_archive_must_match(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_split(b"wrong version")

    def test_order_case_and_line_endings(self):
        self.assertEqual(manifest(["B/b.avi", "A/a.avi"]), b"B/b.avi\nA/a.avi\n")

    def test_missing_or_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "empty.avi").touch()
            with self.assertRaisesRegex(ValueError, "2 missing or empty"):
                check_videos(root, ["missing.avi", "empty.avi"], False)

    @patch("lvm_lite.ucf101.subprocess.run")
    def test_frame_count(self, probe):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "video.avi").write_bytes(b"mock")
            probe.return_value = subprocess.CompletedProcess([], 0, "16\n", "")
            check_videos(root, ["video.avi"], True)
            for count in ("", "N/A", "15"):
                probe.return_value.stdout = count
                with self.assertRaisesRegex(ValueError, "16 frames"):
                    check_videos(root, ["video.avi"], True)
