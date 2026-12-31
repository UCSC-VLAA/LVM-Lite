import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lvm_lite.data import download_ade, extract_ade, verify_ade


class ArchiveTests(unittest.TestCase):
    def test_download_checks_existing_subset_before_network(self):
        with tempfile.TemporaryDirectory() as work, patch("lvm_lite._weights.urlopen") as fetch:
            with self.assertRaisesRegex(ValueError, "2,000"):
                download_ade(work)
            fetch.assert_not_called()

    def test_invalid_download_leaves_no_dataset_or_temporary_files(self):
        with tempfile.TemporaryDirectory() as work, patch("lvm_lite._weights.urlopen") as fetch:
            fetch.return_value = io.BytesIO(b"invalid zip")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                download_ade(Path(work) / "subset")
            self.assertEqual(list(Path(work).iterdir()), [])

    def test_reject_incomplete_directory(self):
        with tempfile.TemporaryDirectory() as work:
            with self.assertRaisesRegex(ValueError, "2,000"):
                verify_ade(work)

    def test_reject_bad_archive_before_extraction(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "subset"
            archive = Path(work) / "bad.zip"
            archive.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "official"):
                extract_ade(archive, root)
            self.assertFalse(root.exists())
            root.mkdir()
            with self.assertRaises(FileExistsError):
                extract_ade(archive, root)
