import unittest

from lvm_lite.video_splits import parse_listing, verified


class VideoSplitTests(unittest.TestCase):
    def test_structure_and_whitespace(self):
        clips = ["abc01234567_000010_000020.mp4", "_-401234567_000000_000010.mp4"]
        lines = ["val:", "class one", "", "val/class one:", clips[0], " ", clips[1]]
        self.assertEqual(parse_listing(lines), (clips, 1))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_listing(lines + clips)
        with self.assertRaisesRegex(ValueError, "filename"):
            parse_listing(lines + ["broken.mp4"])
        with self.assertRaisesRegex(ValueError, "sections"):
            parse_listing(lines + ["val/undeclared:"])

    def test_reject_modified_metadata(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verified(b"unexpected", "0" * 64)
