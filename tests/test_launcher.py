"""Exercise the documented presets without downloading data or starting a GPU."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "run.sh"


class LauncherTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        python = self.root / "bin/python"
        python.parent.mkdir()
        python.write_text(
            '#!/bin/bash\n'
            'if [[ $1 == -c ]]; then [[ $2 == "import hashlib"* ]] && echo test; exit 0; fi\n'
            'if [[ $2 == pip ]]; then exit 0; fi\n'
            'printf "%s\\0" "$@"\nprintf "\\n"\n'
        )
        python.chmod(0o755)

    def launch(self, *args, batch="", status=0):
        proc = subprocess.run(
            ["bash", str(LAUNCHER), *args],
            cwd=self.root,
            env={**os.environ, "LVM_VENV": str(self.root), "LVM_BATCH_SIZE": batch},
            text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(proc.returncode, status, proc.stderr)
        return [line.rstrip("\0").split("\0")[2:] for line in proc.stdout.splitlines()]

    def test_video_presets(self):
        for model, batch in (("1b", "64"), ("3b", "32")):
            self.assertEqual(self.launch("ucf101", model), [[
                "benchmark", "--download", "--device", "cuda", "--model", model,
                "--batch-size", batch,
            ]])
        self.assertEqual(self.launch("ucf101", "1b", batch="4")[0][-1], "4")

    def test_both_image_tasks(self):
        (self.root / "ADE data").mkdir()
        prepare, validate, *runs = self.launch("ade20k", "3b", "ADE data")
        self.assertEqual(validate, ["validate", "--root", "ADE data"])
        self.assertEqual(prepare, ["prepare", "--model", "3b", "--inception", "weights/inception.pth"])
        for args, task in zip(runs, ("ade20k-d", "ade20k-g"), strict=True):
            self.assertEqual(args, [
                "evaluate", "--model", "3b", "--task", task, "--root", "ADE data",
                "--device", "cuda", "--offline", "--legacy-zero", "--seed", "42",
                "--batch-size", "64", "--inception", "weights/inception.pth",
                "--cache", "outputs/tokens", "--output", "outputs/3b-" + task,
            ])

    def test_automatic_image_download(self):
        prepare, extract, *runs = self.launch("ade20k", "1b")
        self.assertEqual(prepare[:3], ["prepare", "--model", "1b"])
        self.assertEqual(extract, ["extract", "--download", "--root", "data/ADEChallengeData2016"])
        self.assertEqual(len(runs), 2)
        for args in runs:
            self.assertEqual(args[args.index("--root") + 1], extract[-1])

    def test_invalid_input_and_existing_results_stop_before_setup(self):
        self.launch("ucf101", "bad", status=2)
        self.launch("ucf101", "1b", batch="0", status=2)
        self.launch("ade20k", "1b", "missing", status=2)
        (self.root / "outputs/1b-ade20k-g").mkdir(parents=True)
        self.launch("ade20k", "1b", ".", status=2)
        self.assertEqual(list(self.root.glob(".lvm-*")), [])
