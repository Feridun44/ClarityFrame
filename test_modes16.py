import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from learn15 import CNN
from v15 import probe, run, torch


class IndependentModes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "clip.mp4"
        self.out = self.root / "output"
        missing = patch("v15.DETAIL_PATH", self.root / "missing.pt")
        missing.start()
        self.addCleanup(missing.stop)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=160x90:r=25",
                "-frames:v",
                "3",
                "-colorspace",
                "bt709",
                str(self.src),
            ],
            check=True,
        )

    def test_cubic_without_weights(self):
        with patch("v15.torch.load", side_effect=AssertionError):
            run(self.src, self.out, ["cubic"], "cpu")
        self.assertEqual(probe(self.out / "cubic.mp4")[3], 3)

    def test_cnn_without_legacy_weights(self):
        checkpoint = self.root / "cnn.pt"
        torch.save({"model": CNN().state_dict()}, checkpoint)
        run(self.src, self.out, ["cnn", "cubic"], "cpu", checkpoint=checkpoint)
        for mode in ("cnn", "cubic"):
            self.assertEqual(probe(self.out / (mode + ".mp4"))[3], 3)

    def test_missing_assets_leave_no_directory(self):
        for mode, message in [("on", "detail14.pt"), ("cnn", "--checkpoint")]:
            with self.assertRaisesRegex(FileNotFoundError, message):
                run(self.src, self.out, [mode], "cpu")
            self.assertFalse(self.out.exists())
