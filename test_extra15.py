import unittest
import tempfile
from v15 import cv, np, correct, geometry, output, probe, frames, Encoder
from media15 import Path, sp
from flow15 import motion
from learn15 import features, CNN


class Integrity(unittest.TestCase):
    @unittest.skipUnless(Path("validation.csv").is_file(), "Requires local validation.csv")
    def test_reference(self):
        a = np.loadtxt("validation.csv", delimiter=",")
        self.assertEqual(len(a), 37)
        np.testing.assert_allclose(
            10 * np.log10(255**2 / a[:, 2:6].mean(0)),
            [30.94, 27.79, 31.29, 27.66],
            atol=0.006,
        )
        self.assertEqual((a[:, 4:6] < a[:, 2:4]).sum(0).tolist(), [36, 9])

    def test_flow_direction(self):
        rng = np.random.default_rng(15)
        a = cv.GaussianBlur(rng.integers(0, 256, (240, 320), "uint8"), (5, 5), 1)
        b = np.roll(a, 6, 1)
        f, c = motion(a, b)[0]
        self.assertAlmostEqual(float(np.median(f[20:-20, 20:-20, 0])), 6, delta=0.6)
        self.assertFalse(c[:, -1].any())

    def test_untouched(self):
        a = np.zeros((100, 160), np.uint8)
        self.assertFalse(
            correct(CNN(), features(a, None, None, None, None), "cpu").any()
        )

    def test_geometry(self):
        self.assertEqual(geometry(480, 854), (1080, 1920))
        self.assertEqual(
            output(np.zeros((1708, 960, 3), "uint8"), (1080, 1920)).shape,
            (1920, 1080, 3),
        )

    def test_short(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            p = root / "input.mp4"
            sp.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=blue:s=160x90:r=24",
                    "-frames:v",
                    "1",
                    str(p),
                ],
                check=True,
            )
            with self.assertRaises(EOFError):
                list(frames(p, 2))
            e = Encoder(root / "bad.mp4", p, probe(p), (160, 90))
            try:
                with self.assertRaises(IOError):
                    e.finish(p)
            finally:
                e.clean()
            self.assertFalse((root / "bad.mp4").exists())
