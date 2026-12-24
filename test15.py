import unittest
import tempfile
from v15 import (
    cv,
    np,
    run,
    correct,
    expanded,
    output,
    geometry,
    predict,
    temporal,
    windows,
    probe,
)
from media15 import Path, sp
from flow15 import motion, maps, warp
from apply14 import Restorer, enlarge
from learn15 import split, allowed, CUTS


class Check(unittest.TestCase):
    def test_flow(self):
        f = np.zeros((40, 60, 2), "f")
        f[:, :, 0] = 2.5
        m = maps(f, 2)
        self.assertEqual(m[0][10, 10], 15)
        self.assertEqual(m[1][10, 10], 10)
        a = np.zeros((80, 120), "f")
        a[10, 15] = 1
        self.assertEqual(warp(a, m)[10, 10], 1)

    def test_cut(self):
        a = np.full((100, 200), 30, np.uint8)
        self.assertEqual(motion(a, a + 100), (None, None))

    def test_zero(self):
        a = np.full((100, 160), 22, np.uint8)
        d = np.ones((200, 320), "f")
        link = (np.zeros((100, 160, 2), "f"), np.zeros_like(a))
        np.testing.assert_array_equal(temporal(a, d, [(d * 4, link)]), d)
        self.assertFalse(temporal(a, d * 0, [(d, (link[0], link[1] + 1))]).any())

    def test_end(self):
        a = (np.ones((120, 80), "uint8"),)
        s = list(windows([a]))
        self.assertEqual(len(s), 1)
        self.assertIsNone(s[0][0])
        self.assertIsNone(s[0][2])
        s = list(windows([a, a, a]))
        self.assertEqual(len(s), 3)
        self.assertIsNone(s[-1][4])

    @unittest.skipUnless(Path("detail14.pt").is_file(), "Requires local detail14.pt")
    def test_legacy(self):
        a = np.random.default_rng(1).integers(0, 255, (480, 848, 3), "uint8")
        m = Restorer()
        y = a[:, :, 0]
        d = m.correction(y)
        x = expanded(a)
        x[:, :, 0] = predict(x[:, :, 0], correct(m.net, y, m.device))
        ref = enlarge(a)
        ref[:, :, 0] = np.rint(np.clip(ref[:, :, 0] + 0.6 * d, 0, 255))
        expected = cv.resize(
            cv.cvtColor(ref, cv.COLOR_YCrCb2BGR),
            (1920, 1088),
            interpolation=cv.INTER_LANCZOS4,
        )[4:-4]
        np.testing.assert_array_equal(output(x, geometry(848, 480)), expected)

    def test_split(self):
        for i in range(495):
            if allowed(i, CUTS):
                self.assertEqual(split(i - 1), split(i + 1))

    @unittest.skipUnless(Path("detail14.pt").is_file(), "Requires local detail14.pt")
    def test_video(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "s.mp4"
            sp.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=red:s=160x90:r=25",
                    "-frames:v",
                    "3",
                    "-colorspace",
                    "bt709",
                    "-pix_fmt",
                    "yuv420p",
                    str(src),
                ],
                check=True,
            )
            run(src, root / "run", ["v14", "off", "on"], "cpu")
            meta = probe(root / "run/on.mp4")
            self.assertEqual(meta[2:], (25, 3))
            self.assertIsNone(meta[1])
            self.assertEqual(meta[0]["color_space"], "bt709")
            self.assertEqual(
                (root / "run/v14.mp4").read_bytes(), (root / "run/off.mp4").read_bytes()
            )
            with self.assertRaises(FileExistsError):
                run(src, root / "run", ["off"])

    def test_color(self):
        from color15 import colors

        old, new = colors()
        self.assertLess(new, old)
        self.assertLess(new, 4)

    def test_vfr(self):
        with tempfile.TemporaryDirectory() as folder:
            v = Path(folder) / "vfr.mp4"
            sp.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=120x80:r=25:d=1",
                    "-vf",
                    "select='not(eq(n,8))'",
                    "-fps_mode",
                    "vfr",
                    str(v),
                ],
                check=True,
            )
            with self.assertRaisesRegex(ValueError, "VFR"):
                probe(v)
