import unittest

import cv2
import numpy as np

from align14 import HIGH, LOW, OUT, align


def pair(shift):
    """Low frame, high frame moved by `shift` low-res pixels, ideal output."""
    noise = np.random.default_rng(14).uniform(30, 225, (34, 60)).astype(np.float32)
    base = np.clip(cv2.resize(noise, HIGH[::-1], interpolation=cv2.INTER_CUBIC), 0, 255).astype(np.uint8)
    move = np.float32([[1, 0, shift * HIGH[1] / LOW[1]], [0, 1, 0]])
    high = cv2.warpAffine(base, move, HIGH[::-1], borderMode=cv2.BORDER_REFLECT)
    low, ideal = (cv2.resize(base, s[::-1], interpolation=cv2.INTER_AREA) for s in (LOW, OUT))
    return low, high, ideal.astype(np.float32)


class AlignTest(unittest.TestCase):
    def test_small_shift_is_aligned_and_trusted(self):
        low, high, ideal = pair(3)
        out, mask = align(low, high)
        self.assertEqual((out.shape, mask.shape, out.dtype, mask.dtype), (OUT, LOW, np.float32, np.float32))
        self.assertTrue(out.min() >= 0 and out.max() <= 255 and mask.min() >= 0 and mask.max() <= 1)
        self.assertLess(np.abs(out - ideal)[60:-60, 60:-60].mean(), 4)
        self.assertGreater(mask[30:-30, 30:-30].mean(), .8)

    def test_changed_content_and_large_shift_are_rejected(self):
        low, high, _ = pair(0)
        yy, xx = np.mgrid[:240, :280]
        high[400:640, 800:1080] = ((yy // 12 + xx // 12) % 2 * 255).astype(np.uint8)
        mask = align(low, high)[1]
        self.assertLess(mask[195:270, 375:470].mean(), .1)
        self.assertGreater(mask[40:140, 40:300].mean(), .8)
        low, high, _ = pair(10)
        self.assertLess(align(low, high)[1][30:-30, 30:-30].mean(), .15)


if __name__ == "__main__":
    unittest.main()
