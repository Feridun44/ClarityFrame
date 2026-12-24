import unittest
from motion17 import recover, cv, np


class RecoveryTest(unittest.TestCase):
    def test_flat_and_fine_texture(self):
        for y in (
            np.full((64, 64), 110, np.uint8),
            ((np.indices((64, 64)).sum(0) % 2) * 60 + 70).astype(np.uint8),
        ):
            np.testing.assert_array_equal(recover(y), y)

    def test_blurred_edges(self):
        target = np.full((64, 96), 35, np.uint8)
        target[:, 48:] = 215
        for size in [5, 9, 15]:
            y = cv.blur(target, (size, 1))
            out = recover(y)
            self.assertLess(cv.norm(out, target), cv.norm(y, target))
            self.assertLessEqual(cv.norm(out, y, cv.NORM_INF), 16)
            self.assertTrue(np.all(np.diff(out.astype(int), axis=1) >= 0))

    def test_motion_gate(self):
        from motion17 import moving_edges

        a = np.full((64, 96), 40, np.uint8)
        a[:, 48:] = 200
        a = cv.blur(a, (7, 1))
        y = cv.resize(a, (192, 128))
        p, q = (np.roll(a, k, axis=1) for k in (-8, 8))
        for pair in [(a, a), (None, None), (255 - a, None), (p, a)]:
            np.testing.assert_array_equal(y, moving_edges(y, a, *pair))
        self.assertTrue(np.any(y != moving_edges(y, a, p, q)))
