import unittest
from motion16 import cv, np, restore


class MotionTest(unittest.TestCase):
    def setUp(self):
        self.flow = np.zeros((32, 48, 2), "f")
        self.flow[:, :, 0] = 8
        self.conf = np.ones((32, 48), "f")
        self.target = np.full((64, 96), 40, "uint8")
        self.target[:, 48:] = 210
        self.y = cv.blur(self.target, (9, 1))

    def test_blurred_step(self):
        v = restore(self.y, [(self.flow, self.conf)])
        self.assertLess(cv.norm(v, self.target), cv.norm(self.y, self.target))
        self.assertLessEqual(cv.norm(v, self.y, cv.NORM_INF), 7)
        self.assertEqual((v.min(), v.max()), (40, 210))

    def test_cut_occlusion_and_static(self):
        for link in (None, (self.flow, self.conf * 0), (self.flow * 0, self.conf)):
            np.testing.assert_array_equal(self.y, restore(self.y, [link]))

    def test_parallel_edge(self):
        np.testing.assert_array_equal(
            self.y, restore(self.y, [(self.flow[:, :, ::-1], self.conf)])
        )
