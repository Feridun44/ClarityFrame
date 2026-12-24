from pathlib import Path
import unittest
from pairs import held
from apply14 import Restorer,np,torch

class Model(unittest.TestCase):
    def test_split(self):
        self.assertEqual(sum(held(i) for i in range(433)),160)
    @unittest.skipUnless(Path("detail14.pt").is_file(), "Requires local detail14.pt")
    def test_flat(self):
        m=Restorer()
        for v in [0,90,250]:
            d=m.correction(np.full((480,848),v,np.uint8))
            self.assertEqual(d.shape,(960,1696))
            self.assertFalse(d.any())
    @unittest.skipUnless(Path("detail14.pt").is_file(), "Requires local detail14.pt")
    def test_bounds(self):
        m=Restorer()
        y=np.random.default_rng(42).integers(0,256,(480,848),dtype=np.uint8)
        d=m.correction(y)
        self.assertTrue(np.isfinite(d).all())
        self.assertLessEqual(abs(d).max(),26)
    def test_hybrid(self):
        from hybrid import add
        a=np.full((72,128),49,np.uint8)
        np.testing.assert_array_equal(add(a,np.ones_like(a,dtype='f')),a)
        a[:,64:]=100
        np.testing.assert_array_equal(add(a,np.zeros_like(a,dtype='f')),a)
