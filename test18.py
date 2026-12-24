import unittest
from restore18 import enhance, load
from model18 import network, torch, np, smear
import tempfile
from pathlib import Path


class ModelTests(unittest.TestCase):
    def test_shape_and_flat(self):
        net = network().eval()
        for level in (0, 128, 255):
            a = np.full((32, 49), level, np.uint8)
            out = enhance(net, a, "cpu")
            self.assertEqual(out.shape, (64, 98))
            self.assertEqual(out.dtype, np.uint8)
            self.assertEqual(out.max(), out.min())
            self.assertLessEqual(abs(int(out.min()) - level), 4)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "new.pt"
            model = network().eval()
            torch.save({"model": model.state_dict()}, p)
            a = np.arange(1024, dtype=np.uint8).reshape(32, 32)
            np.testing.assert_array_equal(
                enhance(model, a, "cpu"), enhance(load(p, "cpu"), a, "cpu")
            )

    def test_smear(self):
        a = np.zeros((32, 32), np.uint8)
        a[:, 16:] = 255
        np.testing.assert_array_equal(smear(a, 5, np.pi / 2), a)
        self.assertTrue(np.any(smear(a, 5, 0) != a))
