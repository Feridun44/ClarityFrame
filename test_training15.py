import unittest
import tempfile
from learn15 import torch, np, Path, train


class Restart(unittest.TestCase):
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rng = np.random.default_rng(15)
            for name in ["train", "val"]:
                np.savez(
                    folder / (name + ".npz"),
                    x=rng.uniform(0, 255, (4, 5, 40, 40)).astype("f"),
                    t=rng.normal(0, 1, (4, 80, 80)).astype("f"),
                    w=np.ones((4, 40, 40), "f"),
                )
            train(folder, folder / "one", steps=2, batch=2, dev="cpu")
            train(
                folder,
                folder / "two",
                steps=3,
                batch=2,
                resume=folder / "one/last.pt",
                dev="cpu",
            )
            s = torch.load(
                folder / "two/last.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(s["step"], 3)
            self.assertTrue((folder / "one/best.pt").exists())
            with self.assertRaises(FileExistsError):
                train(folder, folder / "two")
