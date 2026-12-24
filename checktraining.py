from learn15 import torch, np, Path, CNN, loadnet


def check():
    s = torch.load("tiny/last.pt", map_location="cpu", weights_only=True)
    r = torch.load("resume/last.pt", map_location="cpu", weights_only=True)
    assert (s["step"], r["step"]) == (60, 65)
    assert any(not torch.equal(t, r["model"][k]) for k, t in s["model"].items())
    torch.manual_seed(15)
    z = np.load(sorted(Path("patches").glob("train*.npz"))[0])
    x = torch.tensor(z["x"][:8])
    t = torch.tensor(z["t"][:8])
    w = torch.tensor(z["w"][:8]).repeat_interleave(2, 1).repeat_interleave(2, 2)
    with torch.no_grad():
        for model in (
            CNN(),
            loadnet("tiny/last.pt", "cpu"),
            loadnet("resume/last.pt", "cpu"),
        ):
            e = (model((x - 128) / 32)[:, 0] * 32 - t).abs()
            print(float((w * e).sum() / w.sum()))


check()
