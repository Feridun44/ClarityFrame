import torch
import cv2 as cv
import numpy as np
import sys
import argparse
import os
from torch import nn
from pathlib import Path
from flow15 import motion, warp, maps
from spatial15 import align
from media15 import probe, frames
from v15 import device, expanded

CUTS = [0, 112, 212, 246, 284, 320, 352, 388, 423, 459, 495]


def split(i):
    return "train" if i < 352 else "val" if i < 423 else "test"


def allowed(i, cuts):
    return i > 0 and i + 1 < cuts[-1] and i not in cuts and i + 1 not in cuts


def features(y, p, q, left_link, r):
    a = y.astype("f")
    layers = [a]
    for b, link in ((p, left_link), (q, r)):
        if b is None or link is None:
            z, c = a, np.zeros_like(a)
        else:
            f, c = link
            z = a + c * (warp(b.astype("f"), maps(f)) - a)
        layers.extend([z, c * 32 + 128])
    return np.stack(layers)


def make(low, high, dest, cuts=CUTS, stride=8):
    lm, hm = probe(low), probe(high)
    rate = hm[2] / lm[2]
    if cuts[-1] != lm[3] or rate.denominator != 1 or hm[3] != lm[3] * rate:
        raise ValueError("Provide matching CFR clips and cuts")
    out = Path(dest)
    out.mkdir(exist_ok=False)
    rng = np.random.default_rng(15)

    def ys(path, n):
        return (
            cv.cvtColor(z, cv.COLOR_BGR2YCrCb)[:, :, 0].copy() for z in frames(path, n)
        )

    lows = ys(low, lm[3])
    highs = ys(high, hm[3])
    p = None
    y = next(lows)
    for i, q in enumerate(lows):
        h = next(highs)
        for _ in range(int(rate) - 1):
            next(highs)
        if allowed(i, cuts) and i % stride == stride // 2 and i < cuts[-3]:
            part = "train" if i < cuts[-5] else "val"
            z, w = align(y, h)
            x = features(y, p, q, motion(y, p)[0], motion(y, q)[0])
            raw = z - expanded(y).astype("f")
            residual = raw - cv.GaussianBlur(raw, (0, 0), 3.4)
            points = []
            for _ in range(100):
                a, b = [int(rng.integers(4, k - 44)) for k in y.shape]
                if (
                    w[a : a + 40, b : b + 40].mean() > 0.55
                    and y[a : a + 40, b : b + 40].std() > 4
                ):
                    points.append((a, b))
            if points:

                def crop(img, k):
                    return np.stack(
                        [
                            img[..., a * k : (a + 40) * k, b * k : (b + 40) * k]
                            for a, b in points
                        ]
                    )

                np.savez(
                    out / f"{part}{i}.npz",
                    x=crop(x, 1),
                    t=crop(residual, 2),
                    w=crop(w, 1),
                )
        if i >= cuts[-3]:
            break
        p, y = y, q


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(5, 24, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(24, 4, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, x):
        z = x[:, [0, 1, 3]]
        z = z - nn.functional.avg_pool2d(z, 7, 1, 3, count_include_pad=False)
        return self.body(torch.cat((z, x[:, [2, 4]]), 1))


def loadnet(path, dev):
    model = CNN()
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model"]
    )
    return model.to(dev).eval()


def train(
    root, dest, steps=500, batch=12, seed=15, resume=None, dev="auto", tiny=False
):
    out = Path(dest)
    out.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    dev = device(dev)

    def dataset(split):
        data = [dict(np.load(f)) for f in sorted(Path(root).glob(split + "*.npz"))]
        return [
            torch.from_numpy(np.concatenate([d[k] for d in data]))
            for k in ("x", "t", "w")
        ]

    X, T, W = dataset("train")
    V = dataset("val")
    if tiny:
        X, T, W = [z[:8] for z in (X, T, W)]
    cfg = dict(seed=seed, batch=batch, steps=steps, tiny=tiny)
    net = CNN().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 0.00008)
    start = 0
    best = float("inf")
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start = state["step"]
        best = state["best"]
        prior_best = Path(resume).with_name("best.pt")
        if prior_best.exists():
            import shutil

            shutil.copyfile(prior_best, out / "best.pt")
        else:
            best = float("inf")
        gen.set_state(state["rng"])
        torch.set_rng_state(state["torch_rng"])
        if steps <= start:
            raise ValueError("increase steps")
        if steps != state["config"]["steps"]:
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, steps - start, 0.00004
            )

    def loss(x, t, w):
        est = net((x.to(dev) - 128) / 32) * 32
        bound = nn.functional.max_pool2d(x[:, 0:1], 5, 1, 2) + nn.functional.max_pool2d(
            -x[:, 0:1], 5, 1, 2
        )
        bound = nn.functional.interpolate(
            (bound * 0.38).clamp(max=26),
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        ).to(dev)
        err = (est.clamp(-bound, bound) - t[:, None].to(dev))[:, :, 10:-10, 10:-10]
        mask = nn.functional.interpolate(w[:, None].to(dev), scale_factor=2)[
            :, :, 10:-10, 10:-10
        ]
        return (mask * (err.square() + 0.25).sqrt()).sum() / (mask.sum() + 1)

    print(len(X), len(V[0]), flush=True)
    for step in range(start + 1, steps + 1):
        idx = torch.randint(len(X), (batch,), generator=gen)
        net.train()
        opt.zero_grad(set_to_none=True)
        cost = loss(X[idx], T[idx], W[idx])
        cost.backward()
        opt.step()
        sched.step()
        if step in (1, steps) or step % 100 == 0:
            net.eval()
            with torch.no_grad():
                valid = np.mean(
                    [
                        loss(*(z[i : i + batch] for z in V)).item()
                        for i in range(0, len(V[0]), batch)
                    ]
                )
            print(step, cost.item(), valid, flush=True)
            better = valid < best
            best = min(best, float(valid))
            state = dict(
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                step=step,
                config=cfg,
                best=float(best),
                rng=gen.get_state(),
                torch_rng=torch.get_rng_state(),
            )
            for name in ["last", "best"] if better else ["last"]:
                torch.save(state, out / "writing.tmp")
                os.replace(out / "writing.tmp", out / (name + ".pt"))


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(
            *sys.argv[2:5],
            cuts=list(map(int, sys.argv[5].split(","))) if len(sys.argv) > 5 else CUTS,
        )
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("root")
        cli.add_argument("dest")
        for k, v in [("steps", 500), ("batch", 12), ("seed", 15)]:
            cli.add_argument("--" + k, type=int, default=v)
        cli.add_argument("--tiny", action="store_true")
        cli.add_argument("--resume")
        cli.add_argument("--dev", default="auto")
        train(**vars(cli.parse_args(sys.argv[2:])))
