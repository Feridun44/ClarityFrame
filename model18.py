"""Paired luma training with additional line-spread degradation."""

import sys
import cv2 as cv
import numpy as np
import torch
from torch import nn


def network():
    layers = [nn.Conv2d(1, 24, 5, padding=2), nn.LeakyReLU(0.1)]
    for _ in range(5):
        layers.extend([nn.Conv2d(24, 24, 3, padding=1), nn.LeakyReLU(0.1)])
    return nn.Sequential(*layers, nn.Conv2d(24, 4, 3, padding=1), nn.PixelShuffle(2))


def pairs(low, high):
    a, b = cv.VideoCapture(low), cv.VideoCapture(high)
    ratio = b.get(5) / a.get(5)
    for i in np.linspace(2, int(a.get(7)) - 4, 48, dtype=int):
        frames = []
        for cap, j in [(a, i), (b, round(i * ratio))]:
            cap.set(1, int(j))
            frames.append(cv.cvtColor(cap.read()[1], cv.COLOR_BGR2YCrCb)[:, :, 0])
        x, t = frames
        h, w = x.shape
        if cv.absdiff(x, cv.resize(t, (w, h), interpolation=cv.INTER_AREA)).mean() < 7:
            yield x, cv.resize(t, (2 * w, 2 * h), interpolation=cv.INTER_AREA)
    a.release()
    b.release()


def smear(x, length, angle):
    k = np.zeros((9, 9), np.float32)
    dx, dy = np.rint(length * np.array([np.cos(angle), np.sin(angle)]) / 2).astype(int)
    cv.line(k, (4 - dx, 4 - dy), (4 + dx, 4 + dy), 1)
    return cv.filter2D(x, -1, k / k.sum())


def train(paths, dest):
    rng = np.random.default_rng(18)
    torch.manual_seed(18)
    data = []
    for low, high in zip(paths[::2], paths[1::2]):
        start = len(data)
        for a, t in pairs(low, high):
            for _ in range(48):
                y, x = rng.integers(0, np.array(a.shape) - 48)
                patch = a[y : y + 48, x : x + 48]
                if patch.std() < 6:
                    continue
                if rng.random() < 0.63:
                    patch = smear(patch, rng.uniform(2, 7), rng.uniform(0, np.pi))
                target = t[2 * y : 2 * y + 96, 2 * x : 2 * x + 96].astype("f")
                base = cv.resize(patch, (96, 96), interpolation=cv.INTER_CUBIC)
                data.append((patch.copy(), target - base))
        print("patches", len(data) - start, flush=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = network().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    steps = 1500
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    inputs, labels = [
        torch.tensor(np.stack(arr), device=dev, dtype=torch.float32).unsqueeze(1)
        for arr in zip(*data)
    ]
    inputs = (inputs - 128) / 64
    for i in range(steps):
        idx = torch.randint(len(data), (16,), device=dev)
        error = (model(inputs[idx]) * 32 - labels[idx])[:, :, 12:-12, 12:-12]
        loss = (
            (error.square() + 1).sqrt().mean()
            + 0.15 * error.diff(dim=3).abs().mean()
            + 0.15 * error.diff(dim=2).abs().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (i + 1) % 250 == 0:
            print(i + 1, loss.item(), flush=True)
            torch.save(
                dict(model=model.state_dict(), steps=i + 1, patches=len(data)), dest
            )


if __name__ == "__main__":
    train(sys.argv[2:], sys.argv[1])
