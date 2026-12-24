import cv2 as cv
import numpy as np
from functools import lru_cache

cv.setNumThreads(3)


def unit(a):
    return np.clip(a, 0, 1)


@lru_cache(6)
def grid(h, w):
    return np.meshgrid(np.arange(w, dtype="f"), np.arange(h, dtype="f"))


def maps(f, scale=1):
    h, w = f.shape[:2]
    if scale != 1:
        f = cv.resize(f, (w * scale, h * scale)) * scale
    x, y = grid(h * scale, w * scale)
    return x + f[..., 0], y + f[..., 1]


def warp(a, xy):
    return cv.remap(a, *xy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def motion(a, b):
    h, w = a.shape

    def small(x):
        return cv.resize(x, (w // 2, h // 2), interpolation=cv.INTER_AREA)

    u, v = small(a), small(b)
    if cv.absdiff(u, v).mean() > 32:
        return None, None
    dis = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    f, g = [cv.resize(dis.calc(i, j, None), (w, h)) * 2 for i, j in ((u, v), (v, u))]

    def link(a, b, f, g):
        x, y = maps(f)
        diff = cv.absdiff(a, warp(b, (x, y))).astype("f")
        if diff.mean() > 14:
            return None
        fb = f + warp(g, (x, y))
        trust = unit((1.6 - cv.magnitude(*cv.split(fb))) / 1.2)
        trust *= unit((15 - cv.blur(diff, (5, 5))) / 11) * unit((22 - diff) / 15)
        trust *= unit((36 - cv.magnitude(*cv.split(f))) / 12)
        trust *= (x >= 1) & (y >= 1) & (x < w - 2) & (y < h - 2)
        return f, cv.erode(trust, np.ones((3, 3), "uint8"))

    return link(a, b, f, g), link(b, a, g, f)


def limit(a):
    k = np.ones((5, 5), "uint8")
    return cv.resize(
        np.minimum(26, (cv.dilate(a, k) - cv.erode(a, k)).astype("f") * 0.38),
        None,
        fx=2,
        fy=2,
    )


def temporal(y, d, neighbors):
    change = np.zeros_like(d)
    for ref, link in neighbors:
        if link is None or ref is None:
            continue
        f, c = link
        diff = warp(ref, maps(f, 2)) - d
        conf = cv.resize(c, None, fx=2, fy=2) * unit((14 - abs(diff)) / 9)
        change += 0.18 * conf * np.clip(diff, -6, 6)
    bound = limit(y)
    return np.where(change == 0, d, np.clip(d + change, -bound, bound))


def windows(frames):
    it = iter(frames)
    a = next(it, None)
    p = prev = None
    while a is not None:
        b = next(it, None)
        nxt, back = (None, None) if b is None else motion(a[0], b[0])
        yield p, a, b, prev, nxt
        p, a, prev = a, b, back
