"""One bounded inverse-blur step along reliable local motion."""

from flow15 import cv, np, unit, maps, warp


def restore(y, links, gain=1.0):
    src = y.astype("f")
    delta = np.zeros_like(src)
    mass = np.zeros_like(src)
    for link in links:
        if link is None:
            continue
        flow, trust = link
        speed = cv.magnitude(*cv.split(flow))
        weight = trust * unit((speed - 1.5) / 5)
        step = flow * np.minimum(0.22, 1.6 / np.maximum(speed, 0.1))[..., None]
        offset = cv.resize(step, (y.shape[1], y.shape[0])) * 2
        plus = warp(src, maps(offset))
        minus = warp(src, maps(-offset))
        w = cv.resize(weight, (y.shape[1], y.shape[0]))
        # Prefer monotone transitions over fine oscillating textures.
        a, b = plus - src, src - minus
        edge = unit((np.abs(plus - minus) - 5) / 18)
        edge *= unit(1 + np.minimum(a * b, 0) / 24)
        delta += w * edge * (b - a) * 0.5
        mass += w
    delta = np.clip(gain * delta / np.maximum(mass, 1), -7, 7)
    kernel = np.ones((7, 7), np.uint8)
    return np.rint(
        np.clip(src + delta, cv.erode(y, kernel), cv.dilate(y, kernel))
    ).astype(np.uint8)
