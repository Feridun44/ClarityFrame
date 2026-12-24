"""Align an imperfect high-res render to its low-res frame (CPU, numpy + cv2)."""

import cv2
import numpy as np

MAX_SHIFT = 6.0  # low-res pixels


def _fall(x, good, bad):
    """1 at `good`, 0 at `bad`, linear between."""
    return np.clip((bad - x) / (bad - good), 0, 1)


def align(low, high):
    LOW = low.shape
    HIGH = high.shape
    OUT = tuple(2 * x for x in LOW)
    if (
        low.shape != LOW
        or high.shape != HIGH
        or low.dtype != np.uint8
        or high.dtype != np.uint8
    ):
        raise ValueError(f"expected uint8 {LOW} and {HIGH}")
    small = cv2.resize(high, LOW[::-1], interpolation=cv2.INTER_AREA)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    fwd, bwd = dis.calc(low, small, None), dis.calc(small, low, None)

    # Sample the original high frame once, using pixel-centre coordinates.
    flow = cv2.resize(fwd, OUT[::-1], interpolation=cv2.INTER_LINEAR)
    y, x = np.mgrid[: OUT[0], : OUT[1]].astype(np.float32)
    mx = ((x + 0.5) / 2 + flow[..., 0]) * (HIGH[1] / LOW[1]) - 0.5
    my = ((y + 0.5) / 2 + flow[..., 1]) * (HIGH[0] / LOW[0]) - 0.5
    warped = cv2.remap(
        high.astype(np.float32),
        mx.astype(np.float32),
        my.astype(np.float32),
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    aligned = np.clip(warped, 0, 255).astype(np.float32)

    # Displacement, frame bounds and forward/backward (occlusion) checks.
    y, x = np.mgrid[: LOW[0], : LOW[1]].astype(np.float32)
    px, py = x + fwd[..., 0], y + fwd[..., 1]
    back = cv2.remap(bwd, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = _fall(np.linalg.norm(fwd, axis=2), MAX_SHIFT - 1, MAX_SHIFT)
    mask *= _fall(np.linalg.norm(fwd + back, axis=2), 0.5, 1.5)
    mask *= (px >= 0) & (px <= LOW[1] - 1) & (py >= 0) & (py <= LOW[0] - 1)

    # Local structure and tone, ignoring a global brightness offset.
    def blur(im, sigma=2.5):
        return cv2.GaussianBlur(im, (0, 0), sigma)

    a = blur(low.astype(np.float32), 0.8)
    b = blur(cv2.resize(aligned, LOW[::-1], interpolation=cv2.INTER_AREA), 0.8)
    b += np.median(a - b)
    ma, mb = blur(a), blur(b)
    cov, energy = blur(a * b) - ma * mb, blur(a * a + b * b) - ma * ma - mb * mb
    mask *= _fall(-(2 * cov + 20) / (energy + 20), -0.85, -0.5)
    mask *= _fall(np.abs(ma - mb), 10, 25)

    # Pull trust away from rejected areas without ever raising it.
    safe = cv2.erode(mask.astype(np.float32), np.ones((5, 5), np.uint8))
    return aligned, np.clip(np.minimum(safe, blur(safe, 1.5)), 0, 1)
