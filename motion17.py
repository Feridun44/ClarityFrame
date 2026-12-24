"""Bounded edge recovery for blurred frames even when flow fails."""

from flow15 import cv, np, unit


def recover(y):
    src = y.astype("f")
    smooth = cv.GaussianBlur(src, (7, 7), 1.3)
    dx, dy = cv.spatialGradient(y)
    x, z = dx.astype("f"), dy.astype("f")

    # Structure tensor suppresses flat regions and multidirectional textures.
    def avg(a):
        return cv.boxFilter(a, -1, (11, 11))

    u, v = avg(x * x), avg(z * z)
    coherence = cv.magnitude(u - v, 2 * avg(x * z)) / (u + v + 64)
    wide = cv.blur(smooth, (13, 13))
    weight = unit((coherence - 0.22) * 1.5)
    detail = (src - smooth) * 0.55 + (smooth - wide) * 0.95
    delta = np.clip(weight * detail, -16, 16)
    kernel = np.ones((9, 9), np.uint8)
    return np.rint(
        np.clip(src + delta, cv.erode(y, kernel), cv.dilate(y, kernel))
    ).astype(np.uint8)


def moving_edges(y, current, previous, following):
    """Require sustained change and avoid using unrelated shots."""
    diffs = []
    for other in (previous, following):
        if other is None:
            continue
        diff = cv.absdiff(current, other)
        if diff.mean() < 40:
            diffs.append(cv.blur(diff.astype("f"), (11, 11)))
    if not diffs:
        return y
    change = np.minimum.reduce(diffs)
    gate = unit((float(change.mean()) - 4) / 6)
    if gate == 0:
        return y
    weight = cv.resize(unit((change - 6) / 12), y.shape[::-1]) * gate
    delta = recover(y).astype("f") - y
    return np.rint(y + weight * delta).astype(np.uint8)
