from v15 import (
    cv,
    np,
    sys,
    device,
    Detail,
    torch,
    correct,
    predict,
    expanded,
    limit,
    unit,
    temporal,
)
from flow15 import motion, warp, maps
from learn15 import CUTS, split, loadnet, features
from spatial15 import align
import csv


def gray(x):
    return cv.cvtColor(x, cv.COLOR_BGR2GRAY)


def sm(x):
    return cv.GaussianBlur(x, (11, 11), 1.5)


def score(x, y, w):
    x = x.astype("f")
    y = y.astype("f")
    a, b = sm(x), sm(y)
    s = ((2 * a * b + 6.5025) * (2 * (sm(x * y) - a * b) + 58.5225)) / (
        (a * a + b * b + 6.5025) * (sm(x * x + y * y) - a * a - b * b + 58.5225)
    )
    return float(np.average((x - y) ** 2, weights=w)), float(np.average(s, weights=w))


def read_at(v, i):
    if abs(v.get(1) - i) > 0.1:
        v.set(1, i)
    ok, x = v.read()
    if not ok or abs(v.get(1) - 1 - i) > 0.1:
        raise EOFError(i)
    return gray(x)


def resize(a, shape):
    if shape == (1920, 1080) and a.shape != shape:
        return cv.resize(a, (1080, 1922))[1:-1]
    return cv.resize(a, shape[::-1])


def quality(low, high, dest):
    dev = device("auto")
    net = Detail()
    net.load_state_dict(
        torch.load("detail14.pt", weights_only=True, map_location="cpu")
    )
    net = net.to(dev, memory_format=torch.channels_last).eval()
    cnn = loadnet("model/best.pt", dev)
    videos = {
        m: cv.VideoCapture("finalrun" + "/" + m + ".mp4")
        for m in ["v14", "cubic", "off", "on", "adaptive", "cnn"]
    }
    vl, vh = cv.VideoCapture(low), cv.VideoCapture(high)
    keys = "scene split frame stage method accepted coverage mse_raw ssim_raw mse_align ssim_align diff contrast overshoot trail motion_coverage".split()
    with open(dest, "x") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        for scene, (start, end) in enumerate(zip(CUTS, CUTS[1:])):
            i0 = (start + end) // 2 - 2
            cache = {}
            for n in range(i0 - 1, i0 + 6):
                y = read_at(vl, n)
                cache[n] = y, correct(net, y, dev)
            old = {}
            for n in range(i0, i0 + 5):
                y, d = cache[n]
                p, dp = cache[n - 1]
                q, dq = cache[n + 1]
                left_link = motion(y, p)[0]
                r = motion(y, q)[0]
                t = temporal(y, d, [(dp, left_link), (dq, r)])
                z = expanded(y)
                v = predict(z, d)
                pre = dict(
                    v14=v,
                    off=predict(z, d),
                    cubic=z,
                    on=predict(z, t),
                    adaptive=predict(z, t, 0.6 * (0.65 + 0.35 * unit(limit(y) / 14))),
                    cnn=predict(z, correct(cnn, features(y, p, q, left_link, r), dev)),
                )
                raw = read_at(vh, 2 * n)
                target, w = align(y, raw)
                good = w.mean() >= 0.15
                for stage, imgs in [
                    ("pre", pre),
                    ("video", {m: read_at(cap, n) for m, cap in videos.items()}),
                ]:
                    shape = next(iter(imgs.values())).shape
                    ref = resize(raw, shape).astype("f")
                    aligned = resize(target, shape)
                    mask = resize(w, shape)
                    base = resize(z, shape).astype("f")
                    k = np.ones((7, 7), "uint8")
                    lo, hi = cv.erode(base, k), cv.dilate(base, k)
                    edge = (hi - lo > 30) & (mask > 0.6)

                    def hp(a):
                        return a - sm(a)

                    if left_link is not None:
                        f, c = left_link
                        mx, my = maps(f, 2)
                        scale = (
                            np.array([1080, 1922] if stage == "video" else shape[::-1])
                            / np.array(z.shape[::-1])
                        ).astype("f")
                        coords = tuple(
                            (resize(a, shape) + 0.5) * s - 0.5 - offset
                            for a, s, offset in zip(
                                (mx, my), scale, [0, int(stage == "video")]
                            )
                        )
                        valid = resize(c, shape) > 0.75
                        moving = (
                            valid
                            & (resize(cv.magnitude(*cv.split(f)), shape) > 3)
                            & (mask > 0.6)
                        )
                    for name, img in imgs.items():
                        x = img.astype("f")
                        key = stage, name
                        change = None
                        h = hp(x)
                        if left_link is not None and key in old and valid.any():
                            change = abs(h - warp(old[key], coords))[valid].mean()
                        old[key] = h
                        row = [
                            scene,
                            split(n),
                            n,
                            stage,
                            name,
                            int(good),
                            float(w.mean()),
                            *score(x, ref, None),
                        ]
                        row += list(score(x, aligned, mask)) if good else [None, None]
                        row += [
                            change,
                            abs(h[edge]).mean() if edge.any() else None,
                            np.maximum(0, np.maximum(x - hi, lo - x)).mean(),
                            abs(x - aligned)[moving].mean()
                            if left_link is not None and moving.any() and good
                            else None,
                            valid.mean() if left_link is not None else 0,
                        ]
                        writer.writerow(dict(zip(keys, row)))
            file.flush()
            print(scene, flush=True)


if __name__ == "__main__":
    quality(*sys.argv[1:])
