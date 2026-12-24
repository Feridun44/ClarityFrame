from motion17 import moving_edges
from motion16 import restore
import argparse
import time
import resource
import json
import sys
from media15 import probe, frames, Encoder, geometry, Path
from flow15 import cv, np, windows, limit, temporal, unit
from net import Detail, torch


def device(name):
    return (
        (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        if name == "auto"
        else name
    )


def correct(net, y, dev):
    t = torch.from_numpy(y.copy()).to(dev, dtype=torch.float32)
    with torch.inference_mode():
        d = net(((t - 128) / 32).reshape(1, -1, *y.shape[-2:]))[0, 0].cpu().numpy() * 32
    d -= cv.GaussianBlur(d, (0, 0), 3.4)
    lim = limit(y if y.ndim == 2 else y[0].astype(np.uint8))
    return np.clip(d, -lim, lim)


def expanded(x):
    return cv.resize(x, None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)


def predict(base, d, strength=0.6):
    return np.rint(np.clip(base + d * strength, 0, 255)).astype("uint8")


def output(z, size):
    b = cv.cvtColor(z, cv.COLOR_YCrCb2BGR)
    if z.shape[:2] == (960, 1696):
        return cv.resize(b, (1920, 1088), interpolation=cv.INTER_LANCZOS4)[4:-4]
    if z.shape[:2] == (1708, 960):
        return cv.resize(b, (1080, 1922), interpolation=cv.INTER_LANCZOS4)[1:-1]
    return cv.resize(b, size, interpolation=cv.INTER_LANCZOS4)


DETAIL_PATH = Path(__file__).with_name("detail14.pt")


def run(path, folder, modes, dev="auto", strength=0.6, checkpoint=None):
    meta = probe(path)
    folder = Path(folder)
    size = geometry(meta[0]["width"], meta[0]["height"])
    dev = device(dev)
    net = None
    if set(modes) & {"v14", "off", "on", "adaptive"}:
        if not DETAIL_PATH.is_file():
            raise FileNotFoundError(
                "Place detail14.pt beside v15.py or use --modes cubic"
            )
        net = Detail()
        net.load_state_dict(
            torch.load(DETAIL_PATH, map_location="cpu", weights_only=True)
        )
        net.eval().to(dev, memory_format=torch.channels_last)
    if set(modes) & {"cnn", "motion16", "motion17"}:
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(
                "CNN requires --checkpoint pointing to an existing V15 model"
            )
        from learn15 import loadnet, features

        cnn = loadnet(checkpoint, dev)

    if set(modes) & {"v18", "v18base"}:
        from restore18 import load, enhance

        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError("V18 requires its own --checkpoint")
        if set(modes) & {"cnn", "motion16", "motion17"}:
            raise ValueError("Run V18 separately with its own checkpoint")
        model18 = load(checkpoint, dev)
    folder.mkdir(exist_ok=False)

    def stream():
        for x in frames(path, meta[3]):
            z = cv.cvtColor(x, cv.COLOR_BGR2YCrCb)
            a = z[:, :, 0].copy()
            yield a, z, correct(net, a, dev) if net is not None else None

    enc = {}
    start = time.time()
    try:
        for m in modes:
            enc[m] = Encoder(folder / (m + ".mp4"), path, meta, size)
        need = set(modes) & {"on", "adaptive", "cnn", "motion16", "motion17"}
        seq = (
            windows(stream())
            if need
            else ((None, a, None, None, None) for a in stream())
        )
        for i, (p, (a, z, d), q, left_link, r) in enumerate(seq):
            base = expanded(z)
            adj = (
                temporal(
                    a, d, [(p[2] if p else None, left_link), (q[2] if q else None, r)]
                )
                if set(modes) & {"on", "adaptive"}
                else d
            )
            learned = None
            for m in modes:
                v = base.copy()
                b = base[:, :, 0]
                if m in {"cnn", "motion16", "motion17"}:
                    if learned is None:
                        x = features(
                            a, p[0] if p else None, q[0] if q else None, left_link, r
                        )
                        learned = predict(b, correct(cnn, x, dev), strength)
                    if m == "motion17":
                        v[:, :, 0] = moving_edges(
                            learned, a, p[0] if p else None, q[0] if q else None
                        )
                    elif m == "motion16":
                        v[:, :, 0] = restore(learned, (left_link, r))
                    else:
                        v[:, :, 0] = learned
                elif m in {"v18", "v18base"}:
                    v[:, :, 0] = enhance(
                        model18,
                        a,
                        dev,
                        strength / 0.6 * 0.85,
                        clarity=0.12 if m == "v18" else 0,
                    )
                elif m == "adaptive":
                    v[:, :, 0] = predict(
                        b, adj, strength * (0.65 + 0.35 * unit(limit(a) / 14))
                    )
                elif m != "cubic":
                    v[:, :, 0] = predict(b, adj if m == "on" else d, strength)
                enc[m].write(output(v, size))
            if i % 100 == 0:
                print(i, flush=True)
        for e in enc.values():
            e.finish(path)
    finally:
        for e in enc.values():
            e.clean()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    result = dict(
        fps=meta[3] / (time.time() - start),
        rss_MB=usage.ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3),
        device=dev,
        frames=meta[3],
        modes=modes,
    )
    print(result)
    (folder / "speed.json").write_text(json.dumps(result))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("path")
    a.add_argument("folder")
    a.add_argument(
        "--modes",
        nargs="+",
        choices=[
            "cubic",
            "v14",
            "off",
            "on",
            "adaptive",
            "cnn",
            "motion16",
            "motion17",
            "v18",
            "v18base",
        ],
        default=["v14"],
    )
    a.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    a.add_argument("--strength", type=float, default=0.6)
    a.add_argument("--checkpoint")
    args = a.parse_args()
    run(args.path, args.folder, args.modes, args.device, args.strength, args.checkpoint)
