from model18 import network, torch, cv, np


def load(path, dev):
    net = network()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model"]
    )
    return net.eval().to(dev)


@torch.inference_mode()
def enhance(net, a, dev, strength=0.85, clarity=0.12):
    h, w = a.shape
    pad = cv.copyMakeBorder(a, 10, 10, 10, 10, cv.BORDER_REFLECT_101)
    x = torch.from_numpy(pad).to(dev, dtype=torch.float32)
    res = (
        net(((x - 128) / 64)[None, None])[0, 0, 20 : 20 + 2 * h, 20 : 20 + 2 * w]
        .cpu()
        .numpy()
        * 32
    )
    base = cv.resize(a, (2 * w, 2 * h), interpolation=cv.INTER_CUBIC).astype("f")
    # Remove low-frequency drift and restrict ringing near strong transitions.
    res -= cv.blur(res, (19, 19))
    k = np.ones((7, 7), np.uint8)
    low, high = cv.erode(base, k), cv.dilate(base, k)
    bound = np.minimum(22, (high - low) * 0.35)
    y = np.clip(base + strength * np.clip(res, -bound, bound), low - 2, high + 2)
    # Midtone contrast with a soft roll-off at both ends.
    if clarity:
        mean = cv.blur(base, (51, 51))
        y += np.clip(clarity * (base - mean), -7, 7)
        y -= clarity * 0.42 * y * (255 - y) / 255
    return np.clip(np.rint(y), 0, 255).astype("uint8")
