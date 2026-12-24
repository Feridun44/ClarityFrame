from v15 import (
    cv,
    sys,
    device,
    Detail,
    torch,
    correct,
    predict,
    expanded,
    temporal,
    windows,
    frames,
    output,
    geometry,
    time,
    resource,
)

m = Detail()
m.load_state_dict(torch.load("detail14.pt", map_location="cpu", weights_only=True))
dev = device("auto")
m.eval().to(dev, memory_format=torch.channels_last)


def gen():
    for i, x in enumerate(frames(sys.argv[1], 61)):
        if i == 60:
            return
        a = cv.cvtColor(x, cv.COLOR_BGR2YCrCb)
        yield a[:, :, 0].copy(), a, correct(m, a[:, :, 0], dev)


for mode in ["on", "off"]:
    start = time.time()
    stream = (
        windows(gen()) if mode == "on" else ((None, z, None, None, None) for z in gen())
    )
    for p, (a, z, d), q, left_link, r in stream:
        if mode == "on":
            d = temporal(
                a, d, [(p[2] if p else None, left_link), (q[2] if q else None, r)]
            )
        b = expanded(z)
        b[:, :, 0] = predict(b[:, :, 0], d)
        output(b, geometry(a.shape[1], a.shape[0]))
    print(
        mode,
        60 / (time.time() - start),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
    )
