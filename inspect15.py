import cv2 as c
import numpy as n
import sys

a, b = map(c.VideoCapture, sys.argv[1:])
p = None
err = []
for i in range(495):
    x = c.resize(a.read()[1], (72, 128), interpolation=c.INTER_AREA).astype("f")
    if p is not None and abs(x - p).mean() > 23:
        print(i, round(abs(x - p).mean()))
    p = x
    err.append(
        [
            abs(x - c.resize(b.read()[1], (72, 128), interpolation=c.INTER_AREA)).mean()
            for _ in range(2)
        ]
    )
print(n.mean(err, 0), n.percentile(err, [50, 95, 100], axis=0))
