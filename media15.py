import subprocess as sp
import json
import os
import uuid
from fractions import Fraction
from pathlib import Path
import numpy as np
import cv2 as cv


def probe(path):
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
    info = json.loads(sp.check_output(cmd))["streams"]
    v = next(i for i in info if i["codec_type"] == "video")
    a = next((i for i in info if i["codec_type"] == "audio"), None)
    fps = Fraction(v["avg_frame_rate"])
    tick = Fraction(v["time_base"])
    if fps <= 0 or tick <= 0:
        raise ValueError("Geçersiz zaman tabanı")
    if (
        v.get("color_transfer") in ("smpte2084", "arib-std-b67")
        or v.get("color_space", "bt709") != "bt709"
        or v.get("color_range", "tv") != "tv"
    ):
        raise ValueError("Yalnız SDR BT.709 sınırlı aralık")
    if v.get("sample_aspect_ratio", "1:1") not in ("1:1", "N/A") or any(
        i.get("rotation") for i in v.get("side_data_list", [])
    ):
        raise ValueError("Döndürme veya kare olmayan piksel")
    if a and (
        a["codec_name"] not in ("aac", "mp3", "alac", "ac3")
        or abs(float(a.get("start_time", 0)) - float(v.get("start_time", 0))) > 0.002
    ):
        raise ValueError("Ses kodlaması veya başlangıç farkı desteklenmiyor")
    with sp.Popen(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp",
            "-of",
            "csv=p=0",
            str(path),
        ],
        stdout=sp.PIPE,
        text=True,
    ) as p:
        n = 0
        bad = False
        for line in p.stdout:
            t = line.strip().split(",")[0]
            if not t:
                continue
            if not n:
                start = int(t)
            bad |= abs((int(t) - start) - float(n / fps / tick)) > 1.01
            n += 1
        if p.wait() or not n or int(v.get("nb_frames", n)) != n:
            raise IOError("Eksik kare")
        if bad:
            raise ValueError("VFR desteklenmiyor")
    return v, a, fps, n


def geometry(w, h):
    if (w, h) == (848, 480):
        return (1920, 1080)
    if (w, h) == (480, 854):
        return (1080, 1920)
    scale = 1080 / min(w, h)
    return tuple(2 * round(x * scale / 2) for x in (w, h))


def frames(path, count):
    cap = cv.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(path)
    try:
        for n in range(count):
            ok, x = cap.read()
            if not ok:
                raise EOFError(n)
            yield x
        if cap.read()[0]:
            raise ValueError("Fazla kare")
    finally:
        cap.release()


def audio_hash(path):
    return sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-f",
            "hash",
            "-",
        ]
    )


class Encoder:
    def __init__(self, path, source, meta, size):
        self.path = Path(path)
        self.meta = meta
        if self.path.exists():
            raise FileExistsError(path)
        self.tmp = self.path.with_name("." + uuid.uuid4().hex + ".mp4")
        self.count = 0
        self.size = size
        self.p = sp.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                "%dx%d" % size,
                "-framerate",
                str(meta[2]),
                "-i",
                "-",
                "-i",
                str(source),
                "-map",
                "0:v",
                "-map",
                "1:a:0?",
                "-vf",
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-crf",
                "14",
                "-preset",
                "veryfast",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                "-color_range",
                "tv",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(self.tmp),
            ],
            stdin=sp.PIPE,
        )

    def write(self, x):
        if x.shape != (self.size[1], self.size[0], 3) or x.dtype != np.uint8:
            raise ValueError("Kare biçimi")
        self.p.stdin.write(x.tobytes())
        self.count += 1

    def finish(self, source):
        self.p.stdin.close()
        if self.p.wait() or self.count != self.meta[3]:
            raise IOError("Kodlama hatası")
        v, a, f, n = probe(self.tmp)
        if (f, n) != self.meta[2:] or bool(a) != bool(self.meta[1]):
            raise IOError("Süre veya ses hatası")
        if a and (
            audio_hash(self.tmp) != audio_hash(source)
            or abs(float(a["start_time"]) - float(v["start_time"])) > 0.002
        ):
            raise IOError("Ses farkı")
        os.link(self.tmp, self.path)

    def clean(self):
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        self.tmp.unlink(missing_ok=True)
