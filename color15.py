from media15 import cv, np, sp, Path
import tempfile


def colors():
    tiles = np.array(
        [
            [35, 90, 235],
            [230, 85, 25],
            [60, 210, 45],
            [70, 70, 70],
            [180, 180, 180],
            [245, 175, 15],
        ],
        np.uint8,
    )
    x = np.repeat(np.repeat(tiles.reshape(2, 3, 3), 96, axis=0), 96, axis=1)
    errors = []
    with tempfile.TemporaryDirectory() as root:
        for matrix in ("bt601", "bt709"):
            path = Path(root) / (matrix + ".mp4")
            sp.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-s",
                    "288x192",
                    "-pix_fmt",
                    "bgr24",
                    "-i",
                    "-",
                    "-vf",
                    "scale=out_color_matrix=" + matrix + ":out_range=tv,format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "14",
                    "-colorspace",
                    "bt709",
                    "-color_range",
                    "tv",
                    str(path),
                ],
                input=x.tobytes(),
                check=True,
            )
            raw = sp.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-vf",
                    "scale=in_color_matrix=bt709:in_range=tv",
                    "-pix_fmt",
                    "bgr24",
                    "-f",
                    "rawvideo",
                    "-",
                ]
            )
            y = np.frombuffer(raw, np.uint8).reshape(x.shape)
            errors.append(float(cv.absdiff(x, y)[48::96, 48::96].mean()))
    return errors


if __name__ == "__main__":
    print(colors())
