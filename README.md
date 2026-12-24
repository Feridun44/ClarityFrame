# ClarityFrame V15

[Turkish guide](README.tr.md) · [Contributing](CONTRIBUTING.md) · [V16 roadmap](ROADMAP.md)

ClarityFrame is a local video restoration prototype for animation. It uses PyTorch, OpenCV and FFmpeg to compare single-frame enhancement with motion-aligned neighboring frames. An 848×480 input produces 1920×1080 video. Fast motion can still look blurry.

**Source-only release.** You can run 19 tests without downloading any weights. Run `python v15.py input.mp4 baseline --modes cubic` without weights. CNN needs only a trusted V15 checkpoint. The default v14, off, on and adaptive modes require the original `detail14.pt` beside `v15.py`. No weights are distributed.

## Set up and test

Install Python 3.12, uv and FFmpeg with ffprobe and libx264. From the repository root on macOS or Linux, run the following commands.

```sh
uv venv --python 3.12 env
source env/bin/activate
uv pip install torch==2.16.0 numpy==2.5.5 opencv-python-headless==5.1.0.95 ruff==0.15.21
python -m unittest -v
ruff check $(cat files.txt)
```

Five tests skip when local assets are absent. Place both `detail14.pt` and the original numeric `validation.csv` in the repository root to run all 24. CPU and Apple Silicon MPS have been tested. CUDA is unverified.

## Compare modes

Use a constant-frame-rate SDR clip with square pixels, BT.709 limited range and no rotation tag. Choose a new output directory for each run. FFmpeg copies the first compatible audio stream. Subtitles and other streams are omitted.

```sh
python v15.py input.mp4 comparison --modes cubic v14 on adaptive --device cpu --strength 0.6
python v15.py input.mp4 learned --modes cnn --checkpoint model/best.pt
```

Each mode writes its own MP4, for example `comparison/on.mp4`.

| Mode | Processing |
| --- | --- |
| cubic | Bicubic scaling baseline |
| v14, off | Single-frame detail model, the default is v14 |
| on | Adds detail from aligned neighbors |
| adaptive | Adjusts temporal gain using local contrast |
| cnn | Uses a trained network with aligned frames and confidence maps |

## Train a V15 checkpoint

Use synchronized low- and high-resolution versions of the same footage. The original experiment used 480×854 portrait input. Keep evaluation scenes separate from training. Use fresh directories.

```sh
python inspect15.py low.mp4 high.mp4
python learn15.py make low.mp4 high.mp4 patches
python learn15.py train patches training --steps 500 --batch 12 --seed 15
```

Pass `--checkpoint training/best.pt` for CNN inference. This training step does not create the V14 weights.

## License

[MIT](LICENSE) covers the project code. Third-party dependencies, external weights and footage have their own terms.

## V16 motion experiment

Run `python v15.py input.mp4 trial --modes cnn motion16 --checkpoint model/best.pt` to compare the same CNN output with and without a directional correction. The correction uses flow confidence and a local intensity bound. It skips unreliable motion and caps changes at seven luma levels before resizing. A synthetic blurred edge improved in testing, but real footage has not shown a consistent gain. The default mode is unchanged.

## V17 experiment

Use `--modes cnn motion16 motion17 --checkpoint model/best.pt` with the V15 CLI. The new mode reuses the CNN, then steepens coherent luminance edges where neighboring frames show sustained change. This is experimental sharpening, not a newly trained model. The default is unchanged. On 15 timestamp samples per pair, two mostly static pairs showed no change before encoding. A third pair lost 0.107 dB mean luma PSNR versus CNN. Avoid assuming the stronger edges represent recovered detail.

## V18 local model

Use Python 3.12 with the dependencies listed above. The V18 model is independent of V14 and V15 weights. Keep trained checkpoints private.

    python model18.py net.pt low1.mp4 high1.mp4 low2.mp4 high2.mp4
    python v15.py input.mp4 new-output --modes v18base v18 --checkpoint net.pt

Training expects synchronized, constant-rate pairs with matching crop and duration. Use a fresh checkpoint path. It samples 48 timestamps per pair and rejects frames with mean low-resolution luma mismatch of 7 or more. The model learns a 2x luma residual from real pairs and simulated linear blur. It processes each frame independently. The v18base mode applies the model with local bounds. The v18 mode adds local contrast and a mild midtone adjustment to reduce a washed-out appearance. This is not physical haze estimation.

The first local run used 5,149 patches from three pairs, seed 18 and 1,500 optimization steps. A separate clip was evaluated at 15 timestamps with and without synthetic directional blur. Unencoded 2x luma PSNR averaged 29.90 dB for v18base versus 29.27 for V15 without added blur, and 26.26 versus 25.94 with blur. The contrast variant scored 28.79 and 26.01. These results do not measure true motion recovery on the battle clip or temporal stability.
