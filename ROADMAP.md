# V16 roadmap

These milestones are proposals. V15 remains the comparison baseline.

## 1. Make evaluation reproducible

- [x] Load weights only for modes that need them. Test cubic on a clean clone with a synthetic clip and verify clear errors for missing checkpoints.
- [ ] Verify frame timing, alignment, crop and color range for paired clips. Split by source video before extracting patches.
- [ ] Freeze a held-out set covering rapid pans, combat, static textures and scene cuts. Record frame ranges and settings without publishing footage.

## 2. Reduce motion blur while preserving texture

- [ ] Compare V15 on, adaptive and CNN with a motion-aware candidate using identical inputs and encoding.
- [ ] Reject unreliable neighbors at occlusions and cuts. Test for ghosting, edge halos and flicker.
- [ ] Review synchronized crops at native size and full-speed playback. Include worst cases.

## 3. Decide whether to release

- [ ] Report per-clip luma PSNR and SSIM against aligned references, motion-compensated temporal error outside cuts, throughput and peak memory on the same device.
- [ ] Require lower median temporal error on fast motion with no decline in median PSNR or SSIM against the preselected V15 baseline. Investigate every clip that regresses.
- [ ] Block release on visible new ghosting, lost texture, audio drift or frame-count changes. Publish the benchmark commands and aggregate results.
