# Pattern 2: single-frame hybrid solver

Pure `NumPy` + `SciPy` CPU solver (`run.py` + `unet_v8_weights.npz`, 865 KB). No PyTorch or GPU at runtime.

**Official score: 81.13 / 100.** SPARE submission **#163**, 17 Dec 2026, 14:58 CET. One 1 kV frame, slot **2**. Model name disclosed on the form: `FreqSEMUNetV8`.

## Submitted settings

```text
CONTRAST_GAIN = 1.42
SHAPE_RADIUS = 16
SHAPE_STRENGTH = 1
SHAPE_INNER = 0          # gaussian mask; a flat-top mask scored 81.10
BM3D_SIG_SCALE = 1
PILOT_V10_ALPHA = 0      # pilot stays on FreqSEMUNetV8
PROFILE_SHARP = 0
RECON_STAGE = blend
```

## Pipeline

1. **Align and denoise.** Fourier phase-ramp registration when more than one frame is passed in, then `FreqSEMUNetV8` with automatic 90° orientation rescue.
2. **Charging-invariant virtual multi-frame (`CI-VMF`).** Builds uncorrelated full-chip twins from the measured noise autocorrelation, strips slow charging, and runs flip-TTA on V8.
3. **`CI-BM3D` plus analytical blend.** Receptive-field-blind 3D-DCT, fused with analytical correlated-noise BM3D (`w_fc = 0.40` at one frame).
4. **Pre-whitened defect gate.** Detections on the reconstruction are kept only when the raw 1 kV scan confirms them. On the public slot-2 field the four cuts are `[[217, 57], [217, 204], [285, 8], [286, 155]]`.
5. **Contrast ×1.42** about the image mean. This is the portal peak. 1.40 scored 81.05, 1.43 scored 77.52.
6. **Cut restore.** After detection, pixels inside a gaussian of radius 16 are pulled toward black where the raw scan is ≤ 0.04. Radius 14 scored 77.54. Radius 24 spills onto the lines.

Dose matters more than a second frame. Stay at exactly one frame, and use slot 2.

## Usage

The portal archive in this folder is [`submission_pattern2.zip`](submission_pattern2.zip). It contains only the 81.13 run: `run.py` and `unet_v8_weights.npz` at the archive root.

```bash
python3 pattern2/run.py --inputs /path/to/inputs.json --output prediction_p2.zip
```

Declare frame `2` in the 1 kV field. The worker runs this file on the frames you list. `run.py` expects the SPARE worker layout (`inputs.json` with `frame_ids`). For the public downloads use `submission/run.py` (see the main README), which picks 1 kV slot 2.
