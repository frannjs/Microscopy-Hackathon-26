# Pattern 2 — Textured Low-Dose CD-SEM Reconstruction & Defect Detection

Standalone pure `NumPy` + `SciPy` solver (`~8–10 s/field` on `216×720`, `418 MB` peak RAM, CPU-only, zero pretrained weights).

## Observed Physical Distortions (`textured-public`)
- **Hard `[0, 1]` censoring:** `27.76%` of raw pixels clip at `0.0` (`15.08%`) or `1.0` (`12.68%`) on an 8-bit grid (`u[k] = (5 + 17k) / 2078`), causing ~30% contrast loss under simple averaging.
- **Correlated 1D scanline noise:** Pre-clip `σ = 0.400 ± 0.005` with horizontal `ACF_x = [0.750, 0.372, 0.158]` and `ACF_y ≈ 0.00`.
- **2-Hairpin periodicity, charging & drift:** `146.45 px` 2-hairpin unit cell (`P₁ = 73.2 px`), local multiplicative SEM charging (`A ≈ g·B + b`), and `-1.82 px` lateral stage drift.

## Pipeline (`run.py`)
1. **Glitch-Resistant LOO Registration:** Leave-one-out cross-correlation with `2×2` structure-tensor tangent projection and MAD-inlier shift centering.
2. **2-Iteration Raw-Coordinate Tobit-EM:** Detects `[0, 1]` censoring on unshifted raw frames, imputes censored tails via truncated-normal expectation, then applies lossless Fourier subpixel shifts.
3. **Row-Chunked Parseval `(8×16)` AB-C-BM3D:** Anisotropy-matched rectangular patches with integral-image Parseval block matching and row chunking (`2.16 GB → 418 MB` peak RAM, exact numerical equivalence).
4. **Forward Local Affine Charging & Pure-Min Veto:** Zero-division `A ≈ g·B + b` charging compensation, float32 PatchCore, signed-minimum `±2P` lattice veto, and peak-gated Wiener shape recovery.

## Local Benchmarks

| Split / Suite | Frames (`1 kV`) | `disj64U` (`G1.5`) | Clean SSIM (17f ref) | Defects / F1 |
|---|---|---:|---:|---|
| **`even8` (Recommended)** | `2,4,6,8,10,12,14,16` | **`0.6061`** (`97.7%` oracle) | `0.9628` | `0` FPs (`+0.95σ`) |
| `odd8` (Disjoint split) | `1,3,5,7,9,11,13,15` | `0.6037` | `0.9634` | `0` FPs (`+0.66σ`) |
| `even6` (`-25%` dose) | `2,5,8,11,14,16` | `0.5957` | `0.9399` | `0` FPs (`+0.92σ`) |
| `spcd4` (`-50%` dose) | `2,6,11,15` | `0.5871` | `0.9216` | `0` FPs (`+0.42σ`) |
| `single1` | `1` | `0.5231` | `0.7963` | `0` FPs (`+0.83σ`) |
| **8-Domain Clean Reconstruction** | `8` | — | **`0.9392` mean** | — |
| **3-Seed `WELL-33` (99 fields)** | `8` | — | — | **`F1 = 0.8681`** (`3` FPs / 99) |
| **20-Trial Random Monte Carlo** | `8` | — | — | **`F1 = 0.8718`** |

## Usage

```bash
python3 pattern2/run.py --inputs /path/to/inputs.json --output prediction_p2.zip
```
