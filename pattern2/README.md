# Pattern 2 — Hybrid Neural & Non-Local Single-Frame CD-SEM Solver

Standalone `NumPy` + `SciPy` CPU solver (`run.py` + `unet_v8_weights.npz`, 865 KB, `~14–19 s/field` on `216×720`, zero PyTorch/GPU runtime dependencies) designed for **single-frame `1 × 1 kV`** low-dose textured SEM reconstruction and defect detection.

## Pipeline (`run.py`)
1. **Zero-Blur Alignment + Compact 231k-Param Pure-NumPy U-Net (`FreqSEMUNetV8`) + Auto-`90°` Rescue:**
   - Lossless reflect-padded Fourier phase-ramp registration (`k > 1`) and memory-hardened row-chunked im2col convolutions (`≤ 64 MB` buffer).
   - Automatically detects `90°` vertical-line fields via structure-tensor orientation and rotates into native horizontal orientation (`+0.1172` SSIM on transposed real frames).
2. **Self-Supervised Charging-Invariant Virtual Multi-Frame Synthesis (`CI-VMF-UNet`) + 2D Lattice Rescue:**
   - Measures the exact 2D noise autocorrelation directly from `(avg − u0)` and collects uncorrelated full-chip twin offsets (`|ACF| ≤ 0.08`).
   - Subtracts slow SEM charging gradients (`lp = G_18(u0)`) before integral-image patch + center-pixel matching so distant twins average cleanly across charging shadows without diluting unique defects (`M_eff = 1` on anomalies).
   - Feeds Kish-weighted virtual multi-frame channels into 4-way flip-TTA `FreqSEMUNetV8`, with automatic Wiener-guided 2D lattice rescue for isotropic contact-hole arrays.
3. **Charging-Invariant RF-Blind 3D-DCT (`CI-BM3D`) + Full-Chip Analytical `AB-C-BM3D`:**
   - Applies Parseval 3D-DCT Wiener filtering using receptive-field-blind distant twins (`dist ≥ 44 px`) to remove residual CNN ripples, then fuses with analytical correlated-noise `AB-C-BM3D` (`60/40` blend at `k = 1`).
4. **Two-Tier Neyman-Pearson Pre-Whitened Raw-Evidence Defect Gate:**
   - Detects dark breaks and anomalies on the hybrid reconstruction, then verifies single-frame candidates directly against the raw `1 kV` scan via a 2D-PSD pre-whitened matched filter to eliminate single-frame CNN hallucinations.

## Local Benchmarks (`1 × 1 kV` across all 17 real frames & 6 OOD domains)

| Benchmark | Result |
|---|---:|
| **All 17 Real Single Frames (`k = 1`) · `E_clip` SSIM** | **`0.9638` mean** (`0.9701` on `f03`, `0.9700` on `f02`) |
| **All 17 Real Single Frames (`k = 1`) · U-Turn Zone SSIM** | **`0.9614`** |
| **All 17 Real Single Frames (`k = 1`) · Cut-Box SSIM** | **`0.8687`** |
| **All 17 Real Single Frames (`k = 1`) · Real Cut Detection (68 total)** | **`62 / 68` TP, `4` FP (`F1 = 0.9254`, `13 / 17` frames `0` FP)** |
| **Multi-Frame Scaling (`k = 2` / `k = 4`)** | `0.9789` / `0.9834` (`4/4` cuts, `0` FP) |
| **6 OOD Domains (`k = 1`)** | `90°` rotated `0.9609` (`0` FP) · `45°` `0.8740` · 2D contacts `0.8570` (`0` FP) · Granular `0.8151` · Heavy charging `0.9510` |

## Usage

```bash
python3 pattern2/run.py --inputs /path/to/inputs.json --output prediction_p2.zip
```
