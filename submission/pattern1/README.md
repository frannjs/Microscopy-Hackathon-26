# Pattern 1: Single-Frame 500 V Reconstruction & Defect Detection

Pure `NumPy` + `SciPy` CPU solver (~60 ms per field, zero neural weights) using a single `500 V` scan (`slot 4`).

## Method (`run.py`)
1. **Noise Estimation & Registration:** Haar `HH` MAD noise estimation, subpixel Fourier registration (when multiple scans are passed), and inverse-variance fusion.
2. **Variable Projection MLE & Group-SURE:** Continuous 2D pitch and angle fit via `L-BFGS-B` with clipped-pixel debiasing and self-tuned harmonic shrinkage.
3. **Bayesian Refinement & Detection:** Second-order Laplace posterior mean preserving defect shapes, followed by an exact-variance matched filter isolating localized defects with `0 / 1,000` false alarms on defect-free scans.

## Local Validation

| Test (Exact Slots) | Scans | Raw Avg SSIM | Ours SSIM | Defect Found |
| --- | ---: | ---: | ---: | --- |
| **1× 500 V [4] (Selected)** | 1 | 0.7686 | **0.9995** | `[44, 40]` |
| 1× 500 V [1] | 1 | 0.7732 | 0.9998 | `[44, 40]` |
| 2× 500 V [1, 2] | 2 | 0.8773 | 0.9999 | `[44, 40]` |
| Separate Half A · 3× 500 V [1, 3, 5] | 3 | 0.9144 | 0.9999 | `[44, 40]` |
| Separate Half B · 3× 500 V [2, 4, 6] | 3 | 0.9127 | 0.9999 | `[44, 40]` |
| 1× 1 kV [1] | 1 | 0.9371 | 1.0000 | `[44, 40]` |
| Synthetic check (`[120, 76]`) | 1 | n/a | 0.9933 | `[120, 76]` (`0.0 px` error) |

## Usage

```sh
python3 pattern1/run.py --inputs /path/to/inputs.json --output prediction_p1.zip
```
