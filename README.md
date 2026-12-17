# Low-Dose SEM Reconstruction & Defect Detection

**AISCIA / SPARE · Microscopy Hackathon 2026**  
**Team `@francoistan`** — Franco Stratta & Kunhe Zhong (TUM School of Computation, Information and Technology)

[![Demo Video](https://img.shields.io/badge/Demo_Video-YouTube_2m21s-DC2626?style=flat-square)](https://www.youtube.com/watch?v=LByx76paXo0)
[![Live Evaluator](https://img.shields.io/badge/Live_Evaluator-Interactive_Workbench-375C9E?style=flat-square)](https://frannjs.github.io/Microscopy-Hackathon-26/)
[![Presentation](https://img.shields.io/badge/Slides-10--Slide_Deck-162642?style=flat-square)](https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html)
[![Runtime](https://img.shields.io/badge/Runtime-NumPy_%2B_SciPy_CPU-0F766E?style=flat-square)](#quick-start)

> **[Watch the Demo Video (YouTube) →](https://www.youtube.com/watch?v=LByx76paXo0)** · **[Open the Live Interactive SEM Evaluator →](https://frannjs.github.io/Microscopy-Hackathon-26/)** · **[View the 10-Slide Project Presentation →](https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html)**

Pure `NumPy` + `SciPy` CPU solvers (zero PyTorch or GPU runtime dependencies) for single-frame low-dose Scanning Electron Microscopy reconstruction and nanometer-scale defect detection across **Pattern 1** and **Pattern 2**, packaged together with an interactive optical SEM evaluator and presentation deck.

![Single-frame Pattern 1 and Pattern 2 results overview](docs/results_overview.png)

---

## Benchmark Summary

| Track | Acquisition | Method | Official Score | Local Reconstruction | Defect Detection | CPU Runtime |
|---|---|---|---:|---|---|---:|
| **Pattern 1** | `1× 500 V` (slot 4, `64×64`) | Classical VarPro Harmonic MLE + Group-SURE + 2nd-Order Bayes MMSE + compact defect support | **99.09 / 100** | `0.9995` SSIM vs. 11f ref | `[44, 40]` · `0.00 px` disjoint shift · `0 / 1,000` clean FPs | `~60 ms` |
| **Pattern 2** | `1× 1 kV` slot 2 (`216×720`) | `FreqSEMUNetV8` + `CI-VMF` + `CI-BM3D` + pre-whitened gate, then contrast ×1.42 and cut restore | **81.13 / 100** | `0.9638` mean `E_clip` SSIM on the denoiser (17 frames) | `62 / 68` real cuts on the denoiser (`F1 = 0.9254`) · portal frame 2 keeps 4/4 | `~14–19 s` |

---

## Pattern 1 — Classical Statistical Reconstruction (`pattern1/`)

Pattern 1 (`64 × 64 px` periodic line-space grating) exhibits heavy shot noise at low landing energy (`500 V`, `σ ≈ 0.068`). Instead of paying the electron-dose cost of multi-frame averaging or high-voltage scans, the solver exploits the exact grating physics from a **single `500 V` frame**:

1. **Variable-Projection Harmonic MLE** — Jointly estimates subpixel grating orientation, `16.0 px` pitch, and per-harmonic Fourier profiles directly from the single noisy scan.
2. **Group-SURE Shrinkage + 2nd-Order Bayes MMSE** — Performs Stein-unbiased harmonic denoising and second-order Bayesian posterior refinement for non-periodic anomalies without smearing sharp line edges.
3. **Matched-Filter Defect Detection** — Isolates localized bridge/break defects directly in the residual field with calibrated false-alarm control.

**Verification highlights:**
- **`99.09 / 100`** on the official Pattern 1 evaluation (SPARE submission #121, slot 4; the same code scores `98.65` on slot 1).
- **`0.9995` SSIM** vs. the 11-frame reference from the single `500 V` frame of slot 4 (`0.9997` on slot 1).
- **`0.00 px` shift** between completely disjoint frame subsets (`[0, 2, 4]` vs. `[1, 3, 5]`).
- **`0 / 1,000` false positives** across 1,000 defect-free single-frame `500 V` Monte Carlo trials.

<details>
<summary><strong>View Pattern 1 Diagnostic Figures (Reconstruction & Voltage Trade-off)</strong></summary>
<br />

![Pattern 1 reconstruction comparison](pattern1/figures/fig1_reconstruction_comparison.png)

![Pattern 1 dose-voltage trade-off curves](pattern1/figures/fig2_tradeoff_curves.png)

</details>

---

## Pattern 2 — Hybrid Neural + Non-Local Filtering (`pattern2/`)

Forensic telemetry on the 17 real `1 kV` `textured-public` frames (`216 × 720 px`) revealed three physical distortions that break naive averaging and standard denoisers:

1. **27.76% hard `[0, 1]` censoring** — `15.08%` clipped at `0.0` and `12.68%` at `1.0` on an exact 8-bit grid `u[k] = (5 + 17k) / 2078`; naive averaging compresses true contrast by ~30%.
2. **Anisotropic 1D scanline noise** — Pre-clip `σ = 0.400 ± 0.005` with strong horizontal autocorrelation `ACF_x = [0.75, 0.37, 0.16]` versus `ACF_y ≈ 0.00`.
3. **2-hairpin periodicity, charging & drift** — `146.45 px` 2-hairpin period, slow multiplicative charging `A ≈ g·B + b`, and `-1.82 px` stage drift across the stack.

### 4-Stage Single-Frame Architecture (`1× 1 kV`)
1. **231k-Param Pure-NumPy U-Net (`unet_v8_weights.npz`, 865 KB)** — 4-scale residual U-Net executed entirely in `NumPy` + `SciPy`, trained in `E_clip`-space with automatic `90°` structure-tensor orientation rescue (`+0.117` SSIM).
2. **Self-Supervised `CI-VMF-UNet`** — Estimates 2D noise ACF online, strips low-frequency charging, and fuses uncorrelated full-chip structural twins via Kish `M_eff` weighting without diluting real defects.
3. **RF-Blind `CI-BM3D` + Analytical `AB-C-BM3D`** — Suppresses residual CNN ripples with receptive-field-blind 3D-DCT (`dist ≥ 44 px`), fused `60 / 40` with analytical correlated-noise BM3D.
4. **2D-PSD Pre-Whitened Raw-Evidence Gate** — Verifies candidate defects directly against the raw `1 kV` scan via pre-whitened matched filtering.
5. **Contrast restore (×1.42)** — The posterior mean under-scales line contrast. Gain is applied about the image mean after reconstruction and before detection.
6. **Defect-shape restore** — A gaussian pull toward black (radius 16, strength 1) around each confirmed cut, only where the raw scan is actually dark (`≤ 0.04`).

The official **81.13 / 100** is SPARE submission **#163** (17 Dec 2026, 14:58 MEZ): one 1 kV frame, slot 2, model `FreqSEMUNetV8`. The local SSIM and 17-frame cut counts below are the denoiser checks from before that contrast and shape calibration.

### Local Verification & Out-of-Distribution Generalization (`1× 1 kV`)
- **All 17 real `1 kV` frames:** `0.9638` mean `E_clip` SSIM (`0.9700` on `f02`), **`62 / 68` real dark cuts** (`F1 = 0.9254`, `13 / 17` frames with `0` FP).
- **Injected impurity stress test (`f02 + 2` impurities):** Detects all **`6 / 6`** anomalies (4 real cuts + 1 dark void `[140, 125]` + 1 bright particle `[585, 85]`) with **`0` FP** and `0.71 px` mean localization error.
- **6 / 6 OOD Single-Frame Domains Improved:** :)

| OOD Synthetic Domain (`1× 1 kV`) | Raw SSIM | Ours (`1× 1 kV`) | Gain | 
|---|---:|---:|---:|
| Vertical lines (`90°` rotated) | `0.151` | `0.730` | `+0.579` |
| Via / contact hole array | `0.077` | `0.422` | `+0.345` |
| Diagonal (`45°`) grating | `0.160` | `0.483` | `+0.323` |
| Curved serpentines | `0.141` | `0.461` | `+0.320` |
| Fine pitch (`0.5×`) | `0.172` | `0.463` | `+0.291` |
| Non-periodic granular texture | `0.071` | `0.305` | `+0.234` |

---

## Interactive Optical SEM Evaluator (`evaluator/`)

The repository includes a browser-based optical inspection workbench hosted live on GitHub Pages:

- **Live hosted mode (zero setup):** https://frannjs.github.io/Microscopy-Hackathon-26/
  - Switch between **Pattern 1** and **Pattern 2** presets (including `1× 1 kV [slot 2] + 2 Impurities`).
  - Interactive **Split Curtain**, **4-Panel Decomposition** (Raw, Reconstructed, Removed Noise Residual, Reference), **Pixelwise Censoring Map**, **2D FFT Power Spectrum**, **4× Synchronized Optical Loupe**, **1D Cross-Section Scanline Inspector**, and **Raw Burst Player**.
- **Local live solver mode (`python3 evaluator/server.py`):**
  - Connects directly to `pattern1/run.py` and `pattern2/run.py` so you can pick any custom ≤8-frame subset or click anywhere on a Pattern 2 scan to inject synthetic dark voids / bright particles and run the solver live.

---

## Quick Start

```bash
# 1. Install lightweight CPU dependencies (numpy, scipy, pillow, matplotlib)
pip install -r requirements.txt

# 2. Run Pattern 1 standalone solver (1x 500 V -> submission zip)
python3 pattern1/run.py \
  --inputs /path/to/spare-pattern-1-frames/inputs.json \
  --output prediction_p1.zip

# 3. Run Pattern 2 standalone solver (1x 1 kV -> submission zip)
python3 pattern2/run.py \
  --inputs /path/to/spare-pattern-2-frames/inputs.json \
  --output prediction_p2.zip

# 4. Launch the interactive optical evaluator & slides locally
python3 evaluator/server.py --port 8765
```

- **Local Evaluator:** `http://127.0.0.1:8765/`
- **Local Slides:** `http://127.0.0.1:8765/presentation.html`

To rebuild the precomputed static manifest (`evaluator/assets/manifest.js`) from local frame data:
```bash
python3 evaluator/build_data.py
```

---

## Repository Structure

```text
Microscopy-Hackathon-26/
├── .github/workflows/
│   └── pages.yml                 # Auto-deploys evaluator/ to GitHub Pages
├── docs/
│   └── results_overview.png      # Single-frame P1 & P2 results showcase
├── pattern1/
│   ├── run.py                    # Standalone Pattern 1 classical solver
│   ├── submission_pattern1.zip   # Portal archive, 99.09 run (run.py only)
│   ├── evaluate.py               # Local benchmarks & figure generation
│   ├── figures/                  # Reconstruction & voltage tradeoff plots
│   └── README.md
├── pattern2/
│   ├── run.py                    # Standalone Pattern 2 hybrid neural + non-local solver
│   ├── unet_v8_weights.npz       # 231k-parameter U-Net weights (865 KB, pure NumPy)
│   ├── submission_pattern2.zip   # Portal archive, 81.13 run (run.py + V8 weights)
│   ├── evaluate.py               # Local verification scripts
│   └── README.md
├── evaluator/
│   ├── index.html                # Interactive optical SEM workbench
│   ├── presentation.html         # 10-slide project presentation
│   ├── app.js / styles.css       # Frontend logic & optical UI
│   ├── server.py                 # Local HTTP server for live run.py execution
│   ├── build_data.py             # Precomputes static assets/manifest.js
│   └── assets/                   # Precomputed manifest, logos, portraits & QRs
└── requirements.txt
```

---

## Team & Contact

- **Franco Stratta** — Undergraduate, TUM CIT · [franco.stratta@tum.de](mailto:franco.stratta@tum.de) · [LinkedIn](https://www.linkedin.com/in/francostratta/)
- **Kunhe Zhong** — Undergraduate, TUM CIT · [john.zhong@tum.de](mailto:john.zhong@tum.de) · [LinkedIn](https://www.linkedin.com/in/kunhe-zhong-093091410/)
