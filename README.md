# AISCIA / SPARE — Low-Dose SEM Reconstruction & Defect Detection

**Microscopy Hackathon 2026** · **Team `@francoistan`** (Franco Stratta & Kunhe Zhong)

Pure classical statistical signal processing (`NumPy` + `SciPy`, CPU-only, zero pretrained weights) for low-dose Scanning Electron Microscopy reconstruction and defect detection across **Pattern 1** and **Pattern 2**, together with an interactive local optical evaluator and 3-minute presentation deck.

---

## Results Summary

| Track | Acquisition | Reconstruction | Defect Detection | Runtime / Peak RAM |
|---|---|---|---|---|
| **Pattern 1** | `1× 500 V` (slot 1) | `0.9998` SSIM vs 11-frame ref (`98.65 / 100`, #1) | `[44, 40]` · `0.00 px` disjoint shift · `0 / 1,000` clean FPs | `~60 ms` CPU |
| **Pattern 2** | `8× 1 kV` (`even8`) | `0.6061` `disj64U` (`97.7%` oracle) · `0.9628` clean SSIM | `0 / 8` real split FPs · `0.8681` 3-seed `WELL-33` F1 | `~8–10 s` CPU · `418 MB` RAM |

---

## Repository Structure

```text
Microscopy-Hackathon-26/
├── pattern1/
│   ├── run.py           # Standalone Pattern 1 solver (VarPro MLE, Group-SURE, 2nd-order Bayes MMSE)
│   ├── evaluate.py      # Local verification & figure generation
│   ├── figures/         # Reconstruction & voltage tradeoff plots
│   └── README.md
├── pattern2/
│   ├── run.py           # Standalone Pattern 2 solver (Raw Tobit-EM, Row-Chunked Parseval AB-C-BM3D, Forward Affine Charging)
│   ├── evaluate.py      # Local multi-seed & ablation verification
│   └── README.md
├── evaluator/
│   ├── index.html       # Interactive optical SEM workbench (Curtain, 4-Panel, Clipping, 2D FFT, 4× Loupe, 1D Profile)
│   ├── presentation.html# 8-slide 3-minute project presentation
│   ├── server.py        # Local server for live run.py execution & official leaderboard feed
│   ├── build_data.py    # Precomputes static assets/manifest.js from challenge frames
│   └── assets/          # Logos, QR codes & precomputed manifest.js
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Run standalone Pattern 1 solver
python3 pattern1/run.py --inputs /path/to/spare-pattern-1-frames/inputs.json --output prediction_p1.zip

# Run standalone Pattern 2 solver
python3 pattern2/run.py --inputs /path/to/spare-pattern-2-frames/inputs.json --output prediction_p2.zip

# Launch interactive evaluator & slides (http://127.0.0.1:8765/)
python3 evaluator/server.py --port 8765
```

- **Evaluator UI:** `http://127.0.0.1:8765/`
- **3-Min Presentation:** `http://127.0.0.1:8765/presentation.html` (also works statically by opening `evaluator/index.html` or `evaluator/presentation.html` directly in a browser).

---

## Methods

### Pattern 1 (`pattern1/run.py`)
- **Noise estimation & IVW fusion:** Haar `HH` MAD noise estimation, subpixel registration, inverse-variance multi-voltage fusion.
- **3-Pass Variable Projection MLE & Group-SURE:** Analytical-gradient `L-BFGS-B` continuous 2D frequency fit, Tobit clipping debiasing, and periodic Group-SURE harmonic shrinkage (`p < 10⁻⁶`).
- **2nd-Order Bayes MMSE & Quadrature Detection:** Unscented Laplace posterior predictive mean (beating an omniscient 8-parameter CRLB oracle on defect-box SSIM: `0.99514` vs `0.99472`), reflect-border noise maps, 90° quadrature phase-shift channel, and BMA shapes.

### Pattern 2 (`pattern2/run.py`)
- **Glitch-resistant LOO registration:** Structure-tensor rank-1 stripe tangent projection with MAD-inlier shift centering.
- **2-Iteration raw-coordinate Tobit-EM:** Detects `[0, 1]` censoring on unshifted frames (`27.76%` clipped), estimates pre-clip `σ ≈ 0.40`, imputes censored tails via truncated-normal expectation, then applies lossless Fourier shifts.
- **Row-chunked Parseval `(8×16)` AB-C-BM3D:** Anisotropy-matched patch geometry with integral-image Parseval block-matching and row chunking (`2.16 GB → 418 MB` peak RAM, `0.000e+00` numerical diff).
- **Forward local affine charging & Pure-Min veto:** Zero-division `A ≈ g·B + b` charging compensation, PatchCore, hollow-ring offset, signed-minimum `±2P` lattice veto, and peak-gated Wiener shape recovery.

---

## Contact

- **Franco Stratta** — `franco.stratta@tum.de`
- **Kunhe Zhong** — `john.zhong@tum.de`
