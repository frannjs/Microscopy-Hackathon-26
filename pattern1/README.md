# SPARE · Single-Frame 500 V SEM Reconstruction & Defect Detection

**Microscopy Hackathon 2026 — AISCIA / SPARE Challenge (Pattern 1)**  
**Team / Handle:** `@francoistan`  
**Best Pattern 1 Leaderboard Score:** **`98.65 / 100`** using **1 frame at 500 V (slot `1`, 0 frames at 1 kV)**

---

## Version Branches & SPARE Pattern 1 Submissions

Each release lives on its own dedicated branch (`v1`, `v2`, `v3`) with an annotated git tag; `main` tracks the latest release (`v3`).

| Version | Branch | Git Tag | Commit | SPARE Pattern 1 Submission | Timestamp (MEZ) | Declared Frames | Leaderboard Score |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| **`v3`** *(latest, `main`)* | [`v3`](https://github.com/frannjs/Microscopy-Hackathon-26-1/tree/v3) | `pattern1-sub21-v3` | `HEAD` | **Pattern 1 · Submission #21** | `17 Dec 2026, 01:28` | `1 × 500 V` (slot `1`), `0 × 1 kV` | **`98.65 / 100`** |
| **`v2`** | [`v2`](https://github.com/frannjs/Microscopy-Hackathon-26-1/tree/v2) | `pattern1-sub11-v2` | `30c4ec6b82` | **Pattern 1 · Submission #11** | `16 Dec 2026, 10:56` | `1 × 500 V` (slot `1`), `0 × 1 kV` | **`98.65 / 100`** |
| **`v1`** | [`v1`](https://github.com/frannjs/Microscopy-Hackathon-26-1/tree/v1) | `pattern1-sub10-v1` | `36f10c72b8` | **Pattern 1 · Submission #10** | `16 Dec 2026, 10:44` | `1 × 500 V` (slot `1`), `0 × 1 kV` | **`98.65 / 100`** |

### Architectural Evolution (`v1` → `v2` → `v3`)

All three versions share one unified **four-stage physics-informed classical framework** (`run.py`, pure NumPy + SciPy, zero pretrained models): *(1) Haar MAD noise estimation, conservative drift alignment & IVW fusion → (2) Three-pass continuous periodic Variable-Projection MLE + Tobit debiasing → (3) Exact-variance multiscale + quadrature-demodulated defect detection → (4) Hybrid Bayesian parametric prior + structured non-Gaussian refinement + 2-band SURE 2D-DCT residual correction*.

- **`v1` ([branch `v1`](https://github.com/frannjs/Microscopy-Hackathon-26-1/tree/v1) · Submission #10 · `98.65 / 100`)**:
  - Three-pass defect-masked Variable Projection MLE (`L-BFGS-B`) with targeted F-tests for 1D harmonics (`k = 2..6`), 2D lattice terms (`m1·f1 + m2·f2`), linear/quadratic illumination shading, 1-DOF BIC axis-alignment, and Tobit EM clipping debiasing.
  - Exact-variance multiscale detector (`σ ∈ {0.9, 1.6, 2.8, 4.5}`) + bright/dark-guarded quadrature contrast-drop channel (`res * bg_ac`).
  - Clipping-aware Bayesian/Akaike Model Averaging (BMA, `pen = 4.6`) over `{M4_iso, M5_ellip, M6_rot, M7_supergauss}`, local contrast-modulation / 2nd-lobe refinement, 2-band SURE 2D-DCT residual correction, and Pass-3 all-pixel joint refit.
- **`v2` ([branch `v2`](https://github.com/frannjs/Microscopy-Hackathon-26-1/tree/v2) · Submission #11 · `98.65 / 100`)**:
  - Expands Pass-2 discovery to 1D harmonics `k = 2..8`, 2D lattice terms up to order 5 (`m1 = 1..3, m2 = -3..3`), a masked residual FFT scan, and a strict 4-DOF F-test for linear stripe contrast gradients.
  - Adds an analytical 90°-shifted quadrature background (`bg_quad`) for phase-shift defect detection and local phase-modulation (`cp * bg_quad * env`) reconstruction.
  - Adds joint 2-lobe Difference-of-Gaussians (DoG) and sharp rotated super-ellipse (`L_p` box) shape models, adaptive border/low-SNR BMA penalties (`4.6..5.4`), and Pass-3 continuous VP-MLE frequency refinement.
- **`v3` ([branch `v3`](https://github.com/frannjs/Microscopy-Hackathon-26-1/tree/v3) & `main` · Submission #21 · `98.65 / 100`)**:
  - **2nd-Order Bayes MMSE (Unscented Laplace Posterior Predictive Mean)**: Replaces plug-in MLE evaluation inside BMA by integrating over exact Gauss-Newton parameter covariance `Cov = σ²(JᵀJ + reg)⁻¹`, beating an omniscient 8-parameter CRLB MLE oracle in 40-trial Monte Carlo (`boxSSIM 0.99514` vs `0.99472`, `defRMSE 0.01072` vs `0.01108`).
  - **Periodic Lattice Group-SURE Harmonic Shrinkage**: Strict group chi-square gate (`p < 1e-6`) + exact 2-DOF block-SURE over `(cos, sin)` pairs — adds `0.0` false harmonics on pure sinusoids while jointly recovering weak harmonics on sharp 2D pillar arrays and non-sinusoidal lithography lines.
  - **Conservative 1-DOF Integer-Cycle Frequency BMA**: Softly snaps frequencies within statistical noise of exact integer cycle counts (`bgRMSE -12%` on integer-cycle grids, `0.00000` regression on arbitrary periods).
  - **Concentric Ring/Annulus Model & Robustness Fixes**: Adds a 5-parameter concentric ring model (`A·exp(-0.5((r-r0)/rw)²)`) and fixes edge-case regressions on line-edge roughness (`F1 → 1.000`), chirped periods (`F1 → 0.952`), and stripe-break dipoles (`F1 → 0.968`) via empirical-MAD-floored demodulated channels, a global phase-coherence guard, and phase-gated dipole merging while preserving `0 / 1,000` clean false positives.

---

## Overview

In low-dose scanning electron microscopy (SEM), acquiring multiple high-voltage scans improves signal-to-noise ratio (SNR) but increases electron dose, beam cost, and sample damage. This repository implements a fast, physics-informed, zero-training reconstruction and defect-detection pipeline (`run.py`, pure NumPy + SciPy, ~30–60 ms/field on CPU) that achieves **`98.65 / 100`** on SPARE Pattern 1 using only **a single 500 V scan (slot 1)**.

---

## Repository Structure

| File | Description |
| --- | --- |
| [`run.py`](run.py) | Standalone submission script (NumPy + SciPy only; zip directly for portal upload) |
| [`evaluate.py`](evaluate.py) | Reproduces synthetic checks, real Pattern 1 ablations, disjoint-subset validation, and figures |
| [`requirements.txt`](requirements.txt) | Runtime (`numpy`, `scipy`) and evaluation (`matplotlib`, `scikit-image`) dependencies |
| [`project-summary.md`](project-summary.md) | Two-page technical report covering frame counts, voltage tradeoffs, validation, drift, and limits |
| [`demo-transcript.md`](demo-transcript.md) | Voiceover script and shot list for the short demo video |
| [`figures/`](figures/) | Generated comparison and tradeoff plots |

---

## Quick Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Switch to any released version branch if reproducing a specific submission:
# git checkout v1   # Submission #10 (98.65/100)
# git checkout v2   # Submission #11 (98.65/100)
# git checkout v3   # Submission #21 (98.65/100, same as main)

# 1. Run full validation suite (synthetic photon-patch + 60-field stress test + Pattern 1 ablations)
python evaluate.py --data-dir /path/to/spare-pattern-1-frames

# 2. Run submission CLI on any SPARE manifest
python run.py --inputs /path/to/inputs.json --output prediction.zip
python -m zipfile -l prediction.zip
```

### Key Results Summary (`v3` / `main`)

| Run | Total Frames | 500 V Slots | 1 kV Slots | Simple Avg SSIM (vs 11-frame ref) | Ours SSIM (vs 11-frame ref) | Defect-Box SSIM | Detected `[x, y]` | Official Score (`v1`/`v2`/`v3`) |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: |
| **Single-frame 500 V (best)** | **1** | **1** | None | 0.7732 | **0.9998** | **0.9973** | `[[44, 40]]` | **98.65 / 100** |
| Two-frame 500 V | 2 | 1, 2 | None | 0.8773 | 0.9999 | 0.9992 | `[[44, 40]]` | — |
| Disjoint Split A | 3 | 1, 3, 5 | None | 0.9144 | 0.9999 | 0.9985 | `[[44, 40]]` | — |
| Disjoint Split B | 3 | 2, 4, 6 | None | 0.9127 | 0.9999 | 0.9984 | `[[44, 40]]` | — |
| Single-frame 1 kV | 1 | None | 1 | 0.9371 | 1.0000 | 0.9993 | `[[44, 40]]` | — |
| 2-frame mixed | 2 | 1 | 1 | 0.9167 | 0.9999 | 0.9991 | `[[44, 40]]` | — |

- **Official `photon-patch` synthetic benchmark (`seed=2026`, GT `[120, 76]`)**: `SSIM = 0.9999` (`defect-box = 0.9991`), predicted `[[120, 76]]` (`0.00 px` error) from 1 frame.
- **60-field diverse synthetic stress test (20 clean + 40 bright/dark/multi/tilted/harmonic/grid)**: `SSIM = 0.9995` (`min = 0.9975`), `F1 = 1.0000` (1-frame & 2-frame 500 V), `0 / 1,000` false positives across 1,000 clean 1-frame 500 V fields.
- **40-trial Monte Carlo vs. Omniscient 8-Parameter CRLB MLE Oracle (`64×64, σ=0.0886`)**:
  - Omniscient Oracle: `fullSSIM = 0.99953` | `boxSSIM = 0.99472` | `defRMSE = 0.01108` | `bgRMSE = 0.00246`
  - Blind `v2` (`98.65` LB): `fullSSIM = 0.99936` | `boxSSIM = 0.99495` | `defRMSE = 0.01093` | `bgRMSE = 0.00320`
  - Blind `v3` (`98.65` LB): `fullSSIM = 0.99944` | `boxSSIM = 0.99514` | `defRMSE = 0.01072` | `bgRMSE = 0.00281`

---

## Models & AI Tools Disclosure

- **Inference model in `run.py`**: None. Pure classical signal processing (`numpy` + `scipy`), zero trained neural network weights, no GPU required.
- **Development assistance**: Large language model coding assistants (Google Antigravity / Gemini and Claude) were used during algorithm design, stress-testing, code review, and documentation drafting. All code and experiments were executed and verified locally on the released SPARE data.
