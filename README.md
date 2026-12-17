# Low-Dose SEM Reconstruction and Defect Detection

**AISCIA / SPARE Challenge · Microscopy Hackathon 2026**
<br />
**Team `@francoistan`** · Franco Stratta & Kunhe Zhong · Technical University of Munich (TUM CIT)

[![Demo Video](https://img.shields.io/badge/Demo_Video-YouTube_2m21s-DC2626?style=flat-square)](https://www.youtube.com/watch?v=LByx76paXo0)
[![Live Evaluator](https://img.shields.io/badge/Live_Evaluator-Interactive_Workbench-375C9E?style=flat-square)](https://frannjs.github.io/Microscopy-Hackathon-26/)
[![Presentation](https://img.shields.io/badge/Slides-10--Slide_Deck-162642?style=flat-square)](https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html)
[![Report](https://img.shields.io/badge/Report-2--Page_PDF-475569?style=flat-square)](https://github.com/frannjs/Microscopy-Hackathon-26/blob/main/submission/project-summary.pdf)
[![Runtime](https://img.shields.io/badge/Runtime-NumPy_%2B_SciPy_CPU-0F766E?style=flat-square)](#quick-start-and-reproducibility)

Lightweight, CPU-only solvers (`NumPy` + `SciPy`, zero PyTorch or GPU runtime dependencies) for reconstructing clean semiconductor Scanning Electron Microscopy (SEM) images and detecting nanometer-scale defects from a **single low-dose scan (1×)** across both SPARE challenge tracks, paired with a browser-based optical inspection workbench.

![Single-frame Pattern 1 and Pattern 2 reconstruction overview](docs/results_overview.png)
*Figure 1. Single-scan reconstructions on the public SPARE fields (identical `[0, 1]` grayscale scale). Left: Pattern 1 (`1× 500 V`, `64 × 64 px`) input, reconstruction with detected defect `[44, 40]`, 11-scan reference, and 3× defect crop. Right: Pattern 2 (`1× 1 kV`, `216 × 720 px`) raw scan (`27.8%` clipped), reconstruction with `4 / 4` detected cuts, and single-scan stress test with two added impurities (`6 / 6` detected).*

---

## Results

All portal scores are tracked in Markdown only (this table, [`pattern1/README.md`](pattern1/README.md), and [`pattern2/README.md`](pattern2/README.md)) so figures and slides remain evergreen across submissions.

| Track | Portal Score | Submission ID | Declared Acquisition | Local Reconstruction | Defect Detection | CPU Runtime |
| --- | ---: | --- | --- | --- | --- | ---: |
| **Pattern 1** | **99.09 / 100** | P1 `#121` | `1× 500 V` (slot `4`) | `0.9995` SSIM vs. 11f ref (`0.9998` slot `1`) | `[44, 40]` · `0.00 px` disjoint shift · `0 / 1,000` clean FPs | ~60 ms |
| **Pattern 2** | **81.13 / 100** | P2 `#163` | `1× 1 kV` (slot `2`) | `0.9638` mean `E_clip` SSIM (17 single scans) | `62 / 68` real cuts (`F1 = 0.9254`) · `4 / 4` on slot `2` | ~14–19 s |

---

## Pattern 1: Statistical Signal Reconstruction (`pattern1/`)

Pattern 1 (`64 × 64 px` periodic line-space grating) suffers from strong shot noise at low landing energy (`500 V`, `σ ≈ 0.068`). Rather than averaging multiple frames or increasing beam voltage, `pattern1/run.py` recovers the clean grating and isolates localized anomalies from a single `500 V` frame with zero learned weights:

1. **Noise Estimation and Variable-Projection MLE [2, 3]:** Estimates noise variance via Haar `HH` MAD and jointly fits continuous subpixel grating pitch (`16.0 px`), orientation, and harmonic amplitudes via analytical-gradient `L-BFGS-B` with Tobit clipped-pixel debiasing.
2. **Group-SURE Shrinkage and Bayesian Refinement [4]:** Denoises periodic modes via Stein-unbiased Group-SURE without ground truth (`p < 10⁻⁶`), then refines localized anomalies with an unscented Laplace posterior mean and compact `6.5 px` defect support (`DEFECT_SUPPORT_RADIUS`).
3. **Calibrated Matched-Filter Detection:** Scores the background-subtracted residual against the exact per-pixel variance map and a 90° quadrature channel, isolating `[44, 40]` with `0 / 1,000` false alarms on clean Monte Carlo scans.

| Pattern 1 Run (Exact Slots) | Scans | Raw Avg SSIM | Ours SSIM (11f ref) | Defect Found |
| --- | ---: | ---: | ---: | --- |
| **1× 500 V [4] (Submission #121)** | 1 | 0.7686 | **0.9995** | `[44, 40]` |
| 1× 500 V [1] | 1 | 0.7732 | 0.9998 | `[44, 40]` |
| 2× 500 V [1, 2] | 2 | 0.8773 | 0.9999 | `[44, 40]` |
| Disjoint Split A · 3× 500 V [1, 3, 5] | 3 | 0.9144 | 0.9999 | `[44, 40]` |
| Disjoint Split B · 3× 500 V [2, 4, 6] | 3 | 0.9127 | 0.9999 | `[44, 40]` |
| 1× 1 kV [1] | 1 | 0.9371 | 1.0000 | `[44, 40]` |
| Synthetic check (`photon-patch`, seed 2026) | 1 | — | 0.9999 | `[120, 76]` (`0.0 px` err) |

![Pattern 1 intensity profile, frame-count scaling, and disjoint verification](docs/pattern1_analysis.png)
*Figure 2. Pattern 1 verification: (a) 1D intensity profile across row `y = 40` passing through the defect at `[44, 40]`, (b) fixed-voltage SSIM scaling from 1 to 6 scans against the 0.88 qualifying gate, and (c) disjoint half-stack consistency (`[1, 3, 5]` vs. `[2, 4, 6]`, `0.00 px` shift).*

<details>
<summary>Additional Pattern 1 diagnostic plots (full 12-panel comparison and voltage-mix bars)</summary>
<br />

![Pattern 1 reconstruction comparison](pattern1/figures/fig1_reconstruction_comparison.png)

![Pattern 1 dose-voltage tradeoff curves](pattern1/figures/fig2_tradeoff_curves.png)

</details>

---

## Pattern 2: Hybrid Neural and Non-Local Reconstruction (`pattern2/`)

Forensic inspection of the 17 public `1 kV` frames (`216 × 720 px`) identified three physical distortions that break naive averaging and standard denoisers:

- **Hard `[0, 1]` sensor clipping (`27.76%`):** `15.08%` clipped at `0.0` and `12.68%` at `1.0` on an 8-bit grid `u[k] = (5 + 17k) / 2078`, compressing plain frame averages by ~30%.
- **Anisotropic 1D scanline noise:** Pre-clip `σ = 0.400 ± 0.005` with strong horizontal autocorrelation (`ACF_x = [0.75, 0.37, 0.16]`) vs. `ACF_y ≈ 0.00`.
- **Charging and stage drift:** Multiplicative brightness variation (`A ≈ g·B + b`) and `-1.82 px` drift across the 17-frame burst.

![Pattern 2 physical forensics: censoring map, 2D FFT, noise ACF, and stage drift](docs/pattern2_forensics.png)
*Figure 3. Pattern 2 physical telemetry from `textured-public` (17 × 1 kV scans): (a) pixelwise `[0, 1]` censoring map (`27.76%` clipped), (b) 2D FFT revealing the `146.45 px` 2-hairpin unit cell, (c) strong horizontal scanline noise correlation vs. uncorrelated vertical noise, and (d) 17-frame subpixel stage drift trajectory.*

### Single-Frame Pipeline (`1× 1 kV`, slot `2`)
1. **Clipping-Aware Pure-NumPy U-Net (`FreqSEMUNetV8`, 865 KB) [3, 5]:** 231k-parameter 4-scale residual U-Net trained in `E_clip`-space with automatic 90° structure-tensor canonicalization, executed strictly in `NumPy` + `SciPy`.
2. **Self-Supervised `CI-VMF` + `CI-BM3D` [6]:** Estimates 2D noise autocorrelation online, removes slow charging, fuses uncorrelated full-chip structural twins via Kish `M_eff` weighting, and suppresses residual CNN ripples with receptive-field-blind 3D-DCT BM3D (`dist >= 44 px`, `60/40` blend with analytical BM3D).
3. **2D-PSD Pre-Whitened Raw-Evidence Gate:** Verifies every candidate cut directly against the raw `1 kV` scan so the network cannot hallucinate defects (`[[217, 57], [217, 204], [285, 8], [286, 155]]` on slot `2`).
4. **Contrast and Cut-Shape Restoration:** Applies calibrated contrast gain (`×1.42` about the image mean) and a localized Gaussian raw-dark pull (`r = 16`, `raw <= 0.04`) around confirmed cuts to restore crisp trench geometry.

### Local Verification and Unseen-Layout Generalization (`1× 1 kV`)
- **All 17 real single scans:** `0.9638` mean `E_clip` SSIM (`0.9700` on slot `2`), `62 / 68` real cuts (`F1 = 0.9254`, `13 / 17` frames with `0` false positives).
- **Injected impurity stress test (`slot 2 + 2` impurities):** Detects `6 / 6` anomalies (4 real cuts + dark void `[140, 125]` + bright particle `[585, 85]`) with `0` false positives and `0.71 px` mean error.
- **Unseen synthetic layouts (`6 / 6` improved from a single `1 kV` scan):**

| Unseen Synthetic Layout (`1× 1 kV`) | Raw SSIM | Ours (`1× 1 kV`) | Gain |
| --- | ---: | ---: | ---: |
| Vertical lines (90° rotated) | 0.151 | 0.730 | +0.579 |
| Via / contact hole array | 0.077 | 0.422 | +0.345 |
| Diagonal (45°) grating | 0.160 | 0.483 | +0.323 |
| Curved paths | 0.141 | 0.461 | +0.320 |
| Fine pitch (0.5×) | 0.172 | 0.463 | +0.291 |
| Random granular texture | 0.071 | 0.305 | +0.234 |

![Pattern 2 residual noise, zoomed defect crops, and 6-domain OOD generalization](docs/pattern2_validation.png)
*Figure 4. Pattern 2 validation from a single `1 kV` scan: (a) removed scanline noise residual (`Raw − Clean`) confirming zero periodic structure leakage, (b) `32 × 32 px` raw vs. reconstructed defect crops for real cuts and added impurities, and (c) single-frame SSIM gains across all 6 unseen synthetic chip layouts.*

---

## Interactive Web Evaluator (`evaluator/`)

The repository includes an optical SEM workbench hosted on GitHub Pages with zero installation required:

- **Live Workbench:** https://frannjs.github.io/Microscopy-Hackathon-26/ (split curtain, 4-panel decomposition, pixelwise clipping map, 2D FFT spectrum, 4× synchronized loupe, 1D scanline cross-section, validation charts, and raw burst player).
- **Presentation Deck:** https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html (with one-click PPTX and PDF exports).
- **Local Server Mode (`python3 evaluator/server.py --port 8765`):** Connects directly to `pattern1/run.py` and `pattern2/run.py` for custom ≤8-frame selection and interactive click-to-inject defect testing.

---

## Quick Start and Reproducibility

Requires Python 3.11+ with lightweight CPU dependencies (`numpy`, `scipy`, `pillow`, `matplotlib`):

```sh
git clone https://github.com/frannjs/Microscopy-Hackathon-26.git
cd Microscopy-Hackathon-26
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Unified CLI (auto-detects Pattern 1 vs Pattern 2 on public downloads or worker manifests)
python3 submission/run.py --inputs /path/to/spare-pattern-1-frames/inputs.json --output prediction_p1.zip
python3 submission/run.py --inputs /path/to/spare-pattern-2-frames/inputs.json --output prediction_p2.zip

# Or invoke the standalone track solvers directly (SPARE worker manifest format)
python3 pattern1/run.py --inputs /path/to/p1/inputs.json --output prediction_p1.zip
python3 pattern2/run.py --inputs /path/to/p2/inputs.json --output prediction_p2.zip

# Launch local interactive evaluator and slides
python3 evaluator/server.py --port 8765
```

Portal submission archives are pre-built at [`pattern1/submission_pattern1.zip`](pattern1/submission_pattern1.zip) and [`pattern2/submission_pattern2.zip`](pattern2/submission_pattern2.zip).

---

## Repository Structure

```text
Microscopy-Hackathon-26/
├── README.md
├── requirements.txt
├── docs/
│   ├── results_overview.png          # Score-free single-frame reconstruction figure
│   ├── pattern1_analysis.png         # Pattern 1 profile, scaling, and disjoint proof
│   ├── pattern2_forensics.png        # Pattern 2 censoring, FFT, ACF, and drift telemetry
│   └── pattern2_validation.png       # Pattern 2 residual, defect crops, and OOD bars
├── pattern1/
│   ├── run.py                        # Standalone Pattern 1 statistical solver
│   ├── submission_pattern1.zip       # Portal archive (run.py)
│   ├── evaluate.py                   # Local benchmarks and figure generation
│   ├── figures/                      # Reconstruction and voltage-tradeoff plots
│   └── README.md
├── pattern2/
│   ├── run.py                        # Standalone Pattern 2 hybrid solver
│   ├── unet_v8_weights.npz           # 231k-parameter U-Net weights (865 KB, NumPy)
│   ├── submission_pattern2.zip       # Portal archive (run.py + weights)
│   ├── evaluate.py                   # Local verification scripts
│   └── README.md
├── evaluator/
│   ├── index.html                    # Interactive optical SEM workbench
│   ├── presentation.html             # Project presentation deck
│   ├── app.js / styles.css           # Frontend UI and optical tools
│   ├── server.py                     # Local server for live solver execution
│   ├── build_data.py                 # Static manifest builder
│   ├── export_deck.py                # 16:9 PDF and PPTX deck exporter
│   └── assets/                       # Precomputed manifest, logos, and exports
└── submission/
    ├── README.md                     # Self-contained SPARE submission package
    ├── project-summary.pdf           # 2-page visual project report
    ├── project-summary.md            # Editable Markdown report
    ├── demo.mp4                      # 2-minute demo video (1080p)
    ├── demo-transcript.md            # Timestamped video transcript
    └── run.py                        # Unified CLI entrypoint
```

---

## References

1. imec, *Advancing Lithography Through AI & Accelerated Computing* (Use Case 1: Single-Frame SEM Denoising).
2. Golub, G. H. & Pereyra, V. (1973), *The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate*, SIAM J. Numer. Anal. 10(2), 413–432.
3. Tobin, J. (1958), *Estimation of Relationships for Limited Dependent Variables*, Econometrica 26(1), 24–36.
4. Stein, C. M. (1981), *Estimation of the Mean of a Multivariate Normal Distribution*, Ann. Statist. 9(6), 1135–1151.
5. Ronneberger, O., Fischer, P. & Brox, T. (2015), *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI, 234–241.
6. Dabov, K., Foi, A., Katkovnik, V. & Egiazarian, K. (2007), *Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering*, IEEE Trans. Image Process. 16(8), 2080–2095.
7. Guizar-Sicairos, M., Thurman, S. T. & Fienup, J. R. (2008), *Efficient Subpixel Image Registration Algorithms*, Opt. Lett. 33(2), 156–158.

---

## Authors

- **Franco Stratta** · [franco.stratta@tum.de](mailto:franco.stratta@tum.de) · [LinkedIn](https://www.linkedin.com/in/francostratta/)
- **Kunhe Zhong** · [john.zhong@tum.de](mailto:john.zhong@tum.de) · [LinkedIn](https://www.linkedin.com/in/kunhe-zhong-093091410/)
