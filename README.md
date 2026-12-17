# Low-Dose SEM Reconstruction and Defect Detection

**AISCIA / SPARE Challenge · Microscopy Hackathon 2026**
<br />
**Team `@francoistan`** · Franco Stratta & Kunhe Zhong · Technical University of Munich (TUM CIT)

[![Demo Video](https://img.shields.io/badge/Demo_Video-YouTube_2m21s-DC2626?style=flat-square)](https://www.youtube.com/watch?v=LByx76paXo0)
[![Live Evaluator](https://img.shields.io/badge/Live_Evaluator-Interactive_Workbench-375C9E?style=flat-square)](https://frannjs.github.io/Microscopy-Hackathon-26/)
[![Presentation](https://img.shields.io/badge/Slides-10--Slide_Deck-162642?style=flat-square)](https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html)
[![Report](https://img.shields.io/badge/Report-2--Page_PDF-475569?style=flat-square)](https://github.com/frannjs/Microscopy-Hackathon-26/blob/main/submission/project-summary.pdf)
[![Runtime](https://img.shields.io/badge/Runtime-NumPy_%2B_SciPy_CPU-0F766E?style=flat-square)](#quick-start)

Scanning electron microscopes (SEMs) inspect nanometer-scale chip circuits [1], but taking many high-energy scans damages delicate materials and slows down factories. Taking a single low-energy scan is fast and gentle, yet leaves images buried in grain, saturated black/white pixels, and horizontal scan streaks.

Because the two challenge tracks come from very different imaging regimes, we built a dedicated **single-scan (1×)** CPU solver for each (pure `NumPy` + `SciPy`, zero PyTorch or GPU dependencies): a purely statistical model for **Pattern 1**, and a compact neural + non-local hybrid pipeline for **Pattern 2**. Throughout this page, image similarity is measured with **SSIM** (`1.0` = identical to reference), and all defect coordinates are zero-based `[x, y]` pairs.

![Single-frame Pattern 1 and Pattern 2 reconstruction overview](docs/results_overview.png)
*Figure 1. Single-scan results on both public SPARE fields (shared `[0, 1]` grayscale scale). Left: Pattern 1 (`1× 500 V`, `64 × 64 px`) raw scan, reconstruction with detected defect `[44, 40]`, 11-scan reference, and 3× defect zoom. Right: Pattern 2 (`1× 1 kV`, `216 × 720 px`) raw scan (`27.8%` clipped), reconstruction with `4 / 4` real cuts found, and single-scan stress test with two added impurities (`6 / 6` found).*

---

## Results

Portal scores are maintained only in Markdown (`README.md`, [`pattern1/README.md`](pattern1/README.md), [`pattern2/README.md`](pattern2/README.md)) so all figures and slides stay evergreen as submissions evolve.

| Track | Portal Score | Submission | Declared Scan | Local Quality | Defect Detection | CPU Time |
| --- | ---: | --- | --- | --- | --- | ---: |
| **Pattern 1** | **99.09 / 100** | P1 `#121` | `1× 500 V` (slot `4`) | `0.9995` SSIM (`0.9998` slot `1`) | `[44, 40]` · `0.00 px` half-stack shift · `0 / 1,000` false alarms | ~60 ms |
| **Pattern 2** | **81.13 / 100** | P2 `#163` | `1× 1 kV` (slot `2`) | `0.9638` mean SSIM (17 single scans) | `62 / 68` real cuts (`F1 = 0.9254`) · `4 / 4` on slot `2` | ~14–19 s |

---

## Solution for Pattern 1 (`pattern1/`)

Pattern 1 (`64 × 64 px`) shows a regular repeating line pattern captured at low voltage (`500 V`), where heavy grain noise hides a subtle bright bump. Because the underlying pattern is strictly periodic, `pattern1/run.py` solves it analytically with zero learned weights:

1. **Fit Spacing and Tilt [2, 3]:** Measures the noise level and fits the exact line spacing (`16.0 px`) and angle directly from the single noisy scan using Variable Projection [2] while correcting for clipped pixels [3].
2. **Self-Tuned Denoising [4]:** Cleans the repeating lines automatically without labeled training data (SURE shrinkage [4]), then preserves local irregularities within a compact `6.5 px` support radius so sharp edges and the defect shape are never blurred.
3. **Noise-Calibrated Detection:** Subtracts the clean repeating background and flags only signals standing well above the local noise floor, pinpointing `[44, 40]` with `0 / 1,000` false alarms on defect-free images.

### Frame-Count, Voltage, and Consistency Checks

All six `500 V` slots produce nearly identical reconstructions (`0.9995`–`0.9998` SSIM, identical `[44, 40]` detection); Figure 1 illustrates slot `1`, and portal submission `#121` declares slot `4`. One gentle `500 V` scan already matches a stronger `1 kV` scan (`0.9998` vs. `1.0000` SSIM) at half the voltage:

| Pattern 1 Test (Exact Slots) | Scans | Raw Avg SSIM | Ours SSIM | Defect Found |
| --- | ---: | ---: | ---: | --- |
| **1× 500 V [4] (Submission #121)** | 1 | 0.7686 | **0.9995** | `[44, 40]` |
| 1× 500 V [1] | 1 | 0.7732 | 0.9998 | `[44, 40]` |
| 2× 500 V [1, 2] (same voltage) | 2 | 0.8773 | 0.9999 | `[44, 40]` |
| Separate Half A · 3× 500 V [1, 3, 5] | 3 | 0.9144 | 0.9999 | `[44, 40]` |
| Separate Half B · 3× 500 V [2, 4, 6] | 3 | 0.9127 | 0.9999 | `[44, 40]` |
| 1× 1 kV [1] (higher voltage, 1 scan) | 1 | 0.9371 | 1.0000 | `[44, 40]` |
| Labeled synthetic check (`[120, 76]`) | 1 | — | 0.9999 | `[120, 76]` (`0.0 px` error) |

![Pattern 1 intensity profile, frame-count scaling, and separate half-stack check](docs/pattern1_analysis.png)
*Figure 2. Pattern 1 validation: (a) 1D intensity slice through the defect at `[44, 40]` showing our single-scan curve tracking the 11-scan reference, (b) fixed-voltage SSIM across 1 to 6 scans against the 0.88 qualifying threshold, and (c) two separate 3-scan halves (`[1, 3, 5]` vs. `[2, 4, 6]`) agreeing with `0.00 px` shift.*

<details>
<summary>More Pattern 1 diagnostic plots (full 12-panel grid and voltage-mix comparison)</summary>
<br />

![Pattern 1 reconstruction comparison](pattern1/figures/fig1_reconstruction_comparison.png)

![Pattern 1 dose-voltage tradeoff curves](pattern1/figures/fig2_tradeoff_curves.png)

</details>

---

## Solution for Pattern 2 (`pattern2/`)

Pattern 2 (`216 × 720 px`) is a real textured circuit scan with non-uniform features and tiny dark line cuts. Measuring the 17 public `1 kV` scans uncovered three physical distortions that break naive averaging and standard denoisers:

- **Saturated pixels (`27.8%`):** `15.1%` of pixels clip to pure black (`0.0`) and `12.7%` clip to pure white (`1.0`), washing out plain averages by ~30%.
- **Horizontal scan streaks:** Neighboring pixels along the same horizontal scanline share `75%` noise correlation (`ACF_x = 0.75` at 1 px lag), whereas vertical neighbors are uncorrelated (`ACF_y ≈ 0.00`).
- **Brightness drift and stage shift:** Slow charging shifts brightness across the image, and the microscope stage drifts by `2.26 px` peak-to-peak across the 17-frame burst.

![Pattern 2 physical forensics: censoring map, 2D FFT, noise ACF, and stage drift](docs/pattern2_forensics.png)
*Figure 3. Measured distortions across the 17 real Pattern 2 scans that directly motivate each stage of our pipeline: (a) clipped pixels at `0.0` (cyan) and `1.0` (orange), (b) 2D frequency spectrum revealing the `146.45 px` repeating circuit unit, (c) strong horizontal streak correlation vs. uncorrelated vertical noise, and (d) stage drift across frames 1–17.*

### Method (`1× 1 kV`, slot `2`)
1. **Compact NumPy U-Net (`865 KB`) [3, 5]:** A small 231k-parameter U-Net trained for clipped sensors [3, 5] restores missing contrast in pure NumPy and automatically rotates vertical layouts.
2. **Self-Supervised Context Fusion [6]:** Removes slow brightness drift, averages matching clean regions elsewhere on the same chip to cancel horizontal streaks without hiding local defects, and smooths residual artifacts via 3D block-matching filtering (BM3D [6]).
3. **Raw-Scan Verification and Cut Restore:** Checks every candidate cut directly against the original raw scan so the model never hallucinates errors (`[217, 57]`, `[217, 204]`, `[285, 8]`, `[286, 155]` on slot `2`), then restores full contrast (`×1.42`) and crisp dark cut shapes (`r = 16`, `raw <= 0.04`).

### Scan-Count Scaling, Stress Test, and Unseen Layouts

Because single-frame reconstruction already reaches `0.9700` SSIM and catches all 4 real cuts with zero false alarms, adding extra scans brings diminishing returns relative to beam dose:

| Pattern 2 Test (1 kV Slots) | Scans | Raw Avg SSIM | Clean SSIM | Real Cuts Found |
| --- | ---: | ---: | ---: | --- |
| **1× 1 kV [2] (Submission #163)** | 1 | 0.1712 | **0.9700** | `4 / 4 · 0 extra` |
| 2× 1 kV [1, 10] | 2 | 0.3011 | 0.9789 | `4 / 4 · 0 extra` |
| 4× 1 kV [2, 6, 11, 15] | 4 | 0.4857 | 0.9830 | `4 / 4 · 0 extra` |
| 8× 1 kV [2, 4, …, 16] | 8 | 0.7188 | 0.9882 | `4 / 4 · 0 extra` |

- **17-scan consistency:** Across all 17 real single scans, the denoiser averages `0.9638` SSIM and detects `62 / 68` real cuts (`F1 = 0.9254`, `13 / 17` scans with zero false alarms).
- **Added-impurity stress test (Figure 1g & 4b):** Injecting an unseen dark void and bright particle onto real slot `2` yields `6 / 6` detections (`4` real cuts + `2` added impurities) with `0` false alarms and `0.71 px` mean error.
- **Unseen synthetic layouts (Figure 4c):** Tested directly against noiseless synthetic ground truth under severe `27.8%` clipping (where raw single-scan SSIM starts at `0.07–0.17`), our single-scan solver improves all `6 / 6` unseen layouts by `+0.23` to `+0.58` SSIM.

![Pattern 2 residual noise, zoomed defect crops, and 6-domain OOD generalization](docs/pattern2_validation.png)
*Figure 4. Single-scan Pattern 2 checks: (a) removed noise (`Raw − Clean`) confirming no lost chip lines, (b) `32 × 32 px` raw vs. reconstructed crops for real cuts and added impurities, and (c) single-frame SSIM gains across all 6 unseen synthetic chip layouts.*

---

## Drift, Limits, and Disclosure

- **Stage drift:** Acquiring a single scan eliminates inter-frame drift completely. When multiple scans are provided, both solvers align them automatically via subpixel Fourier registration [7].
- **Known limits:** Pattern 1 relies on straight repeating lines, so curved layouts or ultra-faint defects require additional scans. Pattern 2's context fusion narrows on completely non-repeating textures, and `6 / 68` faint cuts across the 17 single scans were missed where severe clipping erased raw-scan evidence.
- **Models and AI disclosure:** Pattern 1 uses pure math and statistics (no neural network). Pattern 2 uses a custom 231k-parameter U-Net (`unet_v8_weights.npz`, `865 KB`, pure NumPy). Gemini / Antigravity and Claude assisted with prototyping, debugging, and writing; all models, tests, and numbers were independently verified on real scans.

---

## Interactive Web Evaluator (`evaluator/`)

Explore reconstructions, zoomed crops, clipping maps, 2D FFT spectra, noise residuals, and 1D intensity profiles directly in the browser:

- **Live Workbench:** https://frannjs.github.io/Microscopy-Hackathon-26/
- **Slides (Web / PPTX / PDF):** https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html
- **Local Server (`python3 evaluator/server.py --port 8765`):** Connects live to `pattern1/run.py` and `pattern2/run.py` for custom frame selection and interactive click-to-inject defect testing.

---

## Quick Start

Requires Python 3.11+ (`numpy`, `scipy`, `pillow`, `matplotlib`):

```sh
git clone https://github.com/frannjs/Microscopy-Hackathon-26.git
cd Microscopy-Hackathon-26
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Unified CLI (works on public downloads or SPARE worker manifests)
python3 submission/run.py --inputs /path/to/spare-pattern-1-frames/inputs.json --output prediction_p1.zip
python3 submission/run.py --inputs /path/to/spare-pattern-2-frames/inputs.json --output prediction_p2.zip

# Standalone track solvers (SPARE worker manifest format)
python3 pattern1/run.py --inputs /path/to/p1/inputs.json --output prediction_p1.zip
python3 pattern2/run.py --inputs /path/to/p2/inputs.json --output prediction_p2.zip

# Local web evaluator and slides
python3 evaluator/server.py --port 8765
```

Each output ZIP contains `submission.json` (zero-based `[x, y]` defect coordinates) and float32 `[0, 1]` `.npy` reconstructions under `images/`. Pre-built portal archives are included at [`pattern1/submission_pattern1.zip`](pattern1/submission_pattern1.zip) and [`pattern2/submission_pattern2.zip`](pattern2/submission_pattern2.zip).

---

## Repository Structure

```text
Microscopy-Hackathon-26/
├── README.md
├── requirements.txt
├── docs/                             # Score-free publication figures (Figures 1–4)
├── pattern1/                         # Pattern 1 statistical solver, benchmarks & portal ZIP
├── pattern2/                         # Pattern 2 hybrid solver, 865 KB weights & portal ZIP
├── evaluator/                        # Interactive web workbench, slides & PPTX/PDF exports
└── submission/                       # Clean SPARE submission package (PDF, MD, video, CLI)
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
