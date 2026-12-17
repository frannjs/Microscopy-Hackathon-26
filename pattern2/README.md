# SPARE Pattern 2 · `v8.1` Grandmaster Reconstruction, Defect-Shape Recovery & Zero-Shot Detection

**Microscopy Hackathon 2026 — AISCIA / SPARE Challenge (Pattern 2: Textured SEM Defects)**  
**Team / Handle:** `@francoistan`  
**Runtime:** Standalone [`run.py`](run.py) (pure `numpy` + `scipy`, CPU-only, `~7.5–10 s/field` on `216×720`, `13.2 s` on `512×512`, `46.6 s` on `1024×1024`, zero PyTorch/GPU/OpenCV/scikit-image dependencies, zero pretrained weights)  
**Upload Archive:** `submission_pattern2.zip` (`run.py` at archive root, ~`19 KB`; built via `zip -j submission_pattern2.zip run.py`)  
**Recommended Frame Selection (`1 kV`):**
- **Qualifying / Max-Reliability (`8 × 1 kV`):** `2, 4, 6, 8, 10, 12, 14, 16` (`even8`)
- **Low-Dose / Leaderboard Optimization (`4 × 1 kV`, `-50%` beam cost):** `2, 6, 11, 15` (`spcd4`)

---

## Overview

Pattern 2 (`17 × 216 × 720`, 1 kV low-dose CD-SEM) exhibits fundamentally different physics from Pattern 1:
- **Heavy `[0, 1]` quantization & censoring**: `27.76%` of raw pixels are hard-clipped (`15.08%` at `0.0`, `12.68%` at `1.0`), quantized onto 122 interior 8-bit levels (`u[k] = (5 + 17k) / 2078`). Averaging or denoising in the clipped domain compresses true contrast by ~`27–30%`.
- **Homoscedastic, strongly correlated 1D horizontal scanline noise**: true pre-clip noise is `σ_raw = 0.400 ± 0.005` with strong horizontal correlation (`ACF_x(1..4) = [0.750, 0.372, 0.158, 0.074]`) and zero vertical correlation (`ACF_y ≈ 0.00`).
- **2-Hairpin repeating layout (`146.45 px` unit cell) + multiplicative SEM charging shadow + subpixel drift**: `textured-public` has a `73.2 px` hairpin/via pitch and a `146.45 px` 2-hairpin unit cell (`corr = 0.96`) with designed repeating `2P` line cuts (`x ≈ 218, 287`), a dynamic lower-right SEM charging box whose attenuation is **multiplicative + additive (`A ≈ g·B + b`)** rather than purely additive, and monotonic subpixel lateral drift (`dx ≈ -1.8 px`, `dy ≈ +0.4 px` across `f01..f16`).

![SPARE Pattern 2 Shared-Scale Reconstruction Comparison](figures/fig1_pattern2_reconstruction.png)

---

## Core Architecture (`run.py` — `v8.1` Grandmaster)

1. **Glitch-Resistant Structure-Tensor-Projected LOO Iterative Subpixel Registration**:
   - Eliminates self-noise pull by correlating each frame against the Leave-One-Out stack template with a mild ridge tie-breaker (`exp(-0.005 r²/ms²)`).
   - Smooth `2×2` structure-tensor eigen-decomposition detects rank-1 1D stripes at any orientation (horizontal, vertical, tilted) and projects out the unobservable null tangent (`0.000 px` error on static tilted stripes; `0.12–0.39 px` across `0.5–8×10 px` drift).
   - **Outlier-resistant MAD-inlier shift centering (`max(2.5, 3.5 · MAD)`)** prevents a single-frame stage jump (`+8, +10 px`) from dragging all clean frames off-center (`Glitch f3 clnSSIM: 0.848 → 0.9242 / 0.9272`, `FP: 2 → 0`, `0.0 px` defect hit).
2. **2-Iteration Raw-Coordinate Tobit-EM + Fast Parseval Adaptive Rectangular `AB-C-BM3D` (`w_obs = 0.00`)**:
   - Detects `[0, 1]` clipping on **unshifted** raw frames, estimates exact pre-clip `σ_raw` from unshifted censoring quantiles against a back-shifted pilot (accurate to `0.397–0.402` even under `31.3%` dark or `17.3%` bright one-sided clipping), imputes *only* censored pixels via exact truncated-normal conditional expectation, and Fourier-shifts the continuous frames losslessly.
   - Uses **Parseval's theorem (`||DCT(a) − DCT(b)||² ≡ ||a − b||²`) via 2D spatial integral images (`cumsum`)** + `float32` 3D-DCT Wiener filtering (`2.0×` faster total CPU runtime, `max_abs_diff = 1.55 × 10⁻⁷`), with automatic large-field (`> 600 kpx`) stride scaling (`1024×1024`: `177 s → 46.6 s`).
   - **DC-drift-invariant full-2D noise PSD estimation** + noise-anisotropy-adaptive patches (`(8, 16)` / `(16, 8)` / `(8, 8)`), adaptive non-overlapping exclusion, `±2P` lattice search, and a 2nd Tobit-EM pass before Stage-2 unbounded linear `AB-C-BM3D`.
3. **Hardened Zero-Shot SEM Defect Detector + Forward Local Affine Charging Model + Gated Shape Recovery**:
   - **Pure `float32` Norm-Expansion Context-Ring PatchCore** with dense axis-aligned offsets + `±1 px` phase refinement.
   - **Subpixel Parabolic 2D Lattice Discovery + Forward Hollow-Ring Local Affine SEM Charging Model (`A ≈ g·B + b`, zero division)**: predicts target cell `A` directly from shifted lattice twin `B` using a `31×31 \ 13×13` defect-free hollow ring and hybrid gain `g = 0.5·(g_cov + g_std)` clipped `[0.60, 1.65]` (`reg = 0.020`, edge-padded), combining Ridge-OLS noise shrinkage (`g_cov`) with shift-invariant moment-matching (`g_std`). Eliminates both additive dark-cut charging phantoms and `1/a` inverse-slope misalignment amplification, reducing cleanly to additive `g = 1` on flat or uniform shading.
   - **Balanced Outer-Ring Lattice Jitter + Exact Signed-Minimum Lattice Veto (`pure_min`)** + **FFT-Cached Pre-Whitened Multi-Scale & Anisotropic Matched Filtering** (`σ ∈ {1.4, 2.2, 3.5, 5.2}` + `(3.2, 1.4)` + `(1.4, 3.2)`), 2nd-order Taylor edge+curvature floor, **DC-invariant valid-masked 3-split Walsh-Hadamard consistency gate**, flat-patch missing-feature channel, and granular DoG fallback.
   - **Peak-Gated Sign-Consistent Localized Colored-Noise Wiener Restoration**: restores BM3D-attenuated compact/medium defect shapes into `recon_ssim` (`+0.041` Defect-Box SSIM on thin microbridges, `Keep 21% → 66%`), with **strictly `0.0000` change on clean fields** and **`0.0000` regression on already-sharp strong/large defects**.

---

## Verified Benchmarks (`v8.1` Final — 145+ Uncached End-to-End Runs)

### 1. All 8 Real `textured-public` Splits & Official Worker CLI (Oracle `disj64U`: `G1.5 = 0.6202`, `Unif7 = 0.6527`)

| Split / Field | Frames (`1 kV`) | `disj64U` (`G1.5`) | `disj64U` (`Unif7`) | vs `17f` Clean | Predicted Defects | `max_z / z_thr` (`v8.1`) |
|---|---|---:|---:|---:|---|---:|
| **`even8` (Recommended)** | `2,4,6,8,10,12,14,16` | **`0.6061`** (`97.7%` oracle) | **`0.6372`** | `0.9628` | **`[]` (0 FP)** | **`4.14 / 5.09`** (`+0.95σ`) |
| **`odd8`** | `1,3,5,7,9,11,13,15` | **`0.6037`** (`97.3%` oracle) | **`0.6340`** | `0.9634` | **`[]` (0 FP)** | **`4.43 / 5.09`** (`+0.66σ`) |
| **`spcd8`** | `1,3,5,8,10,12,15,17` | **`0.6036`** (`97.3%` oracle) | **`0.6339`** | `0.9654` | **`[]` (0 FP)** | **`4.22 / 5.09`** (`+0.87σ`) |
| **`even6` (`-25%` dose)** | `2,5,8,11,14,16` | **`0.5957`** (`96.0%` oracle) | **`0.6248`** | `0.9399` | **`[]` (0 FP)** | **`4.17 / 5.09`** (`+0.92σ`) |
| **`spcd4` (`-50%` dose)** | `2,6,11,15` | **`0.5871`** (`94.7%` oracle) | **`0.6157`** | `0.9216` | **`[]` (0 FP)** | **`4.67 / 5.09`** (`+0.42σ`) |
| **`first4`** | `1,2,3,4` | **`0.5850`** (`94.3%` oracle) | **`0.6137`** | `0.9193` | **`[]` (0 FP)** | **`4.24 / 5.09`** (`+0.85σ`) |
| **`all17`** | `1..17` | `0.6202` | `0.6527` | `1.0000` | **`[]` (0 FP)** | **`4.48 / 5.09`** (`+0.61σ`) |
| **`single1`** | `1` | `0.5231` | `0.5430` | `0.7963` | **`[]` (0 FP)** | **`4.57 / 5.40`** (`+0.83σ`) |
| **`synthetic-stripes` (`3× 500V`)** | `1,2,3` | `0.9975` (vs clean) | — | — | **`[[120, 76]]` (`0.0 px` err)** | `22.72 / 5.40` |

![SPARE Pattern 2 Acquisition Efficiency Tradeoff](figures/fig2_pattern2_tradeoff.png)

### 2. Three-Seed Uncached 36-Scenario Defect Detection Suite (`108` End-to-End Fields)

| Suite | `v4.3` (Sub #7) | `v5` (Sub #8) | `v7.2` (`s123` / `s2027`) | **`v8.1` (`seed=123`)** | **`v8.1` (OOS `seed=2027`)** | **`v8.1` (New OOS `seed=9999`)** | **`v8.1` 3-Seed Mean** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SAME-16** (16 hairpin fields) | `0.4186` | `0.3448` | `0.8276` / `0.8148` | **`0.8276`** | **`0.8148`** | **`0.8148`** | **`0.8191`** (all 3 > `0.814`) |
| **ALL-29** (universal layouts + drift + noise) | — | — | `0.8444` / `0.8182` | **`0.8444`** (`FP=2`) | **`0.8182`** (`FP=2`) | **`0.8182`** (`FP=2`) | **`0.8269`** (all 3 > `0.818`) |
| **WELL-33** (all 33 well-posed CD-SEM fields) | — | — | `0.8627` / `0.8519` | **`0.8846`** (**`FP=0`!**) | **`0.8519`** (`FP=2`) | **`0.8679`** (`FP=1`) | **`0.8681`** (**`3` FP / `99` fields**) |
| **ALL-36** (incl. 3 ill-posed synthetic edges) | — | — | `0.7458` / `0.7667` | **`0.7667`** | **`0.7797`** | **`0.8000`** | **`0.7821`** |

### 3. Adversarial Red-Team & 20-Trial Random-Position Monte Carlo (`v8.1` vs `v7.2`)

| Stress Test | `v7.2` | **`v8.1` Grandmaster** |
|---|---|---|
| **20-Trial Random-Position Monte Carlo (`cache_v8_35`)** | `0.6667` (`TP=16/20, FP=12`) | **`0.8718`** (`TP=17/20, FP=2` — **`6×` fewer FPs, `+0.2051` F1!**) |
| **20-Trial Uncached Monte Carlo (fresh `task-1746`)** | `0.7727` (`TP=17/20, FP=7`) | **`0.8000`** (`TP=16/20, FP=4` — clears `0.80`!) |
| **Glitch `f3 (+8, +10 px)` CLEAN 2P / +Bridge** | `clnSSIM = 0.848`, `2` FPs | **`clnSSIM = 0.9242 / 0.9272`, `0` FPs**, **`0.0 px` exact hit** |
| **Temporal Charging Ramp `+0.15` CLEAN 2P / +Bridge** | `[215, 60]` FP (`mz=6.30`) | **`0` FPs** (`mz=4.41/5.09`, `clnSSIM=0.9285`), `2.2 px` hit |
| **Extreme Drift `(8, 10)` + Bridge** | `0` FP, `1 px` hit | **`clnSSIM = 0.9363`, `0` FP**, `1.0 px` hit |
| **Heteroscedastic `3×` Poisson-Gaussian Noise (CLEAN / +Bridge)** | `0` FP, `1 px` hit | **`0` FPs** (`mz=4.32/5.09`, `clnSSIM=0.8998`), `1.4 px` hit |
| **Large-Image Runtime (`512×512` / `1024×1024`, 8f)** | `18.6 s` / `177.0 s` | **`13.2 s` (`0.9781`) / `46.6 s` (`0.9814`, `3.8×` faster, `0` FP)** |

---

## Portal Submission Log (`@francoistan`, SPARE Pattern 2)

| Submission | Date (MEZ) | Branch / Tag | Commit | Declared Frames (`1 kV`) | Portal Result | Portal Feedback |
|---|---|---|---|---|---|---|
| **Submission #7** | `16 Dec 2026, 11:24` | `version/v1-sub7` (`v1`) | `e7f7e71` | `8 × 1 kV` (`2,4,6,8,10,12,14,16`) | Unranked | `SSIM < 0.56`, `F1 < 0.80` |
| **Submission #8** | `16 Dec 2026, 11:42` | `version/v2-sub8` (`v2`) | `9b78220` | `8 × 1 kV` (`2,4,6,8,10,12,14,16`) | Unranked | `SSIM < 0.56`, `F1 < 0.80` |
| **Submission #15** | `17 Dec 2026, 01:03` | `version/v8-sub15` (`v8`) | `5f9fd73` | `8 × 1 kV` (`2,4,6,8,10,12,14,16`) | Unranked | `SSIM < 0.56`, `F1 < 0.80` |

---

## Quick Usage & Packaging

```bash
python3 -m pip install -r requirements.txt

# Run SPARE worker CLI on any Pattern 2 manifest
python3 run.py --inputs /path/to/inputs.json --output prediction.zip

# Package upload archive (run.py at archive root)
zip -j submission_pattern2.zip run.py
```

---

## Models & AI Tools Disclosure

- **Inference model in `run.py`**: None. Pure classical statistical signal processing (`numpy` + `scipy`), zero pretrained neural weights, zero external training data, CPU-only.
- **Development assistance**: Large language model coding assistants (Google Antigravity / Gemini) assisted with noise/censoring forensics, algorithm design, multi-seed and adversarial stress-testing, and documentation. All code and benchmarks were executed and verified locally on the released SPARE Pattern 2 data.
