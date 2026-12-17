# Low-Dose SEM Reconstruction & Defect Detection

**Team:** Franco Stratta & Kunhe Zhong (`@francoistan`), Technical University of Munich (TUM CIT)  
**Challenge:** AISCIA / SPARE, Microscopy Hackathon 2026  
**Supporting files:** [README](README.md) · [2-Page PDF Report](project-summary.pdf) · [Demo Video (YouTube)](https://www.youtube.com/watch?v=LByx76paXo0) · [Local MP4](demo.mp4) · [Transcript](demo-transcript.md)  
**Online links:** [Demo Video (YouTube)](https://www.youtube.com/watch?v=LByx76paXo0) · [GitHub Repository](https://github.com/frannjs/Microscopy-Hackathon-26) · [Live Interactive Evaluator](https://frannjs.github.io/Microscopy-Hackathon-26/) · [Slides](https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html)

---

## 1. Problem & Single-Frame Acquisition

Scanning electron microscopes inspect nanometer-scale chip circuits [1], but taking many high-energy scans damages delicate materials and slows down factories. Taking a single low-energy scan is fast and gentle, yet leaves the image buried in grainy noise, saturated black/white pixels, and horizontal streaks.

Because the two challenge patterns behave differently, we built two lightweight CPU solvers (pure `NumPy` + `SciPy`) that recover clean images and pinpoint defects from **just one scan (1×)**, with no extra calibration or alignment frames. Image quality is reported with SSIM (similarity to a clean reference, where `1.0` is identical):

| Track / Image Size | Total Scans | Voltage & Exact Slot IDs | Main Imaging Challenges | CPU Time |
| --- | --- | --- | --- | --- |
| **Pattern 1** (64×64 repeating lines) | 1 frame | `1× 500 V` [Slot 4], `0× 1 kV` [none] | Heavy grain noise hiding a faint bump; unknown line spacing and tilt | ~60 ms |
| **Pattern 2** (216×720 circuit scan) | 1 frame | `0× 500 V` [none], `1× 1 kV` [Slot 2] | 27.8% saturated black/white pixels, streaky scanlines, uneven brightness, and tiny dark cuts | ~14–19 s |

---

## 2. Solution for Pattern 1 (`1× 500 V [Slot 4]`, 64×64 px)

### Method
1. **Fit Spacing & Tilt [2, 3]:** Measures the grain level, then fits the exact line spacing (`16.0 px`) and angle directly from the single noisy scan using fast curve fitting (Variable Projection [2]) while correcting for clipped pixels [3].
2. **Self-Tuned Denoising [4]:** Cleans the repeating lines automatically without needing labeled training data [4], then preserves local irregularities with a second refinement pass so edges and defect shapes stay sharp.
3. **Noise-Calibrated Detection:** Subtracts the clean repeating background and flags only signals standing well above the expected local noise floor, pinpointing the bump at `[44, 40]` with zero false alarms on clean scans.

### Scan Count, Voltage Comparison & Consistency

| Pattern 1 Test (Exact Slots) | Scans | Raw Avg SSIM | Ours SSIM | Defect Found |
| --- | ---: | ---: | ---: | --- |
| **1× 500 V [4] (Selected)** | 1 | 0.7686 | **0.9995** | `[44, 40]` |
| 1× 500 V [1] (same voltage, other slot) | 1 | 0.7732 | 0.9998 | `[44, 40]` |
| 2× 500 V [1, 2] (same voltage) | 2 | 0.8773 | 0.9999 | `[44, 40]` |
| Separate Half A · 3× 500 V [1, 3, 5] | 3 | 0.9144 | 0.9999 | `[44, 40]` |
| Separate Half B · 3× 500 V [2, 4, 6] | 3 | 0.9127 | 0.9999 | `[44, 40]` |
| 1× 1 kV [1] (higher voltage, 1 scan) | 1 | 0.9371 | 1.0000 | `[44, 40]` |
| 1× 500 V + 1× 1 kV [1; 1] (mixed) | 2 | 0.9197 | 0.9999 | `[44, 40]` |

### Notes & Limitations
- One `500 V` scan matches a `1 kV` scan (`0.9998` vs `1.0000` SSIM) at half the voltage, and splitting the 6 scans into two separate halves gives the exact same defect location (`0.00 px` shift).
- On the labeled synthetic check (known center `[120, 76]`), the solver predicts `[120, 76]` (`0.0 px` error, `0.9933` SSIM) with `0 / 1,000` false alarms on defect-free images. All coordinates are zero-based `[x, y]` pairs.
- Using one scan avoids stage drift between frames (multiple frames align automatically [7]). Because the method relies on straight repeating lines, curved layouts or very faint defects need more scans.

---

## 3. Solution for Pattern 2 (`1× 1 kV [Slot 2]`, 216×720 px)

### Method
1. **Compact NumPy U-Net [3, 5]:** Over a quarter (`27.8%`) of pixels clip to pure black or white, washing out simple averages. A compact 231k-parameter U-Net (`865 KB`) [5] trained for clipped sensors [3] restores missing contrast in pure NumPy and auto-rotates vertical lines.
2. **Self-Supervised Fusion [6]:** Removes uneven brightness (charging), averages matching clean regions elsewhere on the same chip to cancel streaky noise without hiding local defects, and smooths artifacts via matching-block filtering [6].
3. **Raw-Scan Gate & Cut Restore:** Checks every candidate defect directly against the original raw scan (after filtering out scanline streaks) so the model never hallucinates errors, then restores full contrast (`×1.42`) and crisp dark cut shapes.

### Scan Count, Unseen Layouts & Stress Test

| Pattern 2 Test (Slots) | Scans | Raw Avg SSIM | Clean SSIM | Cuts Found |
| --- | ---: | ---: | ---: | --- |
| **1× 1 kV [2] (Selected)** | 1 | 0.1712 | **0.9700** | `4/4 · 0 extra` |
| 2× 1 kV [1, 10] | 2 | 0.3011 | 0.9789 | `4/4 · 0 extra` |
| 8× 1 kV [2, 4, …, 16] | 8 | 0.7188 | 0.9882 | `4/4 · 0 extra` |

- **17-Scan Consistency, Drift & Limits:** Slot 2 detects all 4 real cuts at `[217, 57]`, `[217, 204]`, `[285, 8]`, and `[286, 155]`. Across all 17 real single scans, the denoiser averages `0.9638` SSIM and finds `62 / 68` real cuts (93% detection score, `13 / 17` scans with zero false alarms). One scan avoids the `1.8 px` stage drift seen across bursts (multiple scans align automatically [7]). Gains drop on non-repeating textures, and `6 / 68` faint cuts were missed where severe clipping erased raw evidence.
- **Unseen Chip Layouts (6 / 6 Improved from 1 Scan):** Vertical lines 90° (`0.151 → 0.730`), via / contact holes (`0.077 → 0.422`), diagonal 45° lines (`0.160 → 0.483`), curved paths (`0.141 → 0.461`), fine pitch 0.5× (`0.172 → 0.463`), and random granular texture (`0.071 → 0.305`).
- **Injected Impurity Stress Test:** On real `1× 1 kV` [Slot 2] with two added impurities (a dark void and a bright particle), the solver detects all `6 / 6` anomalies (4 real cuts + 2 added impurities) with `0` false alarms and `0.71 px` mean error, while the removed noise map (`Raw − Clean`) shows no lost chip lines.

---

## 4. Reproducibility & Disclosure

- **Models & AI Disclosure:** Pattern 1 uses pure math and statistics (no neural network). Pattern 2 uses a custom compact U-Net (231k parameters, `865 KB`, pure NumPy, no GPU needed). Gemini / Antigravity and Claude assisted with prototyping, debugging, and writing; all models, tests, and numbers were independently verified on real scans.
- **Reproduce Locally:**
  ```sh
  # Outputs submission.json (defect [x, y] coordinates) + float32 .npy reconstructions
  git clone https://github.com/frannjs/Microscopy-Hackathon-26.git
  cd Microscopy-Hackathon-26 && pip install -r requirements.txt
  # Public downloads: the unified CLI picks the declared slot (P1: 500 V slot 4, P2: 1 kV slot 2)
  python3 submission/run.py --inputs spare-pattern-1-frames/inputs.json --output p1.zip
  python3 submission/run.py --inputs spare-pattern-2-frames/inputs.json --output p2.zip
  # SPARE worker layout (inputs.json with "frame_ids"): the standalone solvers run as uploaded
  python3 pattern1/run.py --inputs p1/inputs.json --output p1.zip
  python3 pattern2/run.py --inputs p2/inputs.json --output p2.zip
  ```

---

## 5. References

1. imec, *Advancing Lithography Through AI & Accelerated Computing* (Use Case 1).
2. Golub, G. H. & Pereyra, V. (1973), *The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate*, SIAM J. Numer. Anal. 10(2), 413–432.
3. Tobin, J. (1958), *Estimation of Relationships for Limited Dependent Variables*, Econometrica 26(1), 24–36.
4. Stein, C. M. (1981), *Estimation of the Mean of a Multivariate Normal Distribution*, Ann. Statist. 9(6), 1135–1151.
5. Ronneberger, O., Fischer, P. & Brox, T. (2015), *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI, 234–241.
6. Dabov, K., Foi, A., Katkovnik, V. & Egiazarian, K. (2007), *Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering*, IEEE Trans. Image Process. 16(8), 2080–2095.
7. Guizar-Sicairos, M., Thurman, S. T. & Fienup, J. R. (2008), *Efficient Subpixel Image Registration Algorithms*, Opt. Lett. 33(2), 156–158.
