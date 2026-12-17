# Low-Dose SEM Reconstruction & Defect Detection

**Microscopy Hackathon 2026** · Franco Stratta & Kunhe Zhong (`@francoistan`)

**Live Interactive Evaluator:** https://frannjs.github.io/Microscopy-Hackathon-26/ · **Slides:** https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html

Pure `NumPy` + `SciPy` CPU solvers (zero PyTorch/GPU runtime dependencies) for low-dose Scanning Electron Microscopy reconstruction and defect detection across **Pattern 1** (classical variable-projection MLE + 2nd-order Bayes MMSE) and **Pattern 2** (hybrid 231k-parameter NumPy U-Net + self-supervised charging-invariant non-local filtering), paired with an interactive local optical evaluator and presentation.

---

## Summary

| Track | Acquisition | Approach | Reconstruction | Defect Detection | Runtime |
|---|---|---|---|---|---|
| **Pattern 1** | `1× 500 V` (slot 1) | Classical VarPro MLE + Group-SURE + 2nd-Order Bayes MMSE | `0.9998` SSIM vs 11f ref (`98.65 / 100`) | `[44, 40]` · `0.00 px` disjoint shift · `0 / 1,000` clean FPs | `~60 ms` CPU |
| **Pattern 2** | `1× 1 kV` (single scan) | Hybrid 231k-param NumPy U-Net (`CI-VMF-UNet`) + `CI-BM3D` + Analytical `AB-C-BM3D` | `77.98 / 100` (`0.9638` mean `E_clip` SSIM) | `62 / 68` real cuts (`F1 = 0.9254`, `13 / 17` frames `0` FP) | `~14–19 s` CPU |

---

## Repository Layout

```text
Microscopy-Hackathon-26/
├── pattern1/
│   ├── run.py                # Standalone Pattern 1 classical solver
│   ├── evaluate.py           # Local benchmarks & figure generation
│   ├── figures/              # Reconstruction & voltage tradeoff plots
│   └── README.md
├── pattern2/
│   ├── run.py                # Standalone Pattern 2 hybrid neural + non-local solver
│   ├── unet_v8_weights.npz   # 231k-parameter U-Net weights (865 KB, executed in NumPy)
│   ├── evaluate.py           # Local verification scripts
│   └── README.md
├── evaluator/
│   ├── index.html            # Interactive optical SEM workbench
│   ├── presentation.html     # 11-slide project presentation
│   ├── server.py             # Local Python server for live run.py execution
│   ├── build_data.py         # Precomputes static assets/manifest.js
│   └── assets/               # Precomputed manifest, logos & portraits
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Pattern 1 standalone CLI (1x 500 V)
python3 pattern1/run.py --inputs /path/to/spare-pattern-1-frames/inputs.json --output prediction_p1.zip

# Pattern 2 standalone CLI (1x 1 kV)
python3 pattern2/run.py --inputs /path/to/spare-pattern-2-frames/inputs.json --output prediction_p2.zip

# Launch interactive evaluator & slides
python3 evaluator/server.py --port 8765
```

- **Evaluator:** `http://127.0.0.1:8765/`
- **Slides:** `http://127.0.0.1:8765/presentation.html`

---

## Contact

- **Franco Stratta** — `franco.stratta@tum.de`
- **Kunhe Zhong** — `john.zhong@tum.de`
