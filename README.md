# Low-Dose SEM Reconstruction & Defect Detection

**Microscopy Hackathon 2026** · Franco Stratta & Kunhe Zhong (`@francoistan`)

Pure classical statistical signal processing (`NumPy` + `SciPy`, CPU-only, zero pretrained weights) for low-dose Scanning Electron Microscopy reconstruction and defect detection across **Pattern 1** and **Pattern 2**, paired with an interactive local optical evaluator and presentation.

---

## Summary

| Track | Acquisition | Reconstruction | Defect Detection | Runtime / Peak RAM |
|---|---|---|---|---|
| **Pattern 1** | `1× 500 V` (slot 1) | `0.9998` SSIM vs 11-frame ref (`98.65 / 100`) | `[44, 40]` · `0.00 px` disjoint shift · `0 / 1,000` clean FPs | `~60 ms` CPU |
| **Pattern 2** | `8× 1 kV` (`even8`) | `0.6061` `disj64U` (`97.7%` oracle) · `0.9628` clean SSIM | `0 / 8` real split FPs · `0.8681` 3-seed `WELL-33` F1 | `~8–10 s` CPU · `418 MB` RAM |

---

## Repository Layout

```text
Microscopy-Hackathon-26/
├── pattern1/
│   ├── run.py           # Standalone Pattern 1 solver
│   ├── evaluate.py      # Local benchmarks & figure generation
│   ├── figures/         # Reconstruction & voltage tradeoff plots
│   └── README.md
├── pattern2/
│   ├── run.py           # Standalone Pattern 2 solver
│   ├── evaluate.py      # Local multi-seed & ablation verification
│   └── README.md
├── evaluator/
│   ├── index.html       # Interactive optical SEM workbench
│   ├── presentation.html# 8-slide 3-minute project presentation
│   ├── server.py        # Local Python server for live run.py execution
│   ├── build_data.py    # Precomputes static assets/manifest.js
│   └── assets/          # Precomputed manifest & slide assets
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Pattern 1 standalone CLI
python3 pattern1/run.py --inputs /path/to/spare-pattern-1-frames/inputs.json --output prediction_p1.zip

# Pattern 2 standalone CLI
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
