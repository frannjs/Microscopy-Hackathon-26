# Team @francoistan · SPARE Final Submission

**Low-Dose SEM Reconstruction & Defect Detection**  
Franco Stratta & Kunhe Zhong · Technical University of Munich (TUM CIT)

| Deliverable | File / Link |
| --- | --- |
| Project description (2 pages) | [project-summary.pdf](project-summary.pdf) and [project-summary.md](project-summary.md) |
| Code repository | This folder matches the official sample layout; public repo at https://github.com/frannjs/Microscopy-Hackathon-26 |
| Demo video (2 min 21 s, 1080p) | https://www.youtube.com/watch?v=LByx76paXo0 ([local MP4](demo.mp4) and [transcript](demo-transcript.md)) |
| Live interactive web evaluator | https://frannjs.github.io/Microscopy-Hackathon-26/ |
| Presentation slides (Web / PPTX / PDF) | https://frannjs.github.io/Microscopy-Hackathon-26/presentation.html |
| SPARE submission IDs | Pattern 1 `#121` (commit `5b7b5ff`, `99.09 / 100`) and Pattern 2 `#163` (commit `f73c062`, `81.13 / 100`); details in the [main README](../README.md#submission-ids-and-matching-commits) |

The PDF report and the demo video were finalized before the last Pattern 1 run, so they still show Pattern 1 on `500 V` slot `1` (Submission `#21`, `98.65`). `#121` on slot `4` (`99.09`) is the same solver plus a compact defect support.

---

## Acquisition Declaration

Both tracks run from a **single scan (1×)** with zero discarded alignment or calibration frames:

| Track | Image Size | Total Scans | 500 V Frame Slots | 1 kV Frame Slots | CPU Runtime |
| --- | --- | ---: | --- | --- | ---: |
| **Pattern 1** | 64 × 64 px | 1 | `4` | None | ~60 ms |
| **Pattern 2** | 216 × 720 px | 1 | None | `2` | ~14–19 s |

---

## Reproduce Locally

Both solvers run strictly on CPU using `NumPy` and `SciPy` (no PyTorch or GPU dependencies). From this folder:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# Unified entrypoint (auto-detects Pattern 1 vs Pattern 2 from inputs.json, or pass --pattern 1|2)
python3 run.py --inputs /path/to/spare-pattern-1-frames/inputs.json --output prediction_p1.zip
python3 run.py --inputs /path/to/spare-pattern-2-frames/inputs.json --output prediction_p2.zip
python3 -m zipfile -l prediction_p1.zip
```

`pattern1/run.py` and `pattern2/run.py` can be invoked directly only on a SPARE worker manifest (an `inputs.json` with `frame_ids`); for the public downloads use `run.py` as above. Each output ZIP contains `submission.json` (zero-based `[x, y]` defect coordinates and frame counts) and the reconstructed float32 `[0, 1]` `.npy` image under `images/`.

---

## Folder Structure

```text
submission/
├── README.md
├── project-summary.pdf        # 2-page visual project report
├── project-summary.md         # Editable text version of the report
├── demo.mp4                   # 2-minute demo video (1920x1080)
├── demo-transcript.md         # Timestamped transcript of demo.mp4
├── requirements.txt           # Lightweight CPU dependencies
├── run.py                     # Unified CLI entrypoint (auto-routes Pattern 1 / Pattern 2)
├── pattern1/
│   ├── run.py                 # Standalone Pattern 1 solver
│   ├── evaluate.py            # Local validation script
│   ├── figures/               # Diagnostic comparison plots
│   └── README.md
└── pattern2/
    ├── run.py                 # Standalone Pattern 2 solver
    ├── unet_v8_weights.npz    # Compact 865 KB U-Net weights (pure NumPy)
    ├── evaluate.py            # Local validation script
    └── README.md
```

---

## Contact

- **Franco Stratta** · [franco.stratta@tum.de](mailto:franco.stratta@tum.de)
- **Kunhe Zhong** · [john.zhong@tum.de](mailto:john.zhong@tum.de)
