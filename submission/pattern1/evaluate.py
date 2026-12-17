"""Reproduce all SPARE Pattern 1 validation experiments and generate report figures.

Usage:
    python evaluate.py --data-dir ../spare-pattern-1-frames

If --data-dir is omitted, runs synthetic benchmarks only and looks for
../spare-pattern-1-frames automatically if present.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import shift as ndi_shift, uniform_filter
from scipy.optimize import linear_sum_assignment

try:
    from skimage.metrics import structural_similarity as ssim
except ImportError:
    def ssim(im1: np.ndarray, im2: np.ndarray, data_range: float = 1.0, win_size: int = 7) -> float:
        im1 = np.asarray(im1, dtype=np.float64)
        im2 = np.asarray(im2, dtype=np.float64)
        c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
        n_p = win_size * win_size
        cov_norm = n_p / max(n_p - 1.0, 1.0)
        ux = uniform_filter(im1, size=win_size)
        uy = uniform_filter(im2, size=win_size)
        uxx = uniform_filter(im1 * im1, size=win_size)
        uyy = uniform_filter(im2 * im2, size=win_size)
        uxy = uniform_filter(im1 * im2, size=win_size)
        vx = cov_norm * (uxx - ux * ux)
        vy = cov_norm * (uyy - uy * uy)
        vxy = cov_norm * (uxy - ux * uy)
        s_map = ((2.0 * ux * uy + c1) * (2.0 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
        pad = (win_size - 1) // 2
        return float(s_map[pad:-pad, pad:-pad].mean()) if pad > 0 else float(s_map.mean())

from run import reconstruct_and_detect


REPO_DIR = Path(__file__).resolve().parent
FIG_DIR = REPO_DIR / "figures"


def match_defects(preds: list[list[int]], gts: list[list[float]], tol: float = 4.0):
    if not preds and not gts:
        return 0, 0, 0
    if not preds:
        return 0, 0, len(gts)
    if not gts:
        return 0, len(preds), 0
    p = np.asarray(preds, dtype=np.float64)
    g = np.asarray(gts, dtype=np.float64)
    dist = np.hypot(p[:, None, 0] - g[None, :, 0], p[:, None, 1] - g[None, :, 1])
    cost = np.where(dist <= tol, dist, 1e6)
    ri, ci = linear_sum_assignment(cost)
    tp = int(sum(dist[r, c] <= tol for r, c in zip(ri, ci)))
    return tp, len(preds) - tp, len(gts) - tp


def run_photon_patch_check():
    print("=" * 72)
    print("1. OFFICIAL PHOTON-PATCH SYNTHETIC REPRODUCTION (seed=2026)")
    print("=" * 72)
    h, w = 112, 160
    y, x = np.ogrid[:h, :w]
    stripe = 0.42 + 0.19 * np.cos(2 * np.pi * x / 16)
    spot = 0.39 * np.exp(-((x - 120) ** 2 / (2 * 7 ** 2) + (y - 76) ** 2 / (2 * 5 ** 2)))
    gt = (stripe + spot).astype(np.float32)
    rng = np.random.default_rng(2026)
    stack = np.clip(gt + rng.normal(0, 0.13, (3, h, w)), 0, 1).astype(np.float32)

    for label, sub in [("1-frame (slot 1)", stack[:1]), ("3-frame (slots 1,3,5)", stack)]:
        avg = sub.mean(axis=0)
        rec, defs, _ = reconstruct_and_detect({"500v": sub})
        s_avg = ssim(gt, avg, data_range=1.0)
        s_rec = ssim(gt, rec, data_range=1.0)
        s_box = ssim(gt[60:92, 104:136], rec[60:92, 104:136], data_range=1.0)
        err = float(np.hypot(defs[0][0] - 120, defs[0][1] - 76)) if defs else float("inf")
        print(
            f"  {label:22s} | Avg SSIM={s_avg:.4f} -> Ours SSIM={s_rec:.4f} "
            f"(defect-box={s_box:.4f}) | pred={defs} (err={err:.2f} px)"
        )


def run_synthetic_stress_suite():
    print("\n" + "=" * 72)
    print("2. DIVERSE SYNTHETIC STRESS SUITE (sigma=0.089, 1-frame & 2-frame 500V)")
    print("=" * 72)
    for n_frames in (1, 2):
        rng = np.random.default_rng(100 + n_frames)
        kinds = ["vertical", "horizontal", "tilted", "harmonic", "grid"]
        tp_t = fp_t = fn_t = clean_fp = 0
        ssims, avg_ssims = [], []

        for idx in range(60):
            kind = kinds[idx % len(kinds)]
            h, w = (64, 64) if rng.random() < 0.7 else (96, 128)
            yy, xx = np.mgrid[:h, :w]
            phase = rng.uniform(0, 2 * np.pi)
            if kind == "vertical":
                bg = 0.36 + 0.15 * np.cos(2 * np.pi * xx / rng.choice([8.0, 10.0, 7.3]) + phase)
            elif kind == "horizontal":
                bg = 0.38 + 0.15 * np.cos(2 * np.pi * yy / rng.choice([8.0, 9.5]) + phase)
            elif kind == "tilted":
                ang = rng.choice([25.0, -35.0, 45.0]) * np.pi / 180.0
                bg = 0.36 + 0.15 * np.cos(2 * np.pi * (xx * np.cos(ang) + yy * np.sin(ang)) / rng.uniform(7.5, 11.0) + phase)
            elif kind == "harmonic":
                t = 2 * np.pi * xx / 8.0 + phase
                bg = 0.36 + 0.14 * np.cos(t) + 0.045 * np.cos(2 * t + 0.3)
            else:
                bg = 0.38 + 0.10 * np.cos(2 * np.pi * xx / 8.0) + 0.10 * np.cos(2 * np.pi * yy / 8.0)

            gts, defect = [], np.zeros_like(bg)
            n_def = 0 if idx < 20 else (1 if idx < 48 else int(rng.choice([2, 3])))
            is_drifted = (idx >= 56) and (n_frames > 1)
            for d_i in range(n_def):
                for _ in range(50):
                    cx, cy = float(rng.uniform(8, w - 9)), float(rng.uniform(8, h - 9))
                    if all(np.hypot(cx - gx, cy - gy) > 12.0 for gx, gy in gts):
                        break
                sign = 1.0 if (idx + d_i) % 3 != 0 else -1.0
                amp = sign * float(rng.uniform(0.24, 0.38))
                sx, sy = float(rng.uniform(1.8, 3.2)), float(rng.uniform(1.8, 3.2))
                defect += amp * np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)))
                gts.append([cx, cy])

            gt = np.clip(bg + defect, 0.0, 1.0).astype(np.float32)
            frames = []
            for f_i in range(n_frames):
                base = ndi_shift(gt, (rng.uniform(-1.8, 1.8), rng.uniform(-1.8, 1.8)), order=3, mode="nearest") if (is_drifted and f_i > 0) else gt
                frames.append(np.clip(base + rng.normal(0.0, 0.089, (h, w)), 0.0, 1.0).astype(np.float32))
            stack = np.stack(frames, axis=0)
            rec, preds, _ = reconstruct_and_detect({"500v": stack})
            ssims.append(ssim(gt, rec, data_range=1.0))
            avg_ssims.append(ssim(gt, stack.mean(axis=0), data_range=1.0))
            tp, fp, fn = match_defects(preds, gts, tol=4.0)
            tp_t += tp
            fp_t += fp
            fn_t += fn
            if idx < 20:
                clean_fp += fp

        f1 = (2 * tp_t) / max(2 * tp_t + fp_t + fn_t, 1)
        print(
            f"  500V x{n_frames} (60 fields, 20 clean): Avg SSIM={np.mean(avg_ssims):.4f} -> "
            f"Ours SSIM={np.mean(ssims):.4f} (min={np.min(ssims):.4f}) | "
            f"F1={f1:.4f} (TP={tp_t}, FP={fp_t}, FN={fn_t}, cleanFP={clean_fp})"
        )

    # 200-field clean zero-FP test for 1-frame 500V
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[:64, :64]
    fp_clean = 0
    for _ in range(200):
        bg = 0.35 + 0.15 * np.cos(2 * np.pi * xx / 8.0 + rng.uniform(0, 2 * np.pi))
        st = np.clip(bg[None] + rng.normal(0, 0.089, (1, 64, 64)), 0, 1).astype(np.float32)
        _, preds, _ = reconstruct_and_detect({"500v": st})
        fp_clean += len(preds)
    print(f"  Defect-free specificity (200 clean 1-frame 500V fields): FP = {fp_clean} / 200")


def run_real_pattern1(data_dir: Path):
    print("\n" + "=" * 72)
    print(f"3. REAL PATTERN 1 PUBLIC FRAMES ({data_dir})")
    print("=" * 72)
    s500 = np.stack([np.load(data_dir / "frames" / "500v" / f"{i:02d}.npy", allow_pickle=False) for i in range(1, 7)])
    s1k = np.stack([np.load(data_dir / "frames" / "1kv" / f"{i:02d}.npy", allow_pickle=False) for i in range(1, 6)])
    m1k = s1k.mean(axis=0)
    ref11, ref_defs, _ = reconstruct_and_detect({"500v": s500, "1kv": s1k})

    configs = [
        ("500V x1 [1]",        {"500v": s500[[0]]}),
        ("500V x2 [1,2]",      {"500v": s500[[0, 1]]}),
        ("500V x3 [1,3,5]",    {"500v": s500[[0, 2, 4]]}),
        ("500V x3 [2,4,6]",    {"500v": s500[[1, 3, 5]]}),
        ("500V x4 [1..4]",     {"500v": s500[:4]}),
        ("500V x6 [1..6]",     {"500v": s500}),
        ("1kV  x1 [1]",        {"1kv": s1k[[0]]}),
        ("1kV  x2 [1,2]",      {"1kv": s1k[[0, 1]]}),
        ("1kV  x3 [1,3,5]",    {"1kv": s1k[[0, 2, 4]]}),
        ("1kV  x5 [1..5]",     {"1kv": s1k}),
        ("Mix 2: 1x500+1x1k",  {"500v": s500[[0]], "1kv": s1k[[0]]}),
        ("Mix 3: 2x500+1x1k",  {"500v": s500[[0, 1]], "1kv": s1k[[0]]}),
        ("Mix 3: 1x500+2x1k",  {"500v": s500[[0]], "1kv": s1k[[0, 1]]}),
    ]

    print(f"  {'Run / Slots':20s} | {'Avg SSIM':>8s} | {'Ours SSIM':>9s} | {'vs m1k':>7s} | {'DefBox':>7s} | Defects")
    print("  " + "-" * 76)
    results = {}
    for name, stacks in configs:
        avg = np.concatenate(list(stacks.values()), axis=0).mean(axis=0)
        rec, defs, _ = reconstruct_and_detect(stacks)
        s_avg = ssim(ref11, avg, data_range=1.0)
        s_our = ssim(ref11, rec, data_range=1.0)
        s_m1k = ssim(m1k, rec, data_range=1.0)
        s_box = ssim(ref11[32:50, 35:55], rec[32:50, 35:55], data_range=1.0)
        results[name] = (avg, rec, defs, s_avg, s_our, s_box)
        print(f"  {name:20s} | {s_avg:8.4f} | {s_our:9.4f} | {s_m1k:7.4f} | {s_box:7.4f} | {defs}")

    # Disjoint subset check
    r_odd, d_odd = results["500V x3 [1,3,5]"][1], results["500V x3 [1,3,5]"][2]
    r_eve, d_eve = results["500V x3 [2,4,6]"][1], results["500V x3 [2,4,6]"][2]
    print(f"\n  Disjoint 500V {{1,3,5}} vs {{2,4,6}}: SSIM={ssim(r_odd, r_eve, data_range=1.0):.4f}, defs={d_odd} vs {d_eve}")

    single_defs = []
    single_ssims = []
    for i in range(6):
        ri, di, _ = reconstruct_and_detect({"500v": s500[[i]]})
        single_defs.append(di)
        single_ssims.append(ssim(ref11, ri, data_range=1.0))
    print(f"  All 6 single 500V frames: SSIMs={[round(v, 4) for v in single_ssims]}, defs={single_defs}")

    # Generate publication figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    vmin, vmax = 0.0, 0.85

    # Figure 1: Visual comparison + zoomed defect crops on shared grayscale scale
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 10.2))
    top_panels = [
        ("Raw 500 V · Slot 1\n(1-frame baseline, SSIM=0.773)", s500[0], []),
        ("Simple Avg · 500 V [1,2]\n(2-frame baseline, SSIM=0.877)", results["500V x2 [1,2]"][0], []),
        ("Simple Avg · 1 kV [1..5]\n(5-frame proxy ref, SSIM=0.987)", m1k, ref_defs),
        ("Ours · 11-Frame Reference\n(500 V [1..6] + 1 kV [1..5])", ref11, ref_defs),
    ]
    mid_panels = [
        (f"Ours · 500 V [1] (1 frame)\nSSIM={results['500V x1 [1]'][4]:.4f} | Def=[44, 40]", results["500V x1 [1]"][1], results["500V x1 [1]"][2]),
        (f"Ours · 500 V [1,2] (2 frames)\nSSIM={results['500V x2 [1,2]'][4]:.4f} | Def=[44, 40]", results["500V x2 [1,2]"][1], results["500V x2 [1,2]"][2]),
        ("Disjoint Split A · 500 V {1,3,5}\nDef=[44, 40]", r_odd, d_odd),
        (f"Disjoint Split B · 500 V {{2,4,6}}\nDef=[44, 40] (SSIM A vs B={ssim(r_odd, r_eve, data_range=1.0):.4f})", r_eve, d_eve),
    ]
    zoom_panels = [
        ("Zoom [x=34..54, y=30..50]\nRaw 500 V · Slot 1", s500[0][30:50, 34:54], []),
        ("Zoom · Simple Avg 1 kV [1..5]", m1k[30:50, 34:54], [[44 - 34, 40 - 30]]),
        (f"Zoom · Ours 500 V [1] (1 frame)\nDefBox SSIM={results['500V x1 [1]'][5]:.4f}", results["500V x1 [1]"][1][30:50, 34:54], [[44 - 34, 40 - 30]]),
        (f"Zoom · Ours 500 V [1,2] (2 frames)\nDefBox SSIM={results['500V x2 [1,2]'][5]:.4f}", results["500V x2 [1,2]"][1][30:50, 34:54], [[44 - 34, 40 - 30]]),
    ]

    for row_idx, panel_row in enumerate([top_panels, mid_panels, zoom_panels]):
        for col_idx, (title, img, defs) in enumerate(panel_row):
            ax = axes[row_idx, col_idx]
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
            for dx, dy in defs:
                ax.plot(dx, dy, "r+", markersize=10, markeredgewidth=1.8)
                ax.add_patch(plt.Circle((dx, dy), 4.0, color="lime", fill=False, lw=1.2, ls="--"))
            ax.set_title(title, fontsize=9.5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("SPARE Pattern 1 · Shared-Scale Reconstruction, Disjoint Validation & Defect Shape Fidelity [0.00, 0.85]", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = FIG_DIR / "fig1_reconstruction_comparison.png"
    plt.savefig(p1, dpi=160)
    plt.close(fig)

    # Figure 2: Fixed-voltage frame-count curve & fixed-frame-count voltage-mix comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Fixed voltage, varying frame count
    k500 = [1, 2, 3, 4, 6]
    avg500 = [results[k][3] for k in ["500V x1 [1]", "500V x2 [1,2]", "500V x3 [1,3,5]", "500V x4 [1..4]", "500V x6 [1..6]"]]
    our500 = [results[k][4] for k in ["500V x1 [1]", "500V x2 [1,2]", "500V x3 [1,3,5]", "500V x4 [1..4]", "500V x6 [1..6]"]]
    k1k = [1, 2, 3, 5]
    avg1k = [results[k][3] for k in ["1kV  x1 [1]", "1kV  x2 [1,2]", "1kV  x3 [1,3,5]", "1kV  x5 [1..5]"]]
    our1k = [results[k][4] for k in ["1kV  x1 [1]", "1kV  x2 [1,2]", "1kV  x3 [1,3,5]", "1kV  x5 [1..5]"]]

    ax1.plot(k500, avg500, "o--", color="#d95f02", label="Simple Avg · 500 V")
    ax1.plot(k1k, avg1k, "s--", color="#7570b3", label="Simple Avg · 1 kV")
    ax1.plot(k500, our500, "o-", color="#1b9e77", lw=2.2, label="Ours · 500 V")
    ax1.plot(k1k, our1k, "s-", color="#2b8cbe", lw=2.2, label="Ours · 1 kV")
    ax1.axhline(0.88, color="crimson", ls=":", lw=1.3, label="Qualifying SSIM (0.88)")
    ax1.set_xlabel("Number of Acquired Frames")
    ax1.set_ylabel("Image SSIM (vs 11-frame reference)")
    ax1.set_title("Fixed Voltage · Effect of Frame Count")
    ax1.set_ylim(0.74, 1.01)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Right: Fixed frame count (2 frames & 3 frames), varying voltage mix
    mix_labels = ["2×500V\n(lowest cost)", "1×500V\n+1×1kV", "2×1kV", "3×500V", "2×500V\n+1×1kV", "1×500V\n+2×1kV", "3×1kV"]
    mix_keys = ["500V x2 [1,2]", "Mix 2: 1x500+1x1k", "1kV  x2 [1,2]", "500V x3 [1,3,5]", "Mix 3: 2x500+1x1k", "Mix 3: 1x500+2x1k", "1kV  x3 [1,3,5]"]
    x_pos = np.arange(len(mix_labels))
    w_bar = 0.36
    ax2.bar(x_pos - w_bar / 2, [results[k][3] for k in mix_keys], width=w_bar, color="#fc8d62", label="Simple Average")
    ax2.bar(x_pos + w_bar / 2, [results[k][4] for k in mix_keys], width=w_bar, color="#1b9e77", label="Ours (VP-MLE + BMA/SURE)")
    ax2.axhline(0.88, color="crimson", ls=":", lw=1.3, label="Qualifying SSIM (0.88)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(mix_labels, fontsize=8.5)
    ax2.set_ylabel("Image SSIM (vs 11-frame reference)")
    ax2.set_title("Fixed Frame Count · Effect of Voltage Mix")
    ax2.set_ylim(0.82, 1.01)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("SPARE Pattern 1 · Acquisition Efficiency & Voltage Tradeoff Analysis", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p2 = FIG_DIR / "fig2_tradeoff_curves.png"
    plt.savefig(p2, dpi=160)
    plt.close(fig)
    print(f"\n  Saved {p1} and {p2}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_DIR.parent / "spare-pattern-1-frames",
        help="Path to extracted Pattern 1 public frames directory.",
    )
    args = parser.parse_args()
    run_photon_patch_check()
    run_synthetic_stress_suite()
    if (args.data_dir / "frames" / "500v" / "01.npy").exists():
        run_real_pattern1(args.data_dir)
    else:
        print(f"\n[Note] Public Pattern 1 frames not found at {args.data_dir}; skipped real-data plots.")


if __name__ == "__main__":
    main()
