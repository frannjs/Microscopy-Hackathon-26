"""Reproduce all SPARE Pattern 2 validation experiments, ablations, and report figures.

Usage:
    python evaluate.py --data-dir ../spare-pattern-2-frames
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import shift as ndi_shift, uniform_filter
from scipy.optimize import linear_sum_assignment

from run import reconstruct_and_detect, run as run_cli

REPO_DIR = Path(__file__).resolve().parent
FIG_DIR = REPO_DIR / "figures"


def ssim_exact(img1: np.ndarray, img2: np.ndarray, data_range: float = 1.0, win_size: int = 7) -> float:
    im1, im2 = img1.astype(np.float64), img2.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ux, uy = uniform_filter(im1, win_size), uniform_filter(im2, win_size)
    uxx, uyy = uniform_filter(im1 * im1, win_size), uniform_filter(im2 * im2, win_size)
    uxy = uniform_filter(im1 * im2, win_size)
    c = (win_size * win_size) / (win_size * win_size - 1)
    vx = np.maximum(c * (uxx - ux * ux), 0.0)
    vy = np.maximum(c * (uyy - uy * uy), 0.0)
    vxy = c * (uxy - ux * uy)
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    p = (win_size - 1) // 2
    return float(s[p:-p, p:-p].mean())


def ssim_unbiased(
    est: np.ndarray, noisy_ref: np.ndarray, ref_var_map: np.ndarray, data_range: float = 1.0, win_size: int = 7
) -> float:
    im1, im2 = est.astype(np.float64), noisy_ref.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ux, uy = uniform_filter(im1, win_size), uniform_filter(im2, win_size)
    uxx, uyy = uniform_filter(im1 * im1, win_size), uniform_filter(im2 * im2, win_size)
    uxy = uniform_filter(im1 * im2, win_size)
    c = (win_size * win_size) / (win_size * win_size - 1)
    vx = np.maximum(c * (uxx - ux * ux), 0.0)
    vy = np.maximum(c * (uyy - uy * uy) - uniform_filter(ref_var_map, win_size) * 0.94, 0.0)
    vxy = c * (uxy - ux * uy)
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    p = (win_size - 1) // 2
    return float(s[p:-p, p:-p].mean())


def match_defects(preds: list[list[int]], gts: list[list[float]], tol: float = 8.0):
    if not preds and not gts:
        return 0, 0, 0, []
    if not preds:
        return 0, 0, len(gts), []
    if not gts:
        return 0, len(preds), 0, []
    p = np.asarray(preds, dtype=np.float64)
    g = np.asarray(gts, dtype=np.float64)
    dist = np.hypot(p[:, None, 0] - g[None, :, 0], p[:, None, 1] - g[None, :, 1])
    ri, ci = linear_sum_assignment(np.where(dist <= tol, dist, 1e6))
    errs = [float(dist[r, c]) for r, c in zip(ri, ci) if dist[r, c] <= tol]
    tp = len(errs)
    return tp, len(preds) - tp, len(gts) - tp, errs


def run_real_pattern2(data_dir: Path):
    print("=" * 84)
    print(f"1. REAL PATTERN 2 PUBLIC FRAMES ({data_dir})")
    print("=" * 84)
    frames = np.stack([
        np.load(data_dir / "frames" / "1kv" / f"{i:02d}.npy", allow_pickle=False)
        for i in range(1, 18)
    ], axis=0).astype(np.float64)

    odd9 = frames[0::2]   # slots 1,3,5,7,9,11,13,15,17
    even8 = frames[1::2]  # slots 2,4,6,8,10,12,14,16
    ref_odd = odd9.mean(axis=0)
    var_ref_odd_map = odd9.var(axis=0, ddof=1) / len(odd9)
    var_ref_odd_mean = float(var_ref_odd_map.mean())
    ref17_rec, ref17_defs, ref17_info = reconstruct_and_detect({"1kv": frames})
    print(f"  17-frame reference: lattice={ref17_info.get('lat', [])}, defs={ref17_defs} (max_z={ref17_info.get('max_z', float('nan')):.2f})")

    # Simulated realistic 64-frame noisy CD-SEM reference (matching exact scanline PSD)
    diff_real = (frames[0] - frames[1]) / np.sqrt(2.0)
    psd_1d = np.mean(np.abs(np.fft.rfft(diff_real, axis=1)) ** 2, axis=0)
    amp_1d = np.sqrt(psd_1d / np.mean(psd_1d))
    rng64 = np.random.default_rng(64)
    ref64 = np.mean([
        np.clip(
            ref17_rec + np.fft.irfft(np.fft.rfft(rng64.normal(0, 0.41, ref17_rec.shape), axis=1) * amp_1d[None, :], n=ref17_rec.shape[1], axis=1),
            0.0,
            1.0,
        )
        for _ in range(64)
    ], axis=0)
    oracle64 = ssim_exact(ref17_rec, ref64)
    print(f"  Simulated 64-frame noisy SEM reference oracle SSIM ceiling = {oracle64:.4f}\n")

    print(f"  {'Run / 1kV Slots':18s} | {'AvgSSIM':>7s} | {'OurSSIM':>7s} | {'vsRef17':>7s} | {'vsRef64':>7s} | {'PSNR':>6s} | {'Time':>5s} | Defects")
    print("  " + "-" * 82)

    ks = [1, 2, 3, 4, 6, 8]
    avg_ssims, our_ssims, s64_list, recs = [], [], [], {}
    for k in ks:
        sub = even8[:k]
        slots = [2 * (i + 1) for i in range(k)]
        t0 = time.perf_counter()
        rec, defs, info = reconstruct_and_detect({"1kv": sub})
        dt = time.perf_counter() - t0
        avg = sub.mean(axis=0)
        s_avg = ssim_unbiased(avg, ref_odd, var_ref_odd_map)
        s_our = ssim_unbiased(rec, ref_odd, var_ref_odd_map)
        s_17 = ssim_exact(ref17_rec, rec)
        s_64 = ssim_exact(ref64, rec)
        mse_c = max(float(np.mean((rec - ref_odd) ** 2)) - var_ref_odd_mean, 1e-8)
        psnr = -10.0 * np.log10(mse_c)
        avg_ssims.append(s_avg)
        our_ssims.append(s_our)
        s64_list.append(s_64)
        recs[k] = (avg, rec, defs, s_avg, s_our, s_64, psnr)
        slot_str = f"{slots[0]}..{slots[-1]}" if len(slots) > 3 else ",".join(map(str, slots))
        print(f"  k={k} [{slot_str:10s}] | {s_avg:7.4f} | {s_our:7.4f} | {s_17:7.4f} | {s_64:7.4f} | {psnr:6.2f} | {dt:4.2f}s | {defs} (z={info.get('max_z', float('nan')):.2f})")

    # Disjoint subset consistency checks
    r_a3, d_a3, _ = reconstruct_and_detect({"1kv": frames[[0, 2, 4]]})
    r_b3, d_b3, _ = reconstruct_and_detect({"1kv": frames[[1, 3, 5]]})
    r_a4, d_a4, _ = reconstruct_and_detect({"1kv": frames[[0, 2, 4, 6]]})
    r_b4, d_b4, _ = reconstruct_and_detect({"1kv": frames[[1, 3, 5, 7]]})
    print(f"\n  Disjoint 3-frame {{1,3,5}} vs {{2,4,6}}: SSIM = {ssim_exact(r_a3, r_b3):.4f}, defs = {d_a3} vs {d_b3}")
    print(f"  Disjoint 4-frame {{1,3,5,7}} vs {{2,4,6,8}}: SSIM = {ssim_exact(r_a4, r_b4):.4f}, defs = {d_a4} vs {d_b4}")

    # Consecutive earliest-slot checks (exact upload candidates!)
    for slots in ([1], [1, 2], [1, 2, 3], [1, 2, 3, 4]):
        sub = frames[[s - 1 for s in slots]]
        _, defs, info = reconstruct_and_detect({"1kv": sub})
        print(f"  Upload candidate slots {str(slots):12s}: defs={defs} (max_z={info.get('max_z', float('nan')):.2f})")

    # Generate publication figures
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(15, 11))
    panels = [
        (f"Raw 1-Frame 1 kV (Slot 2) · Unbiased SSIM={recs[1][3]:.3f}", recs[1][0]),
        (f"Ours v8.0 · 4 Frames [2..8] · Unbiased SSIM={recs[4][4]:.3f}, PSNR={recs[4][6]:.2f} dB (vs 64-frame ref: {recs[4][5]:.3f})", recs[4][1]),
        (f"Ours v8.0 · 8 Frames [2..16] · Unbiased SSIM={recs[8][4]:.3f}, PSNR={recs[8][6]:.2f} dB (vs 64-frame ref: {recs[8][5]:.3f})", recs[8][1]),
        ("Disjoint 9-Frame Reference Average (Odd Slots 1,3,...,17)", ref_odd),
    ]
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray", vmin=0.08, vmax=0.88)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
    fig.suptitle("SPARE Pattern 2 v8.0 · Tobit-EM Adaptive AB-C-BM3D (Shared Scale [0.08, 0.88])", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = FIG_DIR / "fig1_pattern2_reconstruction.png"
    plt.savefig(p1, dpi=150)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    ax1.plot(ks, avg_ssims, "o--", color="#d95f02", lw=2.0, label="Simple Frame Average")
    ax1.plot(ks, our_ssims, "s-", color="#1b9e77", lw=2.4, label="Ours v8.0 (Unbiased vs Clean GT)")
    ax1.axhline(0.56, color="crimson", ls=":", lw=1.4, label="Qualifying SSIM (0.56)")
    ax1.set_xlabel("Number of 1 kV Acquired Frames")
    ax1.set_ylabel("Unbiased Image SSIM")
    ax1.set_title("Frame Count vs Unbiased Clean SSIM")
    ax1.set_xticks(ks)
    ax1.set_ylim(0.0, 0.95)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    avg64 = [ssim_exact(ref64, even8[:k].mean(axis=0)) for k in ks]
    ax2.plot(ks, avg64, "o--", color="#d95f02", lw=2.0, label="Simple Frame Average")
    ax2.plot(ks, s64_list, "s-", color="#2b8cbe", lw=2.4, label="Ours v8.0 (vs Noisy 64-Frame Ref)")
    ax2.axhline(oracle64, color="#1b9e77", ls="--", lw=1.3, label=f"64-Frame Oracle Ceiling ({oracle64:.3f})")
    ax2.axhline(0.56, color="crimson", ls=":", lw=1.4, label="Qualifying SSIM (0.56)")
    ax2.set_xlabel("Number of 1 kV Acquired Frames")
    ax2.set_ylabel("Exact SSIM vs 64-Frame Noisy Reference")
    ax2.set_title("Comparison Against Realistic 64-Frame SEM Reference")
    ax2.set_xticks(ks)
    ax2.set_ylim(0.0, 0.72)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("SPARE Pattern 2 · Acquisition Efficiency Tradeoff (1–8 Frames at 1 kV)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p2 = FIG_DIR / "fig2_pattern2_tradeoff.png"
    plt.savefig(p2, dpi=150)
    plt.close(fig)
    print(f"  Saved {p1} and {p2}")
    return frames, ref17_rec


def run_synthetic_stress_suite(frames: np.ndarray, gt_base: np.ndarray):
    print("\n" + "=" * 84)
    print("2. DIVERSE SYNTHETIC PATTERN 2 STRESS SUITE (30 fields/k: 6 clean + 24 diverse defects & drift)")
    print("=" * 84)
    h, w = gt_base.shape
    diff_real = (frames[0] - frames[1]) / np.sqrt(2.0)
    psd_1d = np.mean(np.abs(np.fft.rfft(diff_real, axis=1)) ** 2, axis=0)
    amp_1d = np.sqrt(psd_1d / np.mean(psd_1d))

    def sim_stack(clean_img: np.ndarray, n_frames: int, rng: np.random.Generator, drifted: bool = False) -> np.ndarray:
        out = []
        for f_i in range(n_frames):
            base = ndi_shift(clean_img, (rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)), order=3, mode="nearest") if (drifted and f_i > 0) else clean_img
            wn = rng.normal(0.0, 0.41, size=(h, w))
            cn = np.fft.irfft(np.fft.rfft(wn, axis=1) * amp_1d[None, :], n=w, axis=1)
            f = np.round(np.clip(base + cn, 0.0, 1.0) * 123.0) / 123.0
            out.append(f.astype(np.float32))
        return np.stack(out, axis=0)

    for k in (1, 2, 3, 4):
        rng = np.random.default_rng(3000 + k)
        tp_t = fp_t = fn_t = clean_fp = 0
        ssims, def_ssims, errs = [], [], []
        by_type: dict[str, list[int]] = {}
        for idx in range(30):
            gt = gt_base.astype(np.float64).copy()
            gts = []
            yy, xx = np.mgrid[:h, :w]
            is_drifted = (idx >= 26) and (k > 1)
            if idx < 6: dtype = "clean"; n_def = 0
            elif idx < 11: dtype = "small"; n_def = 1
            elif idx < 17: dtype = "medium"; n_def = 1
            elif idx < 22: dtype = "large"; n_def = 1
            elif idx < 26: dtype = "elongated"; n_def = 1
            else: dtype = "multi"; n_def = 2

            for d_i in range(n_def):
                for _ in range(50):
                    cx, cy = float(rng.uniform(22, w - 22)), float(rng.uniform(16, h - 16))
                    if all(np.hypot(cx - gx, cy - gy) > 35.0 for gx, gy in gts):
                        break
                val = float(gt[int(cy), int(cx)])
                sign = 1.0 if val < 0.42 else (-1.0 if val > 0.52 else (1.0 if (idx + d_i) % 2 == 0 else -1.0))
                if dtype == "small":
                    amp = sign * float(rng.uniform(0.42, 0.55)); sx, sy = float(rng.uniform(2.8, 3.8)), float(rng.uniform(2.8, 3.8))
                elif dtype == "medium":
                    amp = sign * float(rng.uniform(0.38, 0.55)); sx, sy = float(rng.uniform(4.0, 5.8)), float(rng.uniform(4.0, 5.8))
                elif dtype == "large":
                    amp = sign * float(rng.uniform(0.38, 0.52)); sx, sy = float(rng.uniform(6.2, 8.2)), float(rng.uniform(6.2, 8.2))
                elif dtype == "elongated":
                    amp = sign * float(rng.uniform(0.40, 0.55))
                    if idx % 2 == 0: sx, sy = float(rng.uniform(2.6, 3.5)), float(rng.uniform(6.0, 8.0))
                    else: sx, sy = float(rng.uniform(6.0, 8.0)), float(rng.uniform(2.6, 3.5))
                else:
                    amp = sign * float(rng.uniform(0.40, 0.55)); sx, sy = float(rng.uniform(3.8, 6.0)), float(rng.uniform(3.8, 6.0))
                gt = np.clip(gt + amp * np.exp(-(((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2))), 0.0, 1.0)
                gts.append([cx, cy])

            st = sim_stack(gt, k, rng, drifted=is_drifted)
            rec, preds, _ = reconstruct_and_detect({"1kv": st})
            ssims.append(ssim_exact(gt, rec))
            for cx, cy in gts:
                y0, y1 = max(0, int(cy) - 16), min(h, int(cy) + 16)
                x0, x1 = max(0, int(cx) - 16), min(w, int(cx) + 16)
                def_ssims.append(ssim_exact(gt[y0:y1, x0:x1], rec[y0:y1, x0:x1]))
            tp, fp, fn, e_list = match_defects(preds, gts, tol=8.0)
            tp_t += tp; fp_t += fp; fn_t += fn
            errs.extend(e_list)
            if dtype == "clean":
                clean_fp += fp
            cur = by_type.setdefault(dtype, [0, 0])
            cur[0] += tp; cur[1] += fn
        f1 = (2 * tp_t) / max(2 * tp_t + fp_t + fn_t, 1)
        merr = float(np.mean(errs)) if errs else float("nan")
        rec_str = " ".join(f"{t}:{v[0]}/{v[0]+v[1]}" for t, v in by_type.items() if t != "clean")
        print(
            f"  1kV x{k}: SSIM={np.mean(ssims):.4f} (min={np.min(ssims):.4f}) | DefBox={np.mean(def_ssims):.4f} | "
            f"F1={f1:.4f} (TP={tp_t:2d}, FP={fp_t:2d}, FN={fn_t:2d}, cleanFP={clean_fp}, err={merr:.2f}px)"
        )
        print(f"          recall: {rec_str}")


def run_cli_smoke_test(data_dir: Path):
    print("\n" + "=" * 84)
    print("3. WORKER CLI & SUBMISSION ZIP SMOKE TEST")
    print("=" * 84)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        fdir = tmp_p / "frames" / "1kv"
        fdir.mkdir(parents=True)
        stack = np.stack([
            np.load(data_dir / "frames" / "1kv" / f"{i:02d}.npy", allow_pickle=False)
            for i in (1, 2, 3, 4)
        ], axis=0).astype(np.float32)
        np.save(fdir / "textured-public.npy", stack, allow_pickle=False)
        manifest = {
            "cases": {"textured-public": [int(stack.shape[1]), int(stack.shape[2])]},
            "settings": {"1kv": {"max_frames": 17}},
            "max_total_frames": 8,
            "frame_ids": {"1kv": [1, 2, 3, 4]},
        }
        in_json = tmp_p / "inputs.json"
        in_json.write_text(json.dumps(manifest), encoding="utf-8")
        out_zip = tmp_p / "prediction.zip"
        run_cli(in_json, out_zip)
        with ZipFile(out_zip, "r") as zf:
            names = zf.namelist()
            sub = json.loads(zf.read("submission.json").decode("utf-8"))
            img = np.load(BytesIO(zf.read("images/textured-public.npy")), allow_pickle=False)
        print(f"  ZIP entries: {names}")
        print(f"  submission.json: {sub}")
        print(f"  image shape={img.shape}, dtype={img.dtype}, range=[{img.min():.4f}, {img.max():.4f}]")
        assert img.shape == (216, 720) and img.dtype == np.float32
        assert sub["frames_by_setting"] == {"1kv": 4}
        print("  CLI smoke test PASSED!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_DIR.parent / "spare-pattern-2-frames",
        help="Path to extracted Pattern 2 public frames directory.",
    )
    args = parser.parse_args()
    frames, gt_base = run_real_pattern2(args.data_dir)
    run_synthetic_stress_suite(frames, gt_base)
    run_cli_smoke_test(args.data_dir)


if __name__ == "__main__":
    main()
