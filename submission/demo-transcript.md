# Team @francoistan Demo Transcript

**Video:** https://www.youtube.com/watch?v=LByx76paXo0 ([`demo.mp4`](demo.mp4), 2 min 21 s, 1920×1080)  
**Speakers:** Kunhe Zhong & Franco Stratta (TUM CIT)

---

## Introduction & Team (0:00 – 0:16)

**Kunhe Zhong:** Hello everyone, we are presenting Low-Dose SEM Reconstruction and Defect Detection for Microscopy Hackathon 2026. I'm Kunhe Zhong.

**Franco Stratta:** My name is Franco Stratta. I'm interested in geospatial AI and computer vision.

**Kunhe Zhong:** I'm interested in physics and statistical modeling.

**Franco Stratta:** And we are both students at the Technical University of Munich.

---

## Pattern 1: Problem, Solution & Result (0:17 – 1:03)

**Kunhe Zhong:** There are two patterns in this challenge. The first pattern is simpler, with three main challenges: first, the grating geometry is unknown; second, the shot noise is quite strong at this low voltage; and third, there is a concern about avoiding false alarms.

For each challenge, we have a targeted solution. First, we use Variable Projection harmonic MLE to analyze the periodic ripples directly from the scan. Second, we apply Group-SURE and Bayes MMSE to remove the noise while keeping sharp line edges. Third, we use an exact-variance matched filter to detect the true defect or impurity without flagging noise.

In the end, our result is very strong: our SSIM approaches 1 (`0.9998`), false alarms are `0` out of `1,000` on defect-free scans, and it runs very fast on CPU at around `60 ms`.

---

## Pattern 2: Problem, Solution & Result (1:04 – 1:52)

**Kunhe Zhong:** Pattern 2 is more complex. First, nearly 30% (`27.8%`) of the pixels are hard-clipped at 0 and 1. Second, due to the scan physics, the noise is strongly correlated horizontally, and charging causes brightness to drift across the image, which can trigger false alarms.

To address this, first we use a compact clipping-aware U-Net model running purely in NumPy. Second, we apply self-supervised non-local filtering (`CI-VMF` + `BM3D`), comparing matching clean twins within each frame to cancel streaks and charging. Third, we use a pre-whitened evidence gate that checks every candidate back against the original raw image to improve robustness.

Our result holds up well: single-scan SSIM approaches 1 (`0.9638` mean across all 17 real scans), it improves all 6 out-of-distribution stress-test layouts, and when we inject two synthetic impurities onto the real scan, it detects all of them with zero false alarms.

---

## Summary & Closing (1:53 – 2:21)

**Franco Stratta:** To wrap up, Pattern 1 takes around `60 ms` to run on CPU, while Pattern 2, because it is a hybrid approach combining deep learning and classical filtering, takes around `15 s`. Both achieved well over `90%` structural similarity from a single scan, so both approaches worked well.

Thank you a lot. Here are our LinkedIn profiles if you have any questions, along with our GitHub repository and live evaluator link.

**Kunhe Zhong:** Thank you.
