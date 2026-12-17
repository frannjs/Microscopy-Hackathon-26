#!/usr/bin/env python3
"""Export evaluator/presentation.html to 16:9 vector PDF and 2x-retina PPTX."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BASE_URL = "http://127.0.0.1:8765/presentation.html"
NUM_SLIDES = 11

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
PDF_OUT = ASSETS / "AISCIA_Microscopy_Hackathon_2026.pdf"
PPTX_OUT = ASSETS / "AISCIA_Microscopy_Hackathon_2026.pptx"
WORKSPACE_PPTX = ROOT.parent.parent / "AISCIA_Microscopy_Hackathon_2026.pptx"


def export_pdf() -> None:
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--virtual-time-budget=4000",
        f"--print-to-pdf={PDF_OUT}",
        BASE_URL,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"PDF saved: {PDF_OUT} ({PDF_OUT.stat().st_size / 1024:.1f} KB)")


def export_pptx() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    with tempfile.TemporaryDirectory(prefix="sem_slides_") as tmpdir:
        tmp = Path(tmpdir)
        for i in range(1, NUM_SLIDES + 1):
            png_path = tmp / f"slide_{i:02d}.png"
            jpg_path = tmp / f"slide_{i:02d}.jpg"
            cmd = [
                CHROME,
                "--headless=new",
                "--disable-gpu",
                "--force-device-scale-factor=2",
                "--window-size=1280,720",
                "--hide-scrollbars",
                "--virtual-time-budget=3000",
                f"--screenshot={png_path}",
                f"{BASE_URL}?clean=1#{i}",
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            # Verify exact 2560x1440 (2x retina) and encode crisp lossless-look PNG (or high-Q PNG)
            img = Image.open(png_path).convert("RGB")
            if img.size != (2560, 1440):
                img = img.crop((0, 0, min(2560, img.width), min(1440, img.height)))
                img = img.resize((2560, 1440), Image.LANCZOS)
            # Save crisp PNG for slides with razor-sharp text & SEM pixels (lossless, ~200-350 KB/slide)
            img.save(png_path, format="PNG", optimize=True)

            slide = prs.slides.add_slide(blank_layout)
            slide.shapes.add_picture(
                str(png_path),
                Inches(0),
                Inches(0),
                width=prs.slide_width,
                height=prs.slide_height,
            )
            print(f"  Slide {i:02d}/{NUM_SLIDES} captured ({png_path.stat().st_size / 1024:.0f} KB)")

    prs.save(str(PPTX_OUT))
    print(f"PPTX saved: {PPTX_OUT} ({PPTX_OUT.stat().st_size / (1024 * 1024):.2f} MB)")

    if WORKSPACE_PPTX.parent.exists():
        shutil.copy2(PPTX_OUT, WORKSPACE_PPTX)
        print(f"Copied PPTX: {WORKSPACE_PPTX}")


if __name__ == "__main__":
    export_pdf()
    export_pptx()
