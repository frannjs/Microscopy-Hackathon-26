"""Unified SPARE entrypoint routing to Pattern 1 or Pattern 2 solver."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def detect_pattern(manifest: dict) -> int:
    settings = set(manifest.get("settings", {}).keys()) | set(manifest.get("frame_ids", {}).keys())
    shapes = list(manifest.get("cases", {}).values())
    if "500v" in settings:
        return 1
    if shapes and all(max(s) >= 256 for s in shapes):
        return 2
    return 1


def prepare_worker_inputs(inputs_path: Path, manifest: dict, pattern: int, tmp_dir: Path) -> Path:
    """Slice public multi-frame downloads (01.npy.. or field.npy) to our declared single-frame slot."""
    declared = {"500v": [1]} if pattern == 1 else {"1kv": [2]}
    out_manifest = {
        "cases": manifest["cases"],
        "frame_ids": declared,
    }
    for setting, slots in declared.items():
        dst_dir = tmp_dir / "frames" / setting
        dst_dir.mkdir(parents=True, exist_ok=True)
        for field in manifest["cases"]:
            src_field = inputs_path.parent / "frames" / setting / f"{field}.npy"
            if src_field.exists():
                stack = np.load(src_field, allow_pickle=False)
                if stack.ndim == 2:
                    stack = stack[None, ...]
                selected = stack[[s - 1 for s in slots]]
            else:
                frames = [
                    np.load(inputs_path.parent / "frames" / setting / f"{s:02d}.npy", allow_pickle=False)
                    for s in slots
                ]
                selected = np.stack(frames, axis=0)
            np.save(dst_dir / f"{field}.npy", selected, allow_pickle=False)
    out_path = tmp_dir / "inputs.json"
    out_path.write_text(json.dumps(out_manifest), encoding="utf-8")
    return out_path


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Path to SPARE inputs.json")
    parser.add_argument("--output", type=Path, required=True, help="Output prediction ZIP path")
    parser.add_argument("--pattern", type=int, choices=[1, 2], default=None, help="Explicitly select Pattern 1 or 2")
    args, extra = parser.parse_known_args()

    root = Path(__file__).resolve().parent
    manifest = json.loads(args.inputs.read_text(encoding="utf-8"))
    pattern = args.pattern if args.pattern is not None else detect_pattern(manifest)
    target = root / f"pattern{pattern}" / "run.py"

    if "frame_ids" in manifest:
        cmd = [sys.executable, str(target), "--inputs", str(args.inputs), "--output", str(args.output), *extra]
        subprocess.run(cmd, check=True)
    else:
        with tempfile.TemporaryDirectory(prefix="spare_run_") as td:
            worker_inputs = prepare_worker_inputs(args.inputs, manifest, pattern, Path(td))
            cmd = [sys.executable, str(target), "--inputs", str(worker_inputs), "--output", str(args.output), *extra]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
