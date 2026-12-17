"""Local evaluation server for the Low-Dose SEM Evaluator.

Serves evaluator/ static files and exposes:
  GET  /api/health    -> {"ok": true, "engine": "Live Python run.py"}
  POST /api/evaluate  -> Runs pattern1/run.py or pattern2/run.py on any
                         custom frame selection or synthetic defect injection.

Usage:
  python3 evaluator/server.py --port 8765
"""
from __future__ import annotations

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from build_data import evaluate_selection, load_all_frames, load_module, resolve_solver

FRAMES_CACHE = load_all_frames()
_P2_CLEAN17_CACHE: np.ndarray | None = None


def get_p2_clean17(p2_mod) -> np.ndarray:
    global _P2_CLEAN17_CACHE
    if _P2_CLEAN17_CACHE is None:
        _, gt17_lin, _, _, _, _, _ = p2_mod.reconstruct_v7(FRAMES_CACHE["p2_1k"])
        _P2_CLEAN17_CACHE = np.clip(gt17_lin, 0.0, 1.0).astype(np.float32)
    return _P2_CLEAN17_CACHE


class EvaluatorHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(EVAL_DIR), **kwargs)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if urlparse(self.path).path == "/api/health":
            self._send_json({"ok": True, "engine": "Live Python run.py"})
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/evaluate":
            self._send_json({"error": "Not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            pattern = body.get("pattern", "p2")
            slots_500v = sorted({int(x) for x in body.get("slots_500v", [])})
            slots_1kv = sorted({int(x) for x in body.get("slots_1kv", [])})
            mode = body.get("mode", "real")
            custom_defects = body.get("custom_defects", None)

            if pattern == "p1" and (len(slots_500v) + len(slots_1kv) > 8):
                raise ValueError("Select at most 8 total frames.")
            if pattern == "p2" and mode == "real" and len(slots_1kv) > 8:
                raise ValueError("Select at most 8 total frames.")

            p1_mod = load_module("p1_run_live", resolve_solver("p1"))
            p2_mod = load_module("p2_run_live", resolve_solver("p2"))
            clean17 = get_p2_clean17(p2_mod) if pattern == "p2" else None
            res = evaluate_selection(
                pattern,
                slots_500v,
                slots_1kv,
                FRAMES_CACHE,
                p1_mod,
                p2_mod,
                mode=mode,
                custom_defects=custom_defects,
                p2_clean17_cache=clean17,
            )
            if mode == "synth_custom":
                res["preset_id"] = "live_custom_defects"
                res["preset_name"] = f"Custom Injected ({len(custom_defects or [])} defects · {res['total_frames']}f)"
            else:
                res["preset_id"] = "live_custom"
                res["preset_name"] = f"Custom Selection ({res['total_frames']} frames)"
            self._send_json(res)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def log_message(self, fmt, *args):
        sys.stderr.write("[evaluator] " + (fmt % args) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), EvaluatorHandler)
    print(f"Low-Dose SEM Evaluator running at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
