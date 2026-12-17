"""Local evaluation web server for the SPARE Microscopy Evaluator.

Serves evaluator/index.html, styles.css, app.js, assets/ and exposes:
  GET  /api/health       -> {"ok": true, "engine": "..."}
  GET  /api/leaderboard  -> Live scraped official AISCIA SPARE Pattern 1 & Pattern 2 leaderboards
  POST /api/evaluate     -> Runs real Pattern 1 or Pattern 2 run.py live on any
                            custom frame selection or injected synthetic defects!

Usage:
  python3 evaluator/server.py --port 8765
"""
from __future__ import annotations

import argparse
import html as html_lib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import parse_qs, urlparse
import urllib.request

import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from build_data import ROOT, evaluate_selection, load_all_frames, load_module, resolve_solver

FRAMES_CACHE = load_all_frames()
_P2_CLEAN17_CACHE: np.ndarray | None = None
_LB_CACHE: dict = {"ts": 0.0, "data": None}
LB_TTL_SECONDS = 30.0

LEADERBOARD_URLS = {
    "p1": "https://challenge.aiscia.com/microscopy-hackathon-2/",
    "p2": "https://challenge.aiscia.com/microscopy-hackathon-2/pattern-2/",
}


def get_p2_clean17(p2_mod) -> np.ndarray:
    global _P2_CLEAN17_CACHE
    if _P2_CLEAN17_CACHE is None:
        _, gt17_lin, _, _, _, _, _ = p2_mod.reconstruct_v7(FRAMES_CACHE["p2_1k"])
        _P2_CLEAN17_CACHE = np.clip(gt17_lin, 0.0, 1.0).astype(np.float32)
    return _P2_CLEAN17_CACHE


def _parse_spare_leaderboard(raw_html: str, url: str) -> dict:
    """Parse official AISCIA SPARE leaderboard HTML cleanly."""
    rows = []
    tbody_m = re.search(r"<tbody[^>]*>(.*?)</tbody>", raw_html, re.S | re.I)
    if tbody_m:
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", tbody_m.group(1), re.S | re.I):
            rank_m = re.search(r'class="rank"[^>]*>\s*(\d+)\s*<', tr, re.I)
            name_m = re.search(r"<strong>(.*?)</strong>", tr, re.S | re.I)
            sec_matches = re.findall(r'class="secondary"[^>]*>(.*?)</span>', tr, re.S | re.I)
            time_m = re.search(r"<time[^>]*>(.*?)</time>", tr, re.S | re.I)
            score_m = re.search(r'class="[^"]*points[^"]*"[^>]*>\s*([0-9.]+)\s*<', tr, re.I)
            if not (rank_m and name_m and score_m):
                continue
            name = html_lib.unescape(re.sub(r"<[^>]+>", "", name_m.group(1))).strip()
            handle = html_lib.unescape(sec_matches[0]).strip() if sec_matches else ""
            team = html_lib.unescape(sec_matches[1]).strip() if len(sec_matches) > 1 else ""
            submitted = html_lib.unescape(time_m.group(1)).strip() if time_m else ""
            score = float(score_m.group(1))
            is_us = ("francoistan" in name.lower()) or ("francoistan" in handle.lower())
            rows.append({
                "rank": int(rank_m.group(1)),
                "name": name,
                "handle": handle,
                "team": team,
                "submitted": submitted,
                "score": score,
                "is_us": is_us,
            })

    empty_m = re.search(r'<p class="empty"[^>]*>(.*?)</p>', raw_html, re.S | re.I)
    empty_msg = html_lib.unescape(re.sub(r"<[^>]+>", "", empty_m.group(1))).strip() if empty_m else ""
    return {
        "ok": True,
        "source_url": url,
        "count": len(rows),
        "rows": rows,
        "empty_message": empty_msg or ("Qualifying scores will appear here." if not rows else ""),
    }


def fetch_live_leaderboards(force: bool = False) -> dict:
    now = time.time()
    if not force and _LB_CACHE["data"] is not None and (now - _LB_CACHE["ts"]) < LB_TTL_SECONDS:
        return _LB_CACHE["data"]

    out = {
        "ok": True,
        "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(now)),
        "p1": None,
        "p2": None,
    }
    for key, url in LEADERBOARD_URLS.items():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SPARE-Evaluator/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw_html = resp.read().decode("utf-8", "replace")
            out[key] = _parse_spare_leaderboard(raw_html, url)
        except Exception as exc:
            out[key] = {
                "ok": False,
                "source_url": url,
                "count": 0,
                "rows": [],
                "empty_message": "",
                "error": str(exc),
            }

    out["ok"] = bool((out["p1"] and out["p1"]["ok"]) or (out["p2"] and out["p2"]["ok"]))
    _LB_CACHE["ts"] = now
    _LB_CACHE["data"] = out
    return out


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
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json({
                "ok": True,
                "engine": "Live Python run.py (P1 v3 + P2 v8)",
            })
            return
        if parsed.path == "/api/leaderboard":
            qs = parse_qs(parsed.query)
            force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
            self._send_json(fetch_live_leaderboards(force=force))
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
                raise ValueError("SPARE rule limit: select at most 8 total frames.")
            if pattern == "p2" and mode == "real" and len(slots_1kv) > 8:
                raise ValueError("SPARE rule limit: select at most 8 total frames.")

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
                res["preset_name"] = f"Live Injected Sandbox ({len(custom_defects or [])} defects · {res['total_frames']}f)"
            else:
                res["preset_id"] = "live_custom"
                res["preset_name"] = f"Live Custom Run ({res['total_frames']} frames)"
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
    print(f"SPARE Microscopy Evaluator running at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
