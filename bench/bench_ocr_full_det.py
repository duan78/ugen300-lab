"""bench_ocr_full_det.py - OCR detection mode A/B over real HTTP (perf 2027-01-02).

full : ONE detection pass at the native 544x960 canvas (paddle_ocr_v6_small_detection, zoo)
tiled: the V1 10-tile v5_mobile grid (ocr_det=tiled)
Same recognition engine (v5_mobile UINT8) on both sides.

Usage: python bench/bench_ocr_full_det.py [--port 8494] [--model Llama3.2-1B-Instruct]
Output: bench/results/ocr_full_det.json
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"

INVOICE = ROOT / "bench" / "assets" / "vlm_real" / "images" / "invoice_2024_001.jpg"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8494)
    ap.add_argument("--model", default="Llama3.2-1B-Instruct")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    log = ROOT / "_tmp" / "bench_ocr_full_det.log"
    log.parent.mkdir(exist_ok=True)
    # R3: -P + PYTHONPATH so the child never imports from the CWD
    import os
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen([sys.executable, "-P", "-m", "ugen300.server", "--model", a.model,
                                 "--port", str(a.port), "--stt-backend", "mock"],
                                cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            time.sleep(1)
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2)
                break
            except Exception:  # noqa: BLE001
                pass
        img_b64 = base64.b64encode(INVOICE.read_bytes()).decode()
        rows = []
        for mode in ("full", "tiled"):
            for rep in range(a.reps):
                body = json.dumps({"task": "ocr", "image_b64": img_b64, "ocr_det": mode}).encode()
                req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/vision/infer", data=body,
                                             headers={"Content-Type": "application/json"})
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.loads(r.read())
                rows.append({
                    "mode": mode, "rep": rep,
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                    "hef": d.get("hef"), "regions": len(d.get("text_regions", [])),
                })
                print(f"[ocr-ab] {rows[-1]}", flush=True)
        full_warm = [r["ms"] for r in rows if r["mode"] == "full"][1:] or [rows[0]["ms"]]
        tiled_warm = [r["ms"] for r in rows if r["mode"] == "tiled"][-1:]
        out = {
            "status": "ok",
            "hailo_rt": "5.5.0",
            "image": "invoice_2024_001.jpg",
            "rows": rows,
            "full_warm_ms": full_warm,
            "tiled_warm_ms": tiled_warm,
            "speedup_full_vs_tiled": round(tiled_warm[0] / min(full_warm), 2) if tiled_warm else None,
            "note": "full = paddle_ocr_v6_small_detection (zoo, 544x960 native canvas, one pass); "
                    "same v5_mobile UINT8 recognition engine on both sides; first full call pays "
                    "the engine loads and is excluded from the warm comparison",
        }
        RES.mkdir(exist_ok=True)
        (RES / "ocr_full_det.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps({k: out[k] for k in ("full_warm_ms", "tiled_warm_ms", "speedup_full_vs_tiled")},
                         indent=2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:  # noqa: BLE001
            proc.kill()


if __name__ == "__main__":
    main()
