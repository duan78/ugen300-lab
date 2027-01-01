"""bench_upscale_http.py - 3.4 (REMAINING_WORKSTREAMS): SPANF x4 end-to-end HTTP latency.

Starts the real server, POSTs an image to /v1/vision/infer task="upscale" for each
out_format (png | jpeg | webp) and measures the FULL pipeline per request:
  - e2e HTTP wall ms (multipart-free JSON base64 upload + JSON response download)
  - client-side b64-decode + cv2.imdecode ms (what a consumer pays to get pixels)
  - server-side stages from the response (prep_ms / infer_ms / encode_ms) + out_bytes
Saves bench/results/upscale_http.json. If png encode_ms or the base64 transfer dominates,
the doc's optimization (jpeg/webp) is validated by the same numbers.

Usage: python bench/bench_upscale_http.py [--port 8477] [--reps 6] [--formats png,jpeg,webp]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

RES = ROOT / "bench" / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8477)
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct")
    ap.add_argument("--image", default=str(ROOT / "bench" / "assets" / "zidane.jpg"))
    ap.add_argument("--formats", default="png,jpeg,webp")
    ap.add_argument("--reps", type=int, default=6, help="timed reps per format (after 1 warm)")
    ap.add_argument("--save", default=str(RES / "upscale_http.json"))
    a = ap.parse_args()

    import cv2
    import numpy as np
    from urllib.request import Request, urlopen

    img_path = Path(a.image)
    img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")

    port = a.port
    cmd = [sys.executable, "-m", "ugen300.server",
           "--model", a.llm, "--host", "127.0.0.1", "--port", str(port)]
    print(f"[upscale-http] starting server ({a.llm} resident)", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.perf_counter()
        while True:
            try:
                with urlopen(f"{base}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001
                if time.perf_counter() - t0 > 180:
                    raise RuntimeError("server did not come up in 180 s")
                time.sleep(2)
        print(f"[upscale-http] server up in {time.perf_counter()-t0:.0f}s", flush=True)

        rows = []
        first = True
        for fmt in [f.strip() for f in a.formats.split(",") if f.strip()]:
            reps = []
            for i in range(a.reps + 1):  # +1 warm rep (engine load on the very first)
                body = json.dumps({"task": "upscale", "image_b64": img_b64,
                                   "out_format": fmt}).encode()
                req = Request(f"{base}/v1/vision/infer", data=body,
                              headers={"Content-Type": "application/json"}, method="POST")
                t = time.perf_counter()
                with urlopen(req, timeout=300) as r:
                    raw = r.read()
                e2e_ms = (time.perf_counter() - t) * 1000.0
                d = json.loads(raw)
                t1 = time.perf_counter()
                pixels = cv2.imdecode(
                    np.frombuffer(base64.b64decode(d.get("image_b64") or ""), np.uint8),
                    cv2.IMREAD_COLOR)
                client_decode_ms = (time.perf_counter() - t1) * 1000.0
                rep = {"fmt": fmt, "rep": i, "e2e_ms": round(e2e_ms, 1),
                       "resp_kb": round(len(raw) / 1024, 1),
                       "client_decode_ms": round(client_decode_ms, 1),
                       "server_stages": d.get("stages"),
                       "out_hw": d.get("output_hw"),
                       "pixels_ok": pixels is not None and pixels.size > 0}
                if i > 0:
                    reps.append(rep)
                if first:
                    print(f"[upscale-http] warm (engine load): {rep}", flush=True)
                    first = False
            mean = lambda k: round(sum(r[k] for r in reps) / len(reps), 1)  # noqa: E731
            row = {"out_format": fmt, "reps": len(reps),
                   "e2e_ms_mean": mean("e2e_ms"),
                   "resp_kb_mean": mean("resp_kb"),
                   "client_decode_ms_mean": mean("client_decode_ms"),
                   "server": reps[-1]["server_stages"],
                   "out_hw": reps[-1]["out_hw"]}
            rows.append(row)
            print(f"[upscale-http] {json.dumps(row, ensure_ascii=False)}", flush=True)

        png = next((r for r in rows if r["out_format"] == "png"), None)
        best = min(rows, key=lambda r: r["e2e_ms_mean"])
        out = {
            "status": "ok", "model": "spanf_x4 (task=upscale)", "llm_resident": a.llm,
            "image": str(img_path), "hailo_rt": "5.5.0", "host": bc.host_info(),
            "rows": rows,
            "verdict": {
                "fastest_format": best["out_format"],
                "fastest_e2e_ms": best["e2e_ms_mean"],
                "png_encode_ms": (png or {}).get("server", {}).get("encode_ms"),
                "png_resp_kb": (png or {}).get("resp_kb_mean"),
                "note": "server stages: prep_ms (letterbox), infer_ms (NPU), encode_ms "
                        "(PNG/JPEG/WebP of the 2048x2048 frame); e2e adds JSON base64 transfer",
            },
        }
        Path(a.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[upscale-http] saved {a.save}", flush=True)
    finally:
        # kill the whole tree: leaves no NPU worker with an open VDevice behind
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=30)
        else:
            # Linux port of `taskkill /T /F` (2027-01-01): SIGKILL direct children
            # (NPU worker / STT process — the VDevice holders), then the server.
            subprocess.run(["pkill", "-9", "-P", str(proc.pid)],
                           capture_output=True, timeout=30)
            subprocess.run(["kill", "-9", str(proc.pid)],
                           capture_output=True, timeout=30)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    bc.exit_now()


if __name__ == "__main__":
    main()
