"""bench_vision_tasks.py - V1 metal validation: business-vision tasks through the real server.

Starts `ugen300 serve` (Llama resident), POSTs bench images to /v1/vision/infer for each
task, records the decoded results and writes bench/results/vision_tasks.json.
Usage: python bench/bench_vision_tasks.py [--port 8476] [--tasks detect,pose,face,segment,depth,restore,ocr,hand]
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


def b64_img(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8476)
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct")
    ap.add_argument("--save", default=str(RES / "vision_tasks.json"))
    a = ap.parse_args()

    from urllib.request import Request, urlopen

    zidane = ROOT / "bench" / "assets" / "zidane.jpg"
    invoice = ROOT / "bench" / "assets" / "vlm_real" / "images" / "invoice_2024_001.jpg"
    photo = ROOT / "bench" / "assets" / "vlm_real" / "images" / "photo_house.jpg"

    jobs = {
        "detect": (zidane, {"hef": "yolov8n"}),
        "pose": (zidane, {}),
        "face": (zidane, {"embed": True}),
        "segment": (photo, {}),
        "depth": (photo, {}),
        "restore": (photo, {"hef": "zero_dce"}),
        "restore_esrgan": (photo, {"hef": "real_esrgan_x2"}),
        "ocr_invoice": (invoice, {}),
        "hand": (photo, {}),
    }

    port = a.port
    cmd = [sys.executable, "-m", "ugen300.server",
           "--model", a.llm, "--host", "127.0.0.1", "--port", str(port)]
    print(f"[v1-metal] starting server", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    rows = {}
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
        for name, (img_path, extra) in jobs.items():
            task = "restore" if name.startswith("restore") else name.split("_")[0]
            body = json.dumps({"task": task, "image_b64": b64_img(img_path), **extra}).encode()
            req = Request(f"{base}/v1/vision/infer", data=body,
                          headers={"Content-Type": "application/json"}, method="POST")
            t = time.perf_counter()
            try:
                with urlopen(req, timeout=300) as r:
                    d = json.loads(r.read())
                dt = time.perf_counter() - t
                summary = {k: d.get(k) for k in
                           ("task", "hef", "detections", "persons", "faces", "classes",
                            "histogram", "depth_range", "output_hw", "text_regions", "text")}
                for k, v in list(summary.items()):
                    if isinstance(v, str) and len(v) > 220:
                        summary[k] = v[:220] + "…"
                # keep the PNG payloads out of the JSON (too big) but note their size
                for k in ("depth_png_b64", "mask_png_b64", "image_b64"):
                    if d.get(k):
                        summary[k + "_bytes"] = len(d[k]) * 3 // 4
                rows[name] = {"ok": True, "ms": round(dt * 1000), "result": summary}
                print(f"[v1-metal] {name}: {dt*1000:.0f} ms -> {json.dumps(summary, ensure_ascii=False)[:260]}", flush=True)
            except Exception as e:  # noqa: BLE001
                detail = ""
                if hasattr(e, "read"):
                    try:
                        detail = e.read().decode("utf-8", "replace")[:300]
                    except Exception:  # noqa: BLE001
                        pass
                rows[name] = {"ok": False, "error": f"{type(e).__name__}: {detail}"}
                print(f"[v1-metal] {name}: FAILED {detail}", flush=True)
        out = {"status": "ok" if all(r.get("ok") for r in rows.values()) else "partial",
               "llm_resident": a.llm, "hailo_rt": "5.5.0", "host": bc.host_info(),
               "images": {k: str(v[0]) for k, v in jobs.items()}, "tasks": rows}
        Path(a.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[v1-metal] saved {a.save}", flush=True)
    finally:
        # kill the whole tree: TerminateProcess only hits the server, leaving its NPU
        # worker + STT children alive with open VDevices (that wedges the module)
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
