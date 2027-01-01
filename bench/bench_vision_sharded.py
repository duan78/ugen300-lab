"""bench_vision_sharded.py - multi-process vision serving throughput (M3 follow-up, perf 2027-01-02).

Spawns K standalone vision shards (python -m ugen300.vision_shard), one client thread per
shard driving its own shard, and measures CUMULATIVE fps on detection (M3 measured 605 / 2x544
/ 4x420 fps per process with group_id=SHARED on Linux = 1681 fps cumulative at K=4).

Windows: shard #2 cannot open the device (HAILO_LIBUSB_FAILURE 98, rule 1) -> the bench
records it as unavailable and reports K=1 only. Run the full table on the Ubuntu box:
  python bench/bench_vision_sharded.py --shards 1,2,4 --requests 200 --group-id SHARED

Usage: python bench/bench_vision_sharded.py [--shards 1,2,4] [--requests 200]
Output: bench/results/vision_sharded.json
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RES = ROOT / "bench" / "results"

IMAGE = ROOT / "bench" / "assets" / "zidane.jpg"
BASE_PORT = 9521


def _b64_image() -> str:
    return base64.b64encode(IMAGE.read_bytes()).decode("ascii")


def _wait_health(url: str, deadline_s: float = 40.0) -> bool:
    deadline = time.time() + deadline_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    return False


def _drive(url: str, payload: dict, n_req: int, results: list) -> None:
    ok = 0
    t0 = time.perf_counter()
    for _ in range(n_req):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(f"{url}/infer", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            d = json.loads(r.read())
        if "error" not in d:
            ok += 1
    dt = time.perf_counter() - t0
    results.append({"url": url, "ok": ok, "wall_s": round(dt, 2), "fps": round(ok / dt, 1)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="1,2,4")
    ap.add_argument("--requests", type=int, default=200, help="requests PER shard per stage")
    ap.add_argument("--group-id", default=None, help="pass SHARED on the Ubuntu box")
    ap.add_argument("--task", default="detect")
    ap.add_argument("--hef", default="yolov8n")
    a = ap.parse_args()

    b64 = _b64_image()
    stages = []
    for k in [int(x) for x in a.shards.split(",")]:
        ports = [BASE_PORT + i for i in range(k)]
        urls = [f"http://127.0.0.1:{p}" for p in ports]
        env = dict(os.environ, MOCKUGEN="0", PYTHONPATH=str(ROOT))
        if a.group_id:
            env["UGEN_GROUP_ID"] = a.group_id
        procs = []
        healthy = []
        for p in ports:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-m", "ugen300.vision_shard", "--port", str(p),
                 *(["--group-id", a.group_id] if a.group_id else [])],
                cwd=str(ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            procs.append(proc)
            if _wait_health(urls[-1], deadline_s=40.0):
                healthy.append(urls[-1])
            else:
                proc.terminate()
                break  # rule 1: further shards cannot open the device on this host
        stage = {"k_requested": k, "k_serving": len(healthy), "per_shard": [], "status": None}
        if healthy:
            results = []
            threads = [threading.Thread(target=_drive, args=(u, {"task": a.task, "hef": a.hef,
                                                                "image_b64": b64, "score_thresh": 0.25},
                                                         a.requests, results))
                       for u in healthy]
            t0 = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            stage["wall_s"] = round(time.perf_counter() - t0, 2)
            stage["per_shard"] = results
            total_ok = sum(r["ok"] for r in results)
            stage["cumulative_fps"] = round(total_ok / stage["wall_s"], 1)
            stage["status"] = "ok"
        else:
            stage["status"] = "no shard could open the device"
        stages.append(stage)
        print(f"[vision-sharded] K={k}: {json.dumps({k2: stage.get(k2) for k2 in ('k_serving', 'cumulative_fps', 'status')})}",
              flush=True)
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                proc.kill()

    out = {
        "status": "ok",
        "host": sys.platform,
        "group_id": a.group_id or "default",
        "hef": a.hef,
        "requests_per_shard": a.requests,
        "stages": stages,
    }
    RES.mkdir(exist_ok=True)
    (RES / "vision_sharded.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
