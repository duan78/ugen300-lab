"""bench_thermal_endurance.py - 4.2 (REMAINING_WORKSTREAMS): 600 MHz mixed-load endurance.

The TI HD3SS3220 USB-C controller negotiates the NNC clock from the negotiated current
(900/1500/3000 mA -> 300/450/600 MHz; stock NNC = 600 MHz, see hailort55-genai facts). This
bench drives the REAL server for --minutes (default 12) with a MIXED load:
  - one thread hammering /v1/chat/completions (LLM, resident)
  - one thread hammering /v1/vision/infer task="upscale" (SPANF x4)
  - one thread hammering /v1/audio/transcriptions (npu-turbo-ct2 STT)
and samples every --sample-s: server /health (USB alive) + /v1/telemetry (clock, temp when
exposed), recording p50/p95 per modality, health failures and any latency drift over time
(throttling signature). A USB disconnect / server death = endurance FAILURE.

Usage: python bench/bench_thermal_endurance.py [--minutes 12] [--port 8478]
       [--save bench/results/thermal_endurance_600mhz.json]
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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

RES = ROOT / "bench" / "results"


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * (len(s) - 1)))], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=12.0)
    ap.add_argument("--port", type=int, default=8478)
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct")
    ap.add_argument("--stt-backend", default="npu-turbo-ct2")
    ap.add_argument("--sample-s", type=float, default=5.0)
    ap.add_argument("--save", default=str(RES / "thermal_endurance_600mhz.json"))
    a = ap.parse_args()

    import urllib.request

    from bench.bench_server_stt_npu_ct2 import multipart_wav

    base = f"http://127.0.0.1:{a.port}"
    llm = ROOT / "models" / "genai" / f"{a.llm}.hef"
    wav = bc.AUDIO / "en_30s.wav"
    img_b64 = base64.b64encode((ROOT / "bench" / "assets" / "zidane.jpg").read_bytes()).decode()
    audio_b64 = base64.b64encode(wav.read_bytes()).decode()

    cmd = [sys.executable, "-m", "ugen300.server",
           "--model", a.llm, "--host", "127.0.0.1", "--port", str(a.port),
           "--stt-backend", a.stt_backend]
    print(f"[endurance] starting server ({a.llm} + {a.stt_backend}), {a.minutes:.0f} min mixed load",
          flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stop = threading.Event()
    lat = {"chat": [], "upscale": [], "stt": []}
    errs = {"chat": 0, "upscale": 0, "stt": 0}
    samples: list[dict] = []

    def _post(path: str, body: bytes, ctype: str, timeout: int) -> bytes:
        req = urllib.request.Request(f"{base}{path}", data=body,
                                     headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    def chat_loop() -> None:
        body = json.dumps({"model": a.llm, "messages": [{"role": "user", "content": "List three Hailo-10H limits."}],
                           "max_tokens": 48, "temperature": 0.0}).encode()
        while not stop.is_set():
            t = time.perf_counter()
            try:
                _post("/v1/chat/completions", body, "application/json", 240)
                lat["chat"].append((time.perf_counter() - t) * 1000)
            except Exception:  # noqa: BLE001
                errs["chat"] += 1
                time.sleep(1)

    def vision_loop() -> None:
        body = json.dumps({"task": "upscale", "image_b64": img_b64, "out_format": "jpeg"}).encode()
        while not stop.is_set():
            t = time.perf_counter()
            try:
                _post("/v1/vision/infer", body, "application/json", 240)
                lat["upscale"].append((time.perf_counter() - t) * 1000)
            except Exception:  # noqa: BLE001
                errs["upscale"] += 1
                time.sleep(1)

    def stt_loop() -> None:
        while not stop.is_set():
            t = time.perf_counter()
            try:
                body, ctype = multipart_wav("endu", wav, "en")
                _post("/v1/audio/transcriptions", body, ctype, 300)
                lat["stt"].append((time.perf_counter() - t) * 1000)
            except Exception:  # noqa: BLE001
                errs["stt"] += 1
                time.sleep(1)

    try:
        t0 = time.perf_counter()
        while True:
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001
                if time.perf_counter() - t0 > 180:
                    raise RuntimeError("server did not come up in 180 s")
                time.sleep(2)
        print(f"[endurance] server up in {time.perf_counter()-t0:.0f}s — warming all modalities",
              flush=True)
        chat_loop_run = threading.Thread(target=chat_loop, daemon=True)
        vis_run = threading.Thread(target=vision_loop, daemon=True)
        stt_run = threading.Thread(target=stt_loop, daemon=True)
        for th in (chat_loop_run, vis_run, stt_run):
            th.start()
        time.sleep(60)  # 1 min warm-up before the endurance window starts

        t_start = time.perf_counter()
        t_end = t_start + a.minutes * 60.0
        health_fails = 0
        while time.perf_counter() < t_end:
            time.sleep(a.sample_s)
            s: dict = {"t_s": round(time.perf_counter() - t_start, 1)}
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
                    s["health"] = "ok"
            except Exception:  # noqa: BLE001
                s["health"] = "FAIL"
                health_fails += 1
            try:
                with urllib.request.urlopen(f"{base}/v1/telemetry", timeout=15) as r:
                    tel = json.loads(r.read())
                    td = tel.get("telemetry") or {}
                    s["clock_mhz"] = td.get("nnc_mhz")
                    s["temp_max_c"] = td.get("temp_max_c")
                    s["nnc_util_pct"] = td.get("nnc_util_pct")
                    s["active"] = tel.get("active_model")
            except Exception as e:  # noqa: BLE001
                s["telemetry_err"] = type(e).__name__
            s["lat"] = {k: {"n": len(v), "p50_ms": pct(v, 0.5), "p95_ms": pct(v, 0.95),
                            "err": errs[k]} for k, v in lat.items()}
            samples.append(s)
            print(f"[endurance] t={s['t_s']:>5}s health={s['health']} clock={s.get('clock_mhz')}MHz "
                  f"temp={s.get('temp_max_c')}C chat_p95={s['lat']['chat']['p95_ms']}ms "
                  f"up_p95={s['lat']['upscale']['p95_ms']}ms "
                  f"stt_p95={s['lat']['stt']['p95_ms']}ms errs={errs}", flush=True)

        stop.set()
        time.sleep(2)
        dur = time.perf_counter() - t_start
        out = {
            "status": "ok" if health_fails == 0 and all(errs[k] == 0 for k in errs) else "degraded",
            "minutes": a.minutes, "effective_s": round(dur, 1),
            "llm": a.llm, "stt_backend": a.stt_backend, "clock_expected_mhz": 600,
            "health_fails": health_fails, "errors": errs,
            "summary": {k: {"n": len(v), "p50_ms": pct(v, 0.5), "p95_ms": pct(v, 0.95),
                            "max_ms": pct(v, 1.0)} for k, v in lat.items()},
            "first_min_vs_last_min_p95": {
                k: {  # drift check: first 60 s of samples vs the last 60 s
                    "first": next((s["lat"][k]["p95_ms"] for s in samples if s["t_s"] <= 60), None),
                    "last": next((s["lat"][k]["p95_ms"] for s in reversed(samples) if s["t_s"] >= dur - 60), None),
                } for k in lat},
            "samples": samples,
        }
        Path(a.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[endurance] saved {a.save} — status={out['status']} health_fails={health_fails} "
              f"errors={errs}", flush=True)
    finally:
        stop.set()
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
