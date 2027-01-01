"""bench_server_stt_npu_ct2.py - S2 metal validation: the `npu-ct2` server backend end-to-end.

Spawns the real server (`ugen300 serve --stt-backend npu-ct2`, LLM resident), POSTs the six
reference clips to /v1/audio/transcriptions, computes WER vs the .txt references and the
end-to-end xRT, and writes bench/results/stt_server_npu_encoder.json.

The first request pays the worker spawn + HEF + torch load; timings are taken per request.
Usage: python bench/bench_server_stt_npu_ct2.py [--port 8475] [--clips en_30s,fr_30s,...]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

RES = ROOT / "bench" / "results"


def multipart_wav(boundary: str, wav: Path, language: str) -> tuple[bytes, str]:
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{wav.name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + wav.read_bytes() + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="language"\r\n\r\n{language}\r\n'
        f"--{boundary}--\r\n"
    ).encode()
    return body, f"multipart/form-data; boundary={boundary}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8475)
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct")
    ap.add_argument("--stt-backend", default="npu-ct2")
    ap.add_argument("--stt-model", default=None,
                    help="CT2 model dir (default: fw_small_ct2 for npu-ct2; server default "
                         "fw_turbo_ct2 for npu-turbo-ct2 when omitted)")
    ap.add_argument("--stt-pipeline", default=None, choices=["auto", "on", "off"],
                    help="2.2 adaptive routing override passed to the server (default: server auto)")
    ap.add_argument("--clips", default="en_5s,en_30s,en_60s,fr_5s,fr_30s,fr_60s")
    ap.add_argument("--save", default=str(RES / "stt_server_npu_encoder.json"))
    a = ap.parse_args()

    from urllib.request import Request, urlopen

    port = a.port
    # default CT2 dir per backend: turbo MUST NOT get fw_small_ct2 (768-dim decoder vs 1280-dim
    # turbo windows -> "Invalid input features shape"); omit the flag so the server picks
    # DEFAULT_TURBO_CT2 itself.
    stt_model = a.stt_model or ("" if a.stt_backend == "npu-turbo-ct2"
                                else str(ROOT / "custom_models" / "_downloads" / "fw_small_ct2"))
    cmd = [sys.executable, "-m", "ugen300.server",
           "--model", a.llm, "--host", "127.0.0.1", "--port", str(port),
           "--stt-backend", a.stt_backend]
    if stt_model:
        cmd += ["--stt-model", stt_model]
    if a.stt_pipeline:
        cmd += ["--stt-pipeline", a.stt_pipeline]
    print(f"[s2-metal] starting: {' '.join(cmd)}", flush=True)
    # Guard: if something already listens on the port, /health answers instantly and
    # the bench silently measures the WRONG (stale) server — observed 2027-01-01: a
    # leftover npu-ct2 server made the npu-turbo-ct2 run report small backends.
    import socket as _socket
    with _socket.socket() as _s:
        _s.settimeout(1)
        if _s.connect_ex(("127.0.0.1", int(port))) == 0:
            raise SystemExit(f"[s2-metal] port {port} already in use — stale server? "
                             "kill it first: ps aux | grep ugen300.server")
    err_log = open(ROOT / "bench" / "results" / "s2_server_stderr.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=err_log)
    base = f"http://127.0.0.1:{port}"
    try:
        # wait for /health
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
        print(f"[s2-metal] server up in {time.perf_counter()-t0:.0f}s", flush=True)

        rows = []
        for clip in [c.strip() for c in a.clips.split(",") if c.strip()]:
            wav = bc.AUDIO / f"{clip}.wav"
            ref = (bc.AUDIO / f"{clip}.txt").read_text(encoding="utf-8")
            lang = (bc.AUDIO / f"{clip}.lang").read_text().strip()
            body, ctype = multipart_wav(f"s2m{uuid.uuid4().hex}", wav, lang)
            t = time.perf_counter()
            req = Request(f"{base}/v1/audio/transcriptions", data=body,
                          headers={"Content-Type": ctype}, method="POST")
            try:
                with urlopen(req, timeout=600) as r:
                    d = json.loads(r.read())
            except Exception as e:  # noqa: BLE001
                detail = ""
                if hasattr(e, "read"):
                    try:
                        detail = e.read().decode("utf-8", "replace")[:500]
                    except Exception:  # noqa: BLE001
                        pass
                print(f"[s2-metal] {clip} FAILED: {type(e).__name__} {detail}", flush=True)
                raise
            dt = time.perf_counter() - t
            text = str(d.get("text", ""))
            extra = d.get("ugen300_stt", {}) or {}
            audio_s = wav.stat().st_size / (16000 * 2)
            row = {"clip": clip, "language": lang,
                   "wer_pct": round(100 * bc.wer(ref, text), 1),
                   "e2e_s": round(dt, 2), "x_rt": round(audio_s / max(dt, 1e-6), 2),
                   "server_x_rt": extra.get("x_rt"), "backend": extra.get("backend"),
                   "stages": extra.get("stages"), "windows": extra.get("windows"),
                   "text": text[:400]}
            rows.append(row)
            print(f"[s2-metal] {row}", flush=True)

        ok = [r for r in rows if r["wer_pct"] is not None]
        out = {
            "status": "ok", "model": f"stt via {a.stt_backend} server backend",
            "stt_backend": a.stt_backend,
            "llm_resident": a.llm, "hailo_rt": "5.5.0", "host": bc.host_info(),
            "mean_wer": round(sum(r["wer_pct"] for r in ok) / max(1, len(ok)), 2),
            "mean_x_rt": round(sum(r["x_rt"] for r in ok) / max(1, len(ok)), 2),
            "rows": rows,
            "note": "end-to-end through HTTP: multipart upload + NPU-worker encode + "
                    "STT-process CTranslate2 decode; x_rt here includes HTTP+IPC overhead",
        }
        Path(a.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[s2-metal] saved {a.save}", flush=True)
    finally:
        try:
            import urllib.request

            with urlopen(Request(f"{base}/v1/swap", data=b"{}", method="POST"), timeout=5) as _r:
                pass
        except Exception:  # noqa: BLE001
            pass
        # kill the whole tree: TerminateProcess only hits the server, leaving its NPU
        # worker + STT children alive with open VDevices (that wedges the module)
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=30)
        else:
            # Linux port of `taskkill /T /F` (2027-01-01): SIGKILL the direct
            # children (NPU worker + STT process — the VDevice holders) then the
            # server itself. Deeper descendants (resource_tracker daemons) hold no
            # VDevice and exit on pipe EOF.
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
