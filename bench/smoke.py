"""smoke.py - 2-minute end-to-end smoke test of the UGen300 (AMELIORATIONS §0).

1) preflight (powercfg, service, device, lock)        2) vision: yolox_tiny, 20 frames
3) LLM: Qwen2.5-1.5B, one short prompt (TTFT, tok/s)  4) STT: Whisper-Tiny on en_5s.wav
Writes bench/results/smoke.json; exit code 0 = all OK.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    res = {"ok": True}
    pf = subprocess.run([sys.executable, str(ROOT / "bench" / "preflight.py"), "--json"], capture_output=True, text=True, timeout=60)
    try:
        res["preflight"] = json.loads(pf.stdout)["ok"]
    except Exception:  # noqa: BLE001
        res["preflight"] = False
    import bench.bench_common as bc
    from hailo_platform import FormatType
    from hailo_platform.genai import LLM, Speech2Text, Speech2TextTask
    vd = bc.get_vdevice()
    try:
        t = time.perf_counter()
        m = vd.create_infer_model(str(ROOT / "models" / "zoo_bench" / "yolox_tiny.hef"))
        m.input().set_format_type(FormatType.UINT8)
        for o in m.outputs:
            o.set_format_type(FormatType.FLOAT32)
        cm = m.configure()
        bc.keep(m, cm)
        b = cm.create_bindings()
        b.input().set_buffer(np.zeros(m.input().shape, np.uint8))
        for o in m.outputs:
            b.output(o.name).set_buffer(np.empty(o.shape, np.float32))
        lat = []
        for _ in range(20):
            t1 = time.perf_counter()
            cm.run([b], 10000)
            lat.append((time.perf_counter() - t1) * 1e3)
        res["vision_yolox_tiny_ms"] = round(float(np.median(lat)), 2)

        llm = LLM(vd, str(ROOT / "models" / "genai" / "Qwen2.5-1.5B-Instruct.hef"))
        bc.keep(llm)
        t1 = time.perf_counter()
        ttft, n = None, 0
        with llm.generate(prompt=[{"role": "user", "content": "Say hello in French in 5 words."}], max_generated_tokens=24, temperature=0.01) as g:
            for _ in g:
                ttft = ttft or time.perf_counter() - t1
                n += 1
        tot = time.perf_counter() - t1
        res["llm_ttft_s"] = round(ttft, 2)
        res["llm_tok_s"] = round((n - 1) / max(tot - ttft, 1e-3), 2)
        llm.release()

        stt = Speech2Text(vd, str(ROOT / "models" / "genai" / "Whisper-Tiny.hef"))
        bc.keep(stt)
        w = wave.open(str(ROOT / "bench" / "audio" / "en_5s.wav"), "rb")
        a = np.frombuffer(w.readframes(-1), np.int16).astype(np.float32) / 32768
        t1 = time.perf_counter()
        txt = stt.generate_all_text(audio_data=a.astype("<f4"), task=Speech2TextTask.TRANSCRIBE, language="en")
        res["stt_whisper_tiny_s"] = round(time.perf_counter() - t1, 2)
        res["stt_text"] = txt.strip()[:80]
        res["stt_ok"] = "fox" in txt.lower()
        res["total_s"] = round(time.perf_counter() - t, 1)
    except Exception as e:  # noqa: BLE001
        res["ok"] = False
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    res["ok"] = res["ok"] and res["preflight"] and res.get("stt_ok", False)
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
    (ROOT / "bench" / "results" / "smoke.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    bc.exit_now(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
