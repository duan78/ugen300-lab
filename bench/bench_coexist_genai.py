"""bench_coexist_genai.py - GenAI LLM + custom STT HEF + vision HEF concurrently on one VDevice.

Solo references (measured): Llama3.2-1B ~10.2 tok/s ; yolov8s ~53 img/s sync ;
wtsm_enc_b00_05 ~59 ms/win. This bench runs all three in threads for N seconds and
reports each one's throughput vs solo.

Usage: python bench/bench_coexist_genai.py [--seconds 30]
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def llm_loop(llm, seconds, out):
    prompt = [{"role": "user", "content": "List 10 French cities. One per line."}]
    toks, t_end = 0, time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        with llm.generate(prompt=prompt, max_generated_tokens=32) as g:
            for _ in g:
                toks += 1
    out["llm_tok_s"] = toks / seconds


def make_infer_loop(im, force_float=False):
    inp = im.input()
    shape = tuple(int(d) for d in inp.shape)
    cfg = im.configure()
    from hailo_platform import FormatType
    dt = np.float32 if force_float else (np.uint8 if inp.format.type == FormatType.UINT8 else np.float32)
    x = np.ascontiguousarray(np.zeros(shape, dtype=dt))
    out_shape = tuple(int(d) for d in im.output().shape)

    def loop(seconds, out, key):
        n, t_end = 0, time.perf_counter() + seconds
        while time.perf_counter() < t_end:
            b = cfg.create_bindings()
            b.input().set_buffer(x)
            b.output().set_buffer(np.zeros(out_shape, dtype=np.float32))
            cfg.run([b], 10000)
            n += 1
        out[key] = n / seconds if key == "vision_img_s" else 1000 * seconds / n
    return loop


def vision_loop(cfg_pack, seconds, out):
    cfg_pack[0](seconds, out, "vision_img_s")


def stt_loop(hef, seconds, out):
    import bench_common as bc
    vd = bc.get_vdevice()
    im = vd.create_infer_model(str(hef))
    inp = im.input()
    shape = tuple(int(d) for d in inp.shape)  # [1, 500, 768]
    cfg = im.configure()
    x = np.ascontiguousarray(np.zeros(shape, dtype=np.float32))  # [500, 768] float32
    out_shape = tuple(int(d) for d in im.output().shape)
    n, t_end = 0, time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        b = cfg.create_bindings()
        b.input().set_buffer(x)
        b.output().set_buffer(np.zeros(out_shape, dtype=np.float32))
        cfg.run([b], 10000)
        n += 1
    out["stt_ms_per_win"] = 1000 * seconds / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--llm", default=str(ROOT / "models/genai/Llama3.2-1B-Instruct.hef"))
    ap.add_argument("--vision", default=str(ROOT / "models/vision/yolov8s.hef"))
    ap.add_argument("--stt", default=str(ROOT / "custom_models/_downloads/whisper_small_enc_chunks/b00_05/build/wtsm_enc_b00_05.hef"))
    ap.add_argument("--solo", action="store_true", help="run each model alone first")
    a = ap.parse_args()
    import bench_common as bc
    bc.acquire_device_lock()

    import bench_common as bc
    from hailo_platform.genai import LLM
    vd = bc.get_vdevice()
    # infer models FIRST (creating them after a genai LLM session fails on this device)
    s_pack = [make_infer_loop(vd.create_infer_model(str(Path(a.stt).resolve()).replace(chr(92), "/")), force_float=True)]
    v_pack = [make_infer_loop(vd.create_infer_model(str(Path(a.vision).resolve()).replace(chr(92), "/")))]
    llm = LLM(vd, str(Path(a.llm).resolve()))

    def run_threads():
        out = {}
        ths = [threading.Thread(target=llm_loop, args=(llm, a.seconds, out)),
               threading.Thread(target=vision_loop, args=(v_pack, a.seconds, out)),
               threading.Thread(target=stt_loop, args=(s_pack, a.seconds, out))]
        t0 = time.perf_counter()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        out["wall_s"] = round(time.perf_counter() - t0, 1)
        return out

    res = {}
    if a.solo:
        for name, pack in [("vision_solo", v_pack), ("stt_solo", s_pack)]:
            out = {}
            (llm_loop if name == "llm_solo" else (vision_loop if name == "vision_solo" else stt_loop))(
                llm if name == "llm_solo" else pack, a.seconds, out)
            res.update(out)
            print(f"[solo] {name}: {out}", flush=True)
    res["coexist"] = run_threads()
    print(f"[coexist] {res['coexist']}", flush=True)
    out = ROOT / "bench/results/coexist_genai_stt_vision.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
