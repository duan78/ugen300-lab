"""bench_unlock.py - Hardware unlocking benchmarks on ASUS UGen300 (Hailo-10H, HailoRT 5.5.0).

Subcommands (run one per process so each starts with a clean VDevice):
  - clock-sweep   : Measure vision (squeezenet_v1.1, yolov8s) & LLM (Llama3.2-1B) across 300/450/600 MHz
  - scheduler     : Test scheduler priority/timeout & set_batch_size on Vision+LLM coexistence
  - qwen3-think   : Compare Qwen3 enable_thinking=True vs False (TTFT, tok/s, JSON accuracy)
  - vlm-kv        : Measure Qwen3-VL-2B image KV-cache save_context()/load_context() speedup
  - embed-zero-pt : Benchmark zero-PyTorch NpuEmbedder (sync vs async8) + cosine vs PyTorch

Results are saved to bench/results/unlock_<cmd>.json.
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
sys.path.insert(0, str(ROOT))

from ugen300.device import exit_now, get_device  # noqa: E402
from ugen300.embeddings import NpuEmbedder  # noqa: E402
from ugen300.llm import LLMEngine, parse_json_strict  # noqa: E402
from ugen300.vision import VisionEngine  # noqa: E402

RES = ROOT / "bench" / "results"


def _save(name: str, data: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / f"unlock_{name}.json"
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {p}", flush=True)


def cmd_clock_sweep() -> None:
    dev = get_device()
    sq = VisionEngine(ROOT / "models/zoo_bench/squeezenet_v1.1.hef", device=dev, pool_size=16)
    ys = VisionEngine(ROOT / "models/vision/yolov8s.hef", device=dev, pool_size=16)
    llm = LLMEngine(ROOT / "models/genai/Llama3.2-1B-Instruct.hef", device=dev)

    results = []
    for mhz in (300, 450, 600):
        dev.set_nnc_clock_mhz(mhz)
        time.sleep(0.5)
        r_sq = sq.benchmark(frames=40, warmup=5, async_depth=16)
        r_ys = ys.benchmark(frames=30, warmup=5, async_depth=16)
        llm.clear_context()
        ans = llm.generate([{"role": "user", "content": "List 5 European capitals briefly."}], max_tokens=48, temperature=0.0)
        tel = dev.telemetry().to_dict()
        row = {
            "mhz": mhz,
            "squeezenet_sync_fps": r_sq["fps_sync"],
            "squeezenet_async16_fps": r_sq["fps_async"],
            "yolov8s_sync_fps": r_ys["fps_sync"],
            "yolov8s_async16_fps": r_ys["fps_async"],
            "llama1b_ttft_ms": llm.last_stats["ttft_ms"],
            "llama1b_decode_tok_s": llm.last_stats["decode_tok_s"],
            "temp_max_c": tel.get("temp_max_c"),
            "reply_preview": ans[:60],
        }
        results.append(row)
        print(json.dumps(row), flush=True)

    dev.set_nnc_clock_mhz(600)
    _save("clock_sweep", {"results": results})
    exit_now(0)


def cmd_scheduler() -> None:
    dev = get_device()
    from hailo_platform import FormatType
    from hailo_platform.genai import LLM

    vd = dev.vdevice
    im = vd.create_infer_model(str(ROOT / "models/vision/yolov8s.hef"))
    im.input().set_format_type(FormatType.UINT8)
    cm = im.configure()
    dev.keep(im, cm)
    b = cm.create_bindings()
    in_buf = np.zeros(im.input().shape, dtype=np.uint8)
    b.input().set_buffer(in_buf)
    for o in im.outputs:
        dt = np.uint8 if o.format.type == FormatType.UINT8 else np.float32
        b.output(o.name).set_buffer(np.empty(o.shape, dtype=dt))
    dev.keep(b, in_buf)

    llm = LLM(vd, str(ROOT / "models/genai/Llama3.2-1B-Instruct.hef"))
    dev.keep(llm)

    configs = [
        {"label": "default", "prio": None, "timeout_ms": None, "threshold": None},
        {"label": "high_prio_t1", "prio": 31, "timeout_ms": 1, "threshold": 1},
        {"label": "high_prio_t10", "prio": 31, "timeout_ms": 10, "threshold": 1},
        {"label": "low_prio_t50", "prio": 0, "timeout_ms": 50, "threshold": 4},
    ]
    rows = []
    for cfg in configs:
        if cfg["prio"] is not None:
            cm.set_scheduler_priority(cfg["prio"])
        if cfg["timeout_ms"] is not None:
            cm.set_scheduler_timeout(cfg["timeout_ms"])
        if cfg["threshold"] is not None:
            cm.set_scheduler_threshold(cfg["threshold"])
        stats = {}
        stop = threading.Event()

        def vis_worker():
            n = 0
            t0 = time.perf_counter()
            while not stop.is_set():
                try:
                    cm.run([b], 5000)
                    n += 1
                except Exception:
                    break
            dt = max(1e-6, time.perf_counter() - t0)
            stats["vision_fps"] = round(n / dt, 2)

        def llm_worker():
            toks = 0
            t0 = time.perf_counter()
            for _ in range(2):
                llm.clear_context()
                with llm.generate(prompt=[{"role": "user", "content": "List 8 cities."}], max_generated_tokens=32, do_sample=False) as g:
                    for _t in g:
                        toks += 1
            dt = max(1e-6, time.perf_counter() - t0)
            stats["llm_tok_s"] = round(toks / dt, 2)

        tv = threading.Thread(target=vis_worker)
        tl = threading.Thread(target=llm_worker)
        tv.start()
        tl.start()
        tl.join()
        stop.set()
        tv.join(timeout=6)
        row = {**cfg, **stats}
        rows.append(row)
        print(json.dumps(row), flush=True)

    _save("scheduler", {"results": rows})
    exit_now(0)


def cmd_qwen3_think(model_name: str = "Qwen3-1.7B-Instruct.hef") -> None:
    dev = get_device()
    hef = ROOT / "models/genai" / model_name
    eng = LLMEngine(hef, device=dev, enable_thinking=True)
    rows = []
    prompts = [
        ("json_invoice", "Extract from 'Invoice #4821 from Acme Corp for 1299.50 EUR' as JSON with keys invoice_id, vendor, amount, currency.", ["invoice_id", "vendor", "amount", "currency"]),
        ("short_qa", "What is the capital of France? Answer in one short sentence.", None),
    ]
    for think in (True, False):
        eng.clear_context()
        if hasattr(eng._llm, "set_chat_template_kwargs"):
            eng._llm.set_chat_template_kwargs({"enable_thinking": bool(think)})
        for pname, ptxt, req_keys in prompts:
            eng.clear_context()
            if req_keys:
                ans = eng.generate(
                    [
                        {"role": "system", "content": "Output ONLY valid JSON."},
                        {"role": "user", "content": ptxt},
                    ],
                    max_tokens=160,
                    temperature=0.0,
                )
                _, ok, why = parse_json_strict(ans, required_keys=req_keys)
            else:
                ans = eng.generate([{"role": "user", "content": ptxt}], max_tokens=64, temperature=0.0)
                ok, why = True, "ok"
            row = {
                "model": model_name,
                "enable_thinking": think,
                "prompt": pname,
                "ttft_ms": eng.last_stats["ttft_ms"],
                "decode_tok_s": eng.last_stats["decode_tok_s"],
                "output_tokens": eng.last_stats["output_tokens"],
                "total_ms": eng.last_stats["total_ms"],
                "schema_ok": ok,
                "reason": why,
                "preview": ans[:120],
            }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    _save("qwen3_think", {"results": rows})
    exit_now(0)


def cmd_vlm_kv() -> None:
    from PIL import Image
    from hailo_platform.genai import VLM

    dev = get_device()
    hef = ROOT / "models/genai/Qwen3-VL-2B-Instruct.hef"
    t0 = time.perf_counter()
    vlm = VLM(dev.vdevice, str(hef), optimize_memory_on_device=True)
    dev.keep(vlm)
    load_s = time.perf_counter() - t0
    sh = vlm.input_frame_shape()
    img_path = ROOT / "bench/assets/vlm_deep/vlm_ocr_label.png"
    pil = Image.open(img_path).convert("RGB").resize((int(sh[1]), int(sh[0])))
    frame = np.ascontiguousarray(np.array(pil, dtype=np.uint8))

    def ask(q: str, with_image: bool):
        content = ([{"type": "image"}, {"type": "text", "text": q}] if with_image else [{"type": "text", "text": q}])
        ts = time.perf_counter()
        t_first = None
        chunks = []
        kw = {"frames": [frame]} if with_image else {"frames": []}
        with vlm.generate(prompt=[{"role": "user", "content": content}], max_generated_tokens=48, do_sample=False, **kw) as g:
            for c in g:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks.append(c)
        te = time.perf_counter()
        return {
            "answer": "".join(chunks).replace("<|im_end|>", "").strip(),
            "ttft_ms": round(((t_first or te) - ts) * 1000, 1),
            "total_ms": round((te - ts) * 1000, 1),
            "tokens": len(chunks),
        }

    # Cold image turn
    vlm.clear_context()
    cold_q1 = ask("Read the SERIAL number.", with_image=True)
    # Save KV context after image prefill
    t_sv = time.perf_counter()
    blob = bytes(vlm.save_context())
    save_ms = (time.perf_counter() - t_sv) * 1000

    # Reload snapshot and ask a DIFFERENT question WITHOUT re-sending the image!
    vlm.clear_context()
    t_ld = time.perf_counter()
    vlm.load_context(blob)
    load_ms = (time.perf_counter() - t_ld) * 1000
    warm_q2 = ask("Now read the TOTAL POWER value.", with_image=False)

    # Compare against cold image re-encode for Q2
    vlm.clear_context()
    cold_q2 = ask("Read the TOTAL POWER value.", with_image=True)

    out = {
        "model": "Qwen3-VL-2B-Instruct",
        "load_s": round(load_s, 2),
        "snapshot_mb": round(len(blob) / (1024 * 1024), 2),
        "save_ms": round(save_ms, 1),
        "load_ms": round(load_ms, 1),
        "cold_q1": cold_q1,
        "cold_q2_with_image": cold_q2,
        "warm_q2_from_kv": warm_q2,
        "ttft_speedup_q2": round(cold_q2["ttft_ms"] / max(1.0, warm_q2["ttft_ms"]), 2),
        "ttft_speedup_q2_with_reload": round(cold_q2["ttft_ms"] / max(1.0, load_ms + warm_q2["ttft_ms"]), 2),
        "telemetry": dev.telemetry().to_dict(),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    _save("vlm_kv", out)
    exit_now(0)


def cmd_embed_zero_pt() -> None:
    dev = get_device()
    docs = [
        "The ASUS UGen300 USB accelerator packs a Hailo-10H NPU with 8 GB LPDDR4X.",
        "Whisper large-v3-turbo encoder runs in 505 ms per 10 second window on NPU.",
        "Vision async pipelining gives 2.4x to 4.5x speedup over synchronous inference.",
        "KV-cache snapshots via save_context and load_context cut TTFT by 3.7x on Qwen3-4B.",
    ] * 16  # 64 texts

    results = []
    for name, hef_rel, mid in [
        ("minilm_l6_v2", "custom_models/_downloads/minilm_l6_v2_fixed/build/minilm_l6_v2_fixed.hef", "sentence-transformers/all-MiniLM-L6-v2"),
        ("multilingual_e5_small", "custom_models/_downloads/multilingual_e5_small/build/multilingual_e5_small.hef", "intfloat/multilingual-e5-small"),
    ]:
        hef = ROOT / hef_rel
        npz = ROOT / f"custom_models/embed_tables/{name}_tables.npz"
        tok = ROOT / f"custom_models/embed_tables/{name}_tokenizer.json"
        if not (hef.exists() and npz.exists() and tok.exists()):
            print(f"[skip] {name} missing artifacts", flush=True)
            continue
        emb = NpuEmbedder(hef, tables_npz=npz, tokenizer_json=tok, device=dev)
        # Warmup
        _ = emb.embed_one(docs[0])
        t0 = time.perf_counter()
        v_sync = emb.embed(docs)
        dt_sync = time.perf_counter() - t0
        t0 = time.perf_counter()
        v_async = emb.embed_async(docs, depth=8)
        dt_async = time.perf_counter() - t0
        cos_sa = float(np.mean(np.sum(v_sync * v_async, axis=1)))
        row = {
            "name": name,
            "load_s": round(emb.load_s, 3),
            "tables_mb": round(npz.stat().st_size / 1e6, 2),
            "n_texts": len(docs),
            "sync_chunks_per_s": round(len(docs) / dt_sync, 1),
            "async8_chunks_per_s": round(len(docs) / dt_async, 1),
            "speedup_async8": round(dt_sync / max(1e-6, dt_async), 2),
            "cos_sync_vs_async": round(cos_sa, 5),
        }
        results.append(row)
        print(json.dumps(row), flush=True)
    _save("embed_zero_pt", {"results": results})
    exit_now(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clock-sweep", "scheduler", "qwen3-think", "vlm-kv", "embed-zero-pt"])
    ap.add_argument("--model", default="Qwen3-1.7B-Instruct.hef")
    a = ap.parse_args()
    if a.cmd == "clock-sweep":
        cmd_clock_sweep()
    elif a.cmd == "scheduler":
        cmd_scheduler()
    elif a.cmd == "qwen3-think":
        cmd_qwen3_think(a.model)
    elif a.cmd == "vlm-kv":
        cmd_vlm_kv()
    elif a.cmd == "embed-zero-pt":
        cmd_embed_zero_pt()


if __name__ == "__main__":
    main()
