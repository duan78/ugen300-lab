"""Test real 8 GB LPDDR4X coexistence limits on ASUS UGen300 across LLMs, VLMs, STT, and Vision."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS = {
    "Qwen3-4B": ("llm", ROOT / "models" / "genai" / "Qwen3-4B-Instruct-2507.hef"),
    "Qwen3-VL-4B": ("vlm", ROOT / "models" / "genai" / "Qwen3-VL-4B-Instruct.hef"),
    "Qwen3-VL-2B": ("vlm", ROOT / "models" / "genai" / "Qwen3-VL-2B-Instruct.hef"),
    "Gemma4-E2B": ("llm", ROOT / "models" / "genai" / "Gemma4-E2B-Instruct.hef"),
    "Qwen2.5-1.5B": ("llm", ROOT / "models" / "genai" / "Qwen2.5-1.5B-Instruct.hef"),
    "Whisper-Medium": ("stt", ROOT / "models" / "genai" / "Whisper-Medium.hef"),
    "Whisper-Small": ("stt", ROOT / "models" / "genai" / "Whisper-Small.hef"),
    "minilm_fixed": ("infer", ROOT / "custom_models" / "_downloads" / "minilm_l6_v2_fixed" / "build" / "minilm_l6_v2_fixed.hef"),
    "yolox_tiny": ("infer", ROOT / "models" / "zoo_bench" / "yolox_tiny.hef"),
    "tinyclip_img": ("infer", ROOT / "models" / "zoo_bench" / "tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder.hef"),
}

COMBOS = {
    "combo1_4B_LLM_STT_RAG_Vision": ["Qwen3-4B", "Whisper-Small", "minilm_fixed", "yolox_tiny"],
    "combo2_2B_VLM_1.5B_LLM_STT": ["Qwen3-VL-2B", "Qwen2.5-1.5B", "Whisper-Small"],
    "combo3_Gemma4_WhisperMed_TinyCLIP": ["Gemma4-E2B", "Whisper-Medium", "tinyclip_img"],
    "combo4_4B_VLM_plus_tiny_Infer": ["Qwen3-VL-4B", "yolox_tiny", "minilm_fixed"],
}


def run_combo_worker(names: list[str]) -> None:
    import numpy as np
    import bench.bench_common as bc
    from hailo_platform import FormatType
    from hailo_platform.genai import LLM, Speech2Text, VLM

    vd = bc.get_vdevice()
    bc.keep(vd)
    loaded = []
    report = {"combo": names, "steps": [], "all_ok": True, "total_hef_mb": 0.0}
    try:
        for nm in names:
            kind, path = MODELS[nm]
            sz = round(path.stat().st_size / 1e6, 2)
            t0 = time.perf_counter()
            try:
                if kind == "llm":
                    obj = LLM(vd, str(path))
                    bc.keep(obj)
                    with obj.generate(prompt=[{"role": "user", "content": "Reply OK"}], max_generated_tokens=8, temperature=0.01) as g:
                        ans = "".join(g).strip()
                    loaded.append((nm, "llm", obj))
                elif kind == "vlm":
                    obj = VLM(vd, str(path))
                    bc.keep(obj)
                    fr = np.zeros(obj.input_frame_shape(), dtype=np.uint8)
                    with obj.generate(prompt=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Reply OK"}]}], frames=[fr], max_generated_tokens=8, temperature=0.01) as g:
                        ans = "".join(g).strip()
                    loaded.append((nm, "vlm", obj))
                elif kind == "stt":
                    obj = Speech2Text(vd, str(path))
                    bc.keep(obj)
                    ans = "loaded"
                    loaded.append((nm, "stt", obj))
                else:
                    m = vd.create_infer_model(str(path))
                    for i in m.inputs:
                        i.set_format_type(FormatType.UINT8 if len(i.shape) == 3 and i.shape[-1] == 3 else FormatType.FLOAT32)
                    for o in m.outputs:
                        o.set_format_type(FormatType.FLOAT32)
                    cm = m.configure()
                    bc.keep(m, cm)
                    b = cm.create_bindings()
                    for i in m.inputs:
                        dt = np.uint8 if i.format.type == FormatType.UINT8 else np.float32
                        b.input(i.name).set_buffer(np.zeros(i.shape, dtype=dt))
                    for o in m.outputs:
                        b.output(o.name).set_buffer(np.empty(o.shape, dtype=np.float32))
                    cm.run([b], 30000)
                    ans = "ran"
                    loaded.append((nm, "infer", cm))
                report["total_hef_mb"] = round(report["total_hef_mb"] + sz, 2)
                report["steps"].append({"model": nm, "size_mb": sz, "ok": True, "load_s": round(time.perf_counter() - t0, 2), "probe": ans[:40]})
            except Exception as e:
                report["all_ok"] = False
                report["steps"].append({"model": nm, "size_mb": sz, "ok": False, "error": f"{type(e).__name__}: {e}"})
                break
        print("JSON_RESULT:" + json.dumps(report), flush=True)
    finally:
        bc.exit_now(0)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        run_combo_worker(sys.argv[2:])
        return

    out = {}
    for cid, names in COMBOS.items():
        print(f"\n=== Running {cid}: {names} ===", flush=True)
        p = subprocess.run(
            [sys.executable, __file__, "--worker", *names],
            capture_output=True,
            text=True,
            timeout=180,
        )
        parsed = None
        for line in p.stdout.splitlines():
            if line.startswith("JSON_RESULT:"):
                parsed = json.loads(line.removeprefix("JSON_RESULT:"))
        if parsed is None:
            parsed = {"combo": names, "all_ok": False, "rc": p.returncode, "stderr": p.stderr[-400:]}
        out[cid] = parsed
        print(json.dumps(parsed, indent=2), flush=True)

    (ROOT / "bench" / "results" / "dram_8gb_matrix.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
