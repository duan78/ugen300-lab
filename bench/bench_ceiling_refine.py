"""
B2: Affiner le plafond résident sur Linux 5.5.0
Balayage descendant après Qwen3-VL-4B pour borner le plafond entre 6 533 et 6 545 Mo.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Models to test after Qwen3-VL-4B (in descending order by size)
MODELS = {
    "Qwen3-VL-4B": ("vlm", ROOT / "models" / "genai" / "Qwen3-VL-4B-Instruct.hef"),
    "yolox_tiny": ("infer", ROOT / "models" / "zoo_bench" / "yolox_tiny.hef"),
    "minilm_fixed": ("infer", ROOT / "custom_models" / "_downloads" / "minilm_l6_v2_fixed" / "build" / "minilm_l6_v2_fixed.hef"),
    "tinyclip_img": ("infer", ROOT / "models" / "zoo_bench" / "tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder.hef"),
}

# Sweep sequence: start with 4B, then try progressively smaller models
SWEEP_SEQUENCE = [
    "Qwen3-VL-4B",  # ~6,222 Mo
    "yolox_tiny",   # ~9 Mo
    "minilm_fixed", # ~12 Mo
    "tinyclip_img", # ~20 Mo
]


def run_ceiling_worker() -> None:
    import numpy as np
    import bench.bench_common as bc
    from hailo_platform import FormatType
    from hailo_platform.genai import VLM

    vd = bc.get_vdevice()
    bc.keep(vd)
    
    loaded = []
    report = {
        "test": "ceiling_refine",
        "description": "B2: Affiner le plafond résident sur Linux 5.5.0",
        "steps": [],
        "all_ok": True,
        "total_hef_mb": 0.0,
        "ceiling_bounds": {},
    }
    
    try:
        for idx, nm in enumerate(SWEEP_SEQUENCE):
            kind, path = MODELS[nm]
            sz = round(path.stat().st_size / 1e6, 2)
            t0 = time.perf_counter()
            step_info = {
                "index": idx,
                "model": nm,
                "size_mb": sz,
                "cumulative_mb": round(report["total_hef_mb"] + sz, 2),
            }
            
            try:
                if kind == "vlm":
                    obj = VLM(vd, str(path))
                    bc.keep(obj)
                    fr = np.zeros(obj.input_frame_shape(), dtype=np.uint8)
                    with obj.generate(
                        prompt=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Reply OK"}]}],
                        frames=[fr],
                        max_generated_tokens=8,
                        temperature=0.01
                    ) as g:
                        ans = "".join(g).strip()
                    loaded.append((nm, "vlm", obj))
                elif kind == "infer":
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
                
                step_info["ok"] = True
                step_info["load_s"] = round(time.perf_counter() - t0, 2)
                step_info["probe"] = ans[:40]
                report["total_hef_mb"] = round(report["total_hef_mb"] + sz, 2)
                
                # Update ceiling bounds
                if report["ceiling_bounds"].get("min") is None:
                    report["ceiling_bounds"]["min"] = report["total_hef_mb"]
                else:
                    report["ceiling_bounds"]["min"] = min(report["ceiling_bounds"]["min"], report["total_hef_mb"])
                report["ceiling_bounds"]["max"] = max(report["ceiling_bounds"].get("max", 0), report["total_hef_mb"])
                
            except Exception as e:
                step_info["ok"] = False
                step_info["error"] = f"{type(e).__name__}: {e}"
                step_info["error_type"] = type(e).__name__
                report["all_ok"] = False
                report["steps"].append(step_info)
                break
            
            report["steps"].append(step_info)
        
        # Calculate ceiling precision
        if report["all_ok"]:
            report["ceiling_precision"] = {
                "lower_bound_mb": report["ceiling_bounds"]["min"],
                "upper_bound_mb": report["ceiling_bounds"]["max"],
                "precision_mb": round(report["ceiling_bounds"]["max"] - report["ceiling_bounds"]["min"], 2),
            }
        
        print("JSON_RESULT:" + json.dumps(report), flush=True)
        
    finally:
        bc.exit_now(0)


def main():
    print(f"\n=== B2: Affiner le plafond résident sur Linux 5.5.0 ===", flush=True)
    print("Sweep sequence: " + " → ".join(SWEEP_SEQUENCE), flush=True)
    
    p = subprocess.run(
        [sys.executable, __file__, "--worker"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    
    parsed = None
    for line in p.stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            parsed = json.loads(line.removeprefix("JSON_RESULT:"))
    
    if parsed is None:
        parsed = {"all_ok": False, "rc": p.returncode, "stderr": p.stderr[-400:]}
    
    print(json.dumps(parsed, indent=2), flush=True)
    
    # Save results
    out_path = ROOT / "bench" / "results" / "dram_ceiling_refine.json"
    out_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    print(f"\nResults saved to: {out_path}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        run_ceiling_worker()
    else:
        main()
