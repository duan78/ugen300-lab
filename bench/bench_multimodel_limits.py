"""
bench_multimodel_limits.py - Stress test ASUS UGen300 (Hailo-10H, 8 GB DRAM) multi-model
concurrency, context-switch table limits, USB bandwidth, and heterogeneous stacking.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def main():
    import bench_common as bc
    from hailo_platform import HEF, FormatType

    vision_dir = ROOT / "models/vision"
    # Diverse real-world multimodal vision + text-embedding stack (ordered by usefulness)
    candidates = [
        ("yolo26n", vision_dir / "yolo26n.hef"),
        ("yolo26s", vision_dir / "yolo26s.hef"),
        ("yolov8s_pose", vision_dir / "yolov8s_pose.hef"),
        ("yolo26s_seg", vision_dir / "yolo26s_seg.hef"),
        ("scrfd_10g", vision_dir / "scrfd_10g.hef"),
        ("arcface_mobilefacenet", vision_dir / "arcface_mobilefacenet.hef"),
        ("hand_landmark_lite", vision_dir / "hand_landmark_lite.hef"),
        ("mobilenetv4_small", vision_dir / "mobilenetv4_conv_small_l1.hef"),
        ("paddle_ocr_v5_det", vision_dir / "paddle_ocr_v5_mobile_detection.hef"),
        ("paddle_ocr_v5_rec", vision_dir / "paddle_ocr_v5_mobile_recognition.hef"),
        ("depth_anything_v2", vision_dir / "depth_anything_v2_vits.hef"),
        ("siglip2_image", vision_dir / "siglip2_b_32_256_image_encoder.hef"),
        ("all_minilm_l6_v2", vision_dir / "all_minilm_l6_v2_v2a.hef"),
        ("real_esrgan_x2", vision_dir / "real_esrgan_x2.hef"),
        ("zero_dce", vision_dir / "zero_dce.hef"),
        ("dncnn_color_blind", vision_dir / "dncnn_color_blind.hef"),
        ("yolo26m", vision_dir / "yolo26m.hef"),
        ("yolov8m_pose", vision_dir / "yolov8m_pose.hef"),
        ("yolov11m", vision_dir / "yolov11m.hef"),
        ("yolo_world_v2s", vision_dir / "yolo_world_v2s.hef"),
    ]

    vd = bc.get_vdevice()
    loaded = []
    total_mb = 0.0
    failed_at = None

    print("=== Phase 1: Incremental Concurrent Model Stacking on ONE VDevice (ROUND_ROBIN) ===", flush=True)
    for name, path in candidates:
        if not path.exists():
            continue
        sz_mb = path.stat().st_size / 1e6
        t0 = time.perf_counter()
        try:
            im = vd.create_infer_model(str(path.resolve()))
            in_bufs = {}
            for nm in im.input_names:
                inp = im.input(nm)
                sh = tuple(int(d) for d in inp.shape)
                # Use UINT8 where default or FLOAT32 for non-image/large
                in_bufs[nm] = (sh, inp.format.type)
            out_bufs = {}
            for nm in im.output_names:
                out = im.output(nm)
                sh = tuple(int(d) for d in out.shape)
                out_bufs[nm] = (sh, out.format.type)
            cfg = im.configure()
            bc.keep(im, cfg)
            b = cfg.create_bindings()
            kept_arrs = []
            for nm, (sh, ft) in in_bufs.items():
                dtype = np.uint8 if ft == FormatType.UINT8 else (np.uint16 if ft == FormatType.UINT16 else np.float32)
                arr = np.zeros(sh, dtype=dtype)
                b.input(nm).set_buffer(arr)
                kept_arrs.append(arr)
            for nm, (sh, ft) in out_bufs.items():
                dtype = np.uint8 if ft == FormatType.UINT8 else (np.uint16 if ft == FormatType.UINT16 else np.float32)
                arr = np.empty(sh, dtype=dtype)
                b.output(nm).set_buffer(arr)
                kept_arrs.append(arr)
            # Single warmup run to confirm execution works while all previous models are resident!
            t_run0 = time.perf_counter()
            cfg.run([b], 30000)
            run_ms = (time.perf_counter() - t_run0) * 1000
            load_ms = (time.perf_counter() - t0) * 1000
            total_mb += sz_mb
            loaded.append({
                "name": name, "size_mb": round(sz_mb, 2), "load_ms": round(load_ms, 1),
                "first_run_ms": round(run_ms, 2), "cfg": cfg, "bindings": b, "arrs": kept_arrs,
            })
            print(f"  [#{len(loaded):02d} OK] {name:24s} ({sz_mb:6.1f} MB | cum={total_mb:6.1f} MB) load={load_ms:6.0f} ms, run={run_ms:6.2f} ms", flush=True)
        except Exception as e:
            failed_at = {"index": len(loaded) + 1, "name": name, "size_mb": round(sz_mb, 2), "cum_mb_before": round(total_mb, 2), "error": str(e)}
            print(f"  [LIMIT HIT at #{len(loaded)+1}] {name} ({sz_mb:.1f} MB): {e}", flush=True)
            break

    print(f"\n=== Phase 2: Round-Robin Cycling ALL {len(loaded)} Simultaneously-Loaded Models (5 full passes) ===", flush=True)
    pass_times = []
    per_model_ms = {m["name"]: [] for m in loaded}
    for p in range(5):
        tp0 = time.perf_counter()
        for m in loaded:
            ts = time.perf_counter()
            m["cfg"].run([m["bindings"]], 30000)
            per_model_ms[m["name"]].append((time.perf_counter() - ts) * 1000)
        pass_times.append((time.perf_counter() - tp0) * 1000)
    mean_pass_ms = float(np.mean(pass_times))
    total_fps = len(loaded) / (mean_pass_ms / 1000.0)
    print(f"  All {len(loaded)} models cycled in {mean_pass_ms:.1f} ms/pass ({1000.0/mean_pass_ms:.1f} full-stack FPS, {total_fps:.1f} total inferences/s)!", flush=True)

    summary = {
        "max_concurrent_models_loaded": len(loaded),
        "total_resident_hef_mb": round(total_mb, 2),
        "failed_at": failed_at,
        "full_stack_cycle_ms": round(mean_pass_ms, 2),
        "full_stack_fps": round(1000.0 / mean_pass_ms, 2),
        "total_inferences_per_sec": round(total_fps, 2),
        "models": [
            {
                "name": m["name"], "size_mb": m["size_mb"], "load_ms": m["load_ms"],
                "rr_mean_ms": round(float(np.mean(per_model_ms[m["name"]])), 2),
            }
            for m in loaded
        ],
    }
    out = ROOT / "bench/results/multimodel_limits.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[saved] {out}", flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
