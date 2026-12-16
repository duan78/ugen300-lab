"""
compile_decoder_10s.py - Compile Whisper large-v3-turbo 4-layer static decoder ONNX -> HEF in DFC 5.5.0.
Runs INSIDE ugen300_dfc container.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner


def timed(label, fn):
    t = time.time()
    out = fn()
    print(f"[compile-dec] {label}: {time.time() - t:.1f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", default="build")
    ap.add_argument("--opt-level", type=int, default=0)
    ap.add_argument("--comp-level", type=int, default=0)
    ap.add_argument("--calib-n", type=int, default=8)
    a = ap.parse_args()

    folder = Path(a.model_dir)
    info = json.loads(next(folder.glob("whisper_turbo_dec_*.json")).read_text(encoding="utf-8"))
    onnx = folder / info["file"]
    net_name = info["net_name"]
    out = folder / a.out
    out.mkdir(parents=True, exist_ok=True)

    npz = np.load(a.calib)
    enc_c = npz["enc_out"][: a.calib_n].astype(np.float32)
    tok_c = npz["tok_emb"][: a.calib_n].astype(np.float32)
    print(f"[compile-dec] {onnx.name} | enc_out={enc_c.shape} tok_emb={tok_c.shape}", flush=True)

    alls = "\n".join([
        f"model_optimization_flavor(optimization_level={a.opt_level}, compression_level={a.comp_level})",
        "model_optimization_config(globals, multiproc_policy=disabled)",
        f"model_optimization_config(calibration, batch_size=2, calibset_size={len(enc_c)})",
        "pre_quantization_optimization(ew_add_fusing, policy=disabled)",
        "model_optimization_config(negative_exponent, layers={*}, rank=0)",
        "context_switch_param(mode=enabled)",
        "resources_param(strategy=greedy, max_compute_utilization=0.85, max_control_utilization=0.95, max_memory_utilization=0.85)",
    ]) + "\n"
    (out / f"{net_name}.alls").write_text(alls, encoding="utf-8")

    # 1. Parse
    har = out / f"{net_name}_hailo_model.har"
    runner = ClientRunner(hw_arch="hailo10h")
    timed("parse", lambda: runner.translate_onnx_model(
        str(onnx),
        net_name=net_name,
        net_input_shapes={k: tuple(v) for k, v in info["inputs"].items()},
    ))
    runner.save_har(str(har))

    # Map HN input layer names to our two calibration arrays
    hn = runner.get_hn_dict()
    in_layers = [k for k, v in hn["layers"].items() if v["type"] == "input_layer"]
    print(f"[compile-dec] HN input_layers: {[(k, hn['layers'][k]['output_shapes']) for k in in_layers]}", flush=True)
    calib_dict = {}
    for k in in_layers:
        sh = hn["layers"][k]["output_shapes"][0]
        if 500 in sh:
            calib_dict[k] = enc_c
        else:
            calib_dict[k] = tok_c

    # 2. Optimize
    runner = ClientRunner(har=str(har))
    runner.load_model_script(alls)
    timed("optimize", lambda: runner.optimize(calib_dict))
    qhar = out / f"{net_name}_quantized.har"
    runner.save_har(str(qhar))

    # 3. Compile
    runner = ClientRunner(har=str(qhar))
    hef = timed("compile", lambda: runner.compile())
    hef_path = out / f"{net_name}.hef"
    hef_path.write_bytes(hef)
    print(f"[compile-dec] SUCCESS: wrote {hef_path} ({len(hef) / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
