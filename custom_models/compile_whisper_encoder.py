"""
compile_whisper_encoder.py - Whisper-encoder ONNX -> HEF with the Dataflow Compiler SDK.

No normalization layer: the input is already the log-mel spectrogram the model expects
(values about -0.7..1.4). The calibration set comes from make_calib_whisper.py.

Usage (in the compiler container, via scripts/dfc/compile_whisper.sh):
    python3 compile_whisper_encoder.py <model dir> [--out build] [--level 1]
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
    print(f"[compile] {label}: {time.time() - t:.0f} s", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", default="build")
    ap.add_argument("--level", type=int, default=1)
    a = ap.parse_args()
    folder = Path(a.model_dir)
    info = json.loads(next(p for p in folder.glob("*.json") if "calib" not in p.name).read_text(encoding="utf-8"))
    onnx = folder / info["file"]
    stem = onnx.stem
    out = folder / a.out
    out.mkdir(exist_ok=True)
    alls = f"model_optimization_flavor(optimization_level={a.level})\n"
    (out / f"{stem}.alls").write_text(alls, encoding="utf-8")
    calib = np.load(folder / "calib_set.npy")
    print(f"[compile] {onnx.name}: input {info['input_shape']}, calibration {calib.shape} {calib.dtype}", flush=True)

    # 1. parse: ONNX -> Hailo Archive with native weights
    runner = ClientRunner(hw_arch="hailo10h")
    timed("parse", lambda: runner.translate_onnx_model(
        str(onnx), net_name=stem, net_input_shapes={"input": tuple(info["input_shape"])}))
    har = out / f"{stem}_hailo_model.har"
    runner.save_har(str(har))

    # 2. optimise (quantize) with the calibration windows
    runner = ClientRunner(har=str(har))
    runner.load_model_script(alls)
    timed("optimize (quantization)", lambda: runner.optimize(calib))
    quantized = out / f"{stem}_quantized.har"
    runner.save_har(str(quantized))

    # 3. compile to HEF
    runner = ClientRunner(har=str(quantized))
    hef = timed("compile", lambda: runner.compile())
    hef_path = out / f"{stem}.hef"
    hef_path.write_bytes(hef)
    print(f"[compile] wrote {hef_path} ({len(hef) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
