"""verify_har.py - accuracy of the intermediate models produced by compile_sdk.py, emulated in the
Dataflow Compiler (no Hailo module needed). Runs INSIDE the compiler container.

Usage: python3 verify_har.py <model folder> [build folder name, default "build"]
On the images of test_set.npz (N x H x W x 3, RGB, 0..255), compares the classes given by
  1. the parsed model in floating point, fed the normalisation the ONNX expects (checks parsing)
  2. the model with the normalisation layer added, fed raw images (checks the model script)
  3. the quantized model, fed raw images (checks the quantification step)
with the ONNX Runtime reference stored in test_set.npz. Steps as in the Dataflow Compiler
v5.5.0 User Guide, section 4.3.2.
"""
import json
import sys
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext

folder = Path(sys.argv[1])
info = json.loads(next(p for p in folder.glob("*.json") if "calib" not in p.name).read_text(encoding="utf-8"))
stem = info["file"][:-5]
build = folder / (sys.argv[2] if len(sys.argv) > 2 else "build")
ref = np.load(folder / "test_set.npz")
images, top1 = ref["images"].astype(np.float32), ref["top1"]
n = len(images)
alls = (build / f"{stem}.alls").read_text(encoding="utf-8")


def report(name, run, data):
    # the emulator is run one image at a time and the class scores of each run are stacked
    preds = []
    for im in data:
        out = np.asarray(run(im[None])[0], dtype=np.float32).reshape(-1)
        preds.append(int(out.argmax()))
    preds = np.array(preds)
    print(f"{name}: same class as ONNX Runtime on {(preds == top1).sum()}/{n} images", flush=True)
    return preds


# 1. parsed model, floating point, normalisation done here (NHWC as the guide shows)
mean = np.array(info["mean"], np.float32)
std = np.array(info["std"], np.float32)
x = (images / 255.0 - mean) / std if mean.max() <= 1 else (images - mean) / std
runner = ClientRunner(har=str(build / f"{stem}_hailo_model.har"))
with runner.infer_context(InferenceContext.SDK_NATIVE) as ctx:
    report("1. parsed model, float, normalised input   ", lambda d: runner.infer(ctx, d), x)

# 2. same model with the normalisation layer from the model script, fed raw images
runner = ClientRunner(har=str(build / f"{stem}_hailo_model.har"))
runner.load_model_script(alls)
runner.optimize_full_precision()
with runner.infer_context(InferenceContext.SDK_FP_OPTIMIZED) as ctx:
    report("2. model + normalisation layer, float, raw", lambda d: runner.infer(ctx, d), images)

# 3. quantized model, fed raw images
runner = ClientRunner(har=str(build / f"{stem}_quantized.har"))
with runner.infer_context(InferenceContext.SDK_QUANTIZED) as ctx:
    report("3. quantized model, raw input               ", lambda d: runner.infer(ctx, d), images)
