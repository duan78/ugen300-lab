"""
compile_sdk.py - ONNX -> HEF with the Hailo Dataflow Compiler's Python SDK.

Runs INSIDE the compiler's Docker image (the hailo_sdk_client package only exists there):
    bash compile_in_docker.sh _downloads/mobilenetv4_conv_small
Flow and calls are those of the Hailo Dataflow Compiler v5.5.0 User Guide (sections 4.2 to 4.4):
parse the ONNX into a Hailo Archive, add the normalisation layer through a model script, run
the optimisation (which quantizes the model with the calibration set), compile to HEF.

The model folder must contain the model (.onnx) and its description (.json) written by
export_onnx.py, and calib_set.npy built by make_calib.py.
"""
import argparse
import json
import os
import sys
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
    ap.add_argument("--arch", default="hailo10h")
    ap.add_argument("--calib", default="calib_set.npy")
    ap.add_argument("--out", default="build")
    ap.add_argument("--calib-images", type=int, default=0, help="use only the first N images (0 = all)")
    ap.add_argument("--level", type=int, default=None,
                    help="optimization level written in the model script: 0 equalization only (the "
                         "default without a GPU), 1 + bias correction, 2 + fine-tuning (slow on CPU)")
    a = ap.parse_args()

    # E4 guard (defense in depth, compile.sh also refuses): level 0 skips bias correction
    if a.level == 0 and os.environ.get("ALLOW_LEVEL0") != "1":
        sys.exit("[compile] REFUSED: optimization_level=0 (equalization only, no bias "
                 "correction) degrades INT8 accuracy. Use --level 1, or ALLOW_LEVEL0=1 to force.")

    folder = Path(a.model_dir)
    infos = sorted(p for p in folder.glob("*.json"))
    if len(infos) != 1:
        sys.exit(f"expected one model .json in {folder}, found {[p.name for p in infos]}")
    info = json.loads(infos[0].read_text(encoding="utf-8"))
    onnx = folder / info["file"]
    stem = onnx.stem
    out = folder / a.out
    out.mkdir(exist_ok=True)

    # mean / std on the 0..255 scale, as the model zoo writes them for PyTorch models
    mean = [round(float(m) * 255, 3) if max(info["mean"]) <= 1 else float(m) for m in info["mean"]]
    std = [round(float(s) * 255, 3) if max(info["std"]) <= 1 else float(s) for s in info["std"]]
    alls = f"normalization1 = normalization({mean}, {std})\n"
    if a.level is not None:
        # without a GPU the compiler defaults to level 0 ("the accuracy won't be optimized"); a
        # level asked explicitly is kept (hailo_model_optimization acceleras/.../mo_config.py)
        alls += f"model_optimization_flavor(optimization_level={a.level})\n"
    nms_info = info.get("nms") or {}
    want_on_chip_nms = bool(nms_info.get("on_chip"))
    # NOTE: the nms_postprocess line is appended AFTER parse — DFC renames our outputs
    # (box_i/cls_i -> <net>/output_layerN) and the config json must use the parsed names.
    (out / f"{stem}.alls").write_text(alls, encoding="utf-8")

    calib = np.load(folder / a.calib)
    if a.calib_images:
        calib = calib[: a.calib_images]
    print(f"[compile] {onnx.name}: input {info['input_shape']}, calibration {calib.shape} {calib.dtype}", flush=True)

    # 1. parse: ONNX -> Hailo Archive with native weights
    runner = ClientRunner(hw_arch=a.arch)
    start, end = info["input_name"], info.get("output_names") or [info["output_name"]]
    timed("parse", lambda: runner.translate_onnx_model(
        str(onnx), net_name=stem, start_node_names=[start], end_node_names=end,
        net_input_shapes={start: tuple(info["input_shape"])}))
    har = out / f"{stem}_hailo_model.har"
    runner.save_har(str(har))

    if want_on_chip_nms:
        hn = runner.get_hn_dict()
        outs = []
        for name, layer in hn["layers"].items():
            if not isinstance(layer, dict) or layer.get("type") != "output_layer":
                continue
            shapes = layer.get("output_shapes") or []
            shape = list(shapes[0]) if shapes and isinstance(shapes[0], (list, tuple)) else []
            # NMS config wants the PRODUCING conv layer, not the output_layer wrapper
            # (NMSConfigPostprocessException: "doesn't have one output layer" otherwise)
            conv = (layer.get("input") or [name])[0]
            outs.append((conv, shape))
        if len(outs) != 6:
            sys.exit(f"on-chip NMS expects 6 parsed outputs, got {outs}")
        def _hw(o):
            # shape [-1, H, W, C] (NHWC); fall back to the last dims seen
            hw = o[1][1:3] if len(o[1]) >= 3 else [0, 0]
            return [x if isinstance(x, int) else 0 for x in hw]
        # stride 8 = largest map (80x80): sort DESCENDING so i=0 pairs with stride 8
        reg_layers = sorted([o for o in outs if len(o[1]) > 1 and o[1][-1] == 64], key=_hw, reverse=True)
        cls_layers = sorted([o for o in outs if len(o[1]) > 1 and o[1][-1] != 64], key=_hw, reverse=True)
        if len(reg_layers) != 3 or len(cls_layers) != 3:
            sys.exit(f"could not split reg(64ch)/cls: {outs}")
        nms_cfg = {
            "nms_scores_th": float(nms_info.get("scores_th", 0.2)),
            "nms_iou_th": float(nms_info.get("iou_th", 0.7)),
            "image_dims": [info["input_shape"][3], info["input_shape"][2]],
            "max_proposals_per_class": 100,
            "classes": int(info.get("classes", 80)),
            "regression_length": 16,
            "background_removal": False,
            "background_removal_index": 0,
            "bbox_decoders": [
                {"name": f"bbox_decoder_{s}", "stride": s,
                 "reg_layer": reg_layers[i][0], "cls_layer": cls_layers[i][0]}
                for i, s in enumerate([8, 16, 32])
            ],
        }
        nms_path = (out / f"{stem}_nms.json").resolve()
        nms_path.write_text(json.dumps(nms_cfg, indent=1), encoding="utf-8")
        print(f"[compile] nms config: {json.dumps(nms_cfg['bbox_decoders'])}", flush=True)

    # 2. optimise with the calibration set (adds the normalisation layer, quantizes)
    if want_on_chip_nms:
        nms_path = (out / f"{stem}_nms.json").resolve()
        alls += f'nms_postprocess(meta_arch=yolov8, engine=cpu, config_path="{nms_path}")\n'
        (out / f"{stem}.alls").write_text(alls, encoding="utf-8")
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
