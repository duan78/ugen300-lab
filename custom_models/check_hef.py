"""
check_hef.py - accuracy of a compiled .hef against the float model it comes from.

Runs the same images through the original ONNX (CPU, ONNX Runtime) and through the HEF on the
Hailo module, and reports how often both give the same class. It is the step that tells what
quantification cost, for a model compiled with compile_sdk.py or taken from the model zoo.

Usage:
  python check_hef.py --hef model.hef --onnx model.onnx --images <folder> [--n 16]
                      [--mean 0.485,0.456,0.406 --std 0.229,0.224,0.225] [--size 224]
The ONNX must have one input (NCHW, batch 1) and output the class scores (softmax or logits).
Images are given to the HEF as uint8 RGB (what the applications feed); the float model gets
them normalised with --mean / --std (0..1 scale, or 0..255 scale).
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--mean", default="0.485,0.456,0.406")
    ap.add_argument("--std", default="0.229,0.224,0.225")
    ap.add_argument("--size", type=int, default=0, help="resize; default: the HEF input size")
    a = ap.parse_args()

    import cv2
    import onnxruntime as ort
    from PIL import Image
    import bench_common as bc

    mean = np.array([float(x) for x in a.mean.split(",")], dtype=np.float32)
    std = np.array([float(x) for x in a.std.split(",")], dtype=np.float32)
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[: a.n]

    from hailo_platform import FormatType, VDevice  # noqa: F401
    vd = bc.get_vdevice()
    model = vd.create_infer_model(str(Path(a.hef).resolve()))
    inp = model.input()
    try:
        inp.set_format_type(FormatType.UINT8)
    except Exception:  # noqa: BLE001
        pass
    h, w = int(inp.shape[0]), int(inp.shape[1])
    size = a.size or h
    out_names = list(model.output_names)
    outs = []
    for nm in out_names:
        o = model.output(nm)
        try:
            o.set_format_type(FormatType.FLOAT32)
        except Exception:  # noqa: BLE001
            pass
        outs.append(tuple(int(d) for d in o.shape))
    cfg = model.configure()
    bc.keep(cfg)

    sess = ort.InferenceSession(str(Path(a.onnx).resolve()), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    same, n = 0, 0
    top1_gap = 0.0
    for p in files:
        img = np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR))
        # float model: NCHW, normalised
        x = img.astype(np.float32).transpose(2, 0, 1)[None]
        if mean.max() > 5:  # mean and std given on the 0..255 scale
            x = (x - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)
        else:
            x = (x / 255.0 - mean.reshape(1, 3, 1, 1)) / std.reshape(1, 3, 1, 1)
        ref = sess.run(None, {in_name: x})[0].reshape(-1)
        # HEF: uint8 RGB HWC
        frame = np.ascontiguousarray(cv2.resize(img, (w, h)))
        b = cfg.create_bindings()
        b.input().set_buffer(frame)
        for nm, shape in zip(out_names, outs):
            b.output(nm).set_buffer(np.zeros(shape, dtype=np.float32))
        cfg.run([b], 10000)
        got = np.concatenate([np.asarray(b.output(nm).get_buffer()).reshape(-1) for nm in out_names])
        k = min(len(got), len(ref))
        same += int(got[:k].argmax() == ref[:k].argmax())
        n += 1
        top1_gap += float(ref[:k].max() - np.sort(ref[:k])[-2])
    print(f"{Path(a.hef).stem}: same class as the float model on {same}/{n} images "
          f"(float mean top-1 margin {top1_gap / max(1, n):.2f})")
    bc.exit_now(0 if n else 1)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
    main()
