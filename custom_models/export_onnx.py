"""
export_onnx.py - exports a PyTorch / timm model to the ONNX form the Hailo compiler wants:
float32, one fixed input shape (1 x C x H x W, NCHW), opset 13, no dynamic axes, no
preprocessing folded in (normalisation is declared to Hailo separately).

Usage:
  python export_onnx.py timm <timm model name> <out dir> [--size 224] [--check image.jpg]
Example:
  python export_onnx.py timm mobilenetv4_conv_small.e2400_r224_in1k _downloads/mobilenetv4_conv_small

Writes <out dir>/<model>.onnx plus <model>.json (input shape, mean, std, class count,
output names) and checks the ONNX against PyTorch on random input.
"""
import argparse
import json
import sys
from pathlib import Path


def export_timm(model_name, out_dir, size, check_image):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import timm
    from timm.data import resolve_data_config

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    model = timm.create_model(model_name, pretrained=True)
    model = model.eval()
    cfg = resolve_data_config(model=model, use_test_size=True)
    in_size = size or cfg["input_size"][1]
    shape = (1, 3, in_size, in_size)
    stem = model_name.split(".")[-2] if model_name.count(".") >= 2 else model_name
    onnx_path = out_dir / f"{stem}.onnx"
    dummy = torch.randn(*shape)
    with torch.no_grad():
        ref = model(dummy)
    torch.onnx.export(
        model, dummy, str(onnx_path), export_params=True, opset_version=13, do_constant_folding=True,
        input_names=["input"], output_names=["logits"], dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    g = onnx.load(str(onnx_path)).graph
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": dummy.numpy()})[0]
    diff = float(np.abs(out - ref.numpy()).max())
    info = {
        "source": f"timm:{model_name}", "file": onnx_path.name, "input_shape": list(shape), "layout": "NCHW",
        "input_name": "input", "output_name": "logits", "classes": int(out.shape[-1]),
        "mean": cfg["mean"], "std": cfg["std"], "interpolation": cfg["interpolation"],
        "onnx_opset": 13, "max_abs_diff_vs_pytorch": diff,
        "ops": sorted({n.op_type for n in g.node}),
    }
    if check_image:
        from PIL import Image
        from timm.data import create_transform
        tf = create_transform(**cfg)
        img = tf(Image.open(check_image).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            logits = model(img)
        probs = logits.softmax(-1)[0]
        top = probs.topk(5)
        try:
            names = timm.data.ImageNetInfo("imagenet1k").label_map(int(out.shape[-1]))
        except Exception:  # noqa: BLE001
            names = None
        info["check_image"] = {
            "image": check_image,
            "top5": [{"index": int(i), "label": names[int(i)] if names else None, "prob": float(p)}
                     for p, i in zip(top.values, top.indices)],
        }
    (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "ops"}, indent=1))
    print("ops:", ", ".join(info["ops"]))
    return 0 if diff < 1e-3 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["timm"])
    ap.add_argument("model")
    ap.add_argument("out_dir")
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--check", default="", help="image to classify, for a sanity check")
    a = ap.parse_args()
    if a.kind == "timm":
        sys.exit(export_timm(a.model, a.out_dir, a.size, a.check))


if __name__ == "__main__":
    main()
