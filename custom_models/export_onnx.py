"""
export_onnx.py - exports a PyTorch / timm / ultralytics model to the ONNX form the Hailo
compiler wants: float32, one fixed input shape, opset 13, no dynamic axes, no preprocessing
folded in (normalisation is declared to Hailo separately).

Usage:
  python export_onnx.py timm <timm model name> <out dir> [--size 224] [--check image.jpg]
  python export_onnx.py ultralytics <weights.pt> <out dir> [--imgsz 640] [--trunc cv2cv3]
Example:
  python export_onnx.py timm mobilenetv4_conv_small.e2400_r224_in1k _downloads/mobilenetv4_conv_small
  python export_onnx.py ultralytics yolov8n.pt _downloads/yolov8n_640 --imgsz 640

timm/ultralytics write <out dir>/<model>.onnx plus <model>.json (input shape, mean, std,
class count, output names) and check the ONNX against PyTorch on random input.

E4 (NEXT_WORKSTREAMS): the ultralytics mode truncates the Detect head at the cv2/cv3 conv
outputs (--trunc cv2cv3, the Hailo NMS-on-chip input: per-scale box/cls tensors, the DFL
+ decode + NMS run on-chip via the model script), or keeps the full decoded head
(--trunc head, NMS then runs on the host).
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


def export_ultralytics(weights, out_dir, imgsz, trunc, check_image):
    """E4: export a YOLO (ultralytics .pt) for the Hailo compiler, Detect head truncated
    at the cv2/cv3 conv outputs so NMS can run on-chip, or as the full decoded head."""
    import re

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    weights = Path(weights)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    ymodel = YOLO(str(weights))
    dmodel = ymodel.model
    dmodel.eval()
    det = dmodel.model[-1]  # Detect / Segment head module
    det_index = int(det.i)
    nc = int(getattr(det, "nc", 0) or det.cv3[0][0].out_channels or 0)
    nl = int(det.nl)

    # 1. full export (ultralytics' own exporter, opset 13, static shape)
    stem = weights.stem
    full_path = out_dir / f"{stem}_full.onnx"
    torch.onnx.export(
        dmodel,
        torch.randn(1, 3, imgsz, imgsz),
        str(full_path),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["output0"],
        dynamo=False,
    )

    if trunc == "head":
        final_path = out_dir / f"{stem}.onnx"
        final_path.write_bytes(full_path.read_bytes())
        out_names = ["output0"]
        out_shapes = []
    else:
        # 2. locate the last cv2/cv3 conv per scale in the exported graph
        g = onnx.load(str(full_path)).graph
        have = {o for n in g.node for o in n.output}  # wanted names are TENSOR names
        # Sequential length, not the .conv-attr count: the LAST conv of each branch is a
        # bare nn.Conv2d (no .conv attribute), e.g. Conv, Conv, Conv2d -> nodes .0/.1/.2
        n_conv = len(det.cv2[0])  # ultralytics builds cv2/cv3 with the same depth
        wanted = []
        for i in range(nl):
            wanted.append(f"/model.{det_index}/cv2.{i}/cv2.{i}.{n_conv - 1}/Conv_output_0")
            wanted.append(f"/model.{det_index}/cv3.{i}/cv3.{i}.{n_conv - 1}/Conv_output_0")
        missing = [w for w in wanted if w not in have]
        if missing:
            sys.exit(f"cv2/cv3 output nodes not found in the exported graph: {missing}; "
                     f"adjust naming for this ultralytics version")
        # 3. extract the truncated subgraph (onnx.utils rewrites the graph cleanly)
        trunc_path = out_dir / f"{stem}.onnx"
        onnx.utils.extract_model(str(full_path), str(trunc_path), ["images"], wanted)
        # 4. friendly output names: box_0..2 / cls_0..2
        og = onnx.load(str(trunc_path))
        ren = {}
        for i in range(nl):
            ren[f"/model.{det_index}/cv2.{i}/cv2.{i}.{n_conv - 1}/Conv_output_0"] = f"box_{i}"
            ren[f"/model.{det_index}/cv3.{i}/cv3.{i}.{n_conv - 1}/Conv_output_0"] = f"cls_{i}"
        for o in og.graph.output:
            if o.name in ren:
                o.name = ren[o.name]
        for n in og.graph.node:
            for oi, oname in enumerate(n.output):
                if oname in ren:
                    n.output[oi] = ren[oname]
        onnx.checker.check_model(og)
        onnx.save(og, str(trunc_path))
        out_names = [ren[w] for w in wanted]
        sess = ort.InferenceSession(str(trunc_path), providers=["CPUExecutionProvider"])
        out_shapes = [list(o.shape) for o in sess.get_outputs()]

    # 5. numeric check vs PyTorch on the SAME random input (matched BY NAME: torch runs
    # the cv2 hooks before the cv3 hooks, the ONNX session returns graph-output order)
    dummy = torch.randn(1, 3, imgsz, imgsz)
    sess = ort.InferenceSession(str(trunc_path if trunc != "head" else full_path),
                                providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    ref_map: dict = {}
    with torch.no_grad():
        if trunc == "head":
            ref_map["output0"] = dmodel(dummy).detach()
        else:
            hooks = []

            def mk_hook(key):
                def hook(_m, _i, o):
                    ref_map[key] = o.detach()
                return hook

            for i in range(nl):
                hooks.append(det.cv2[i][-1].register_forward_hook(mk_hook(f"box_{i}")))
                hooks.append(det.cv3[i][-1].register_forward_hook(mk_hook(f"cls_{i}")))
            dmodel(dummy)
            for h in hooks:
                h.remove()
    outs = sess.run(None, {"images": dummy.numpy()})
    diff = max(float(np.abs(a - ref_map[n].numpy()).max()) for a, n in zip(outs, out_names))

    info = {
        "source": f"ultralytics:{weights.name}", "task": "detect",
        "file": f"{stem}.onnx",
        "input_shape": [1, 3, imgsz, imgsz], "layout": "NCHW",
        "input_name": "images", "output_names": out_names, "classes": nc,
        "mean": [0.0, 0.0, 0.0], "std": [255.0, 255.0, 255.0],
        "onnx_opset": 13, "max_abs_diff_vs_pytorch": diff,
        "trunc": trunc,
        "nms": {"scores_th": 0.2, "iou_th": 0.7, "on_chip": trunc != "head"},
        "imgsz": imgsz,
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "ops"}, indent=1))
    print("output shapes:", out_shapes or "see onnx")
    print("op check order: by name")
    return 0 if diff < 1e-3 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["timm", "ultralytics"])
    ap.add_argument("model")
    ap.add_argument("out_dir")
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--trunc", choices=["cv2cv3", "head"], default="cv2cv3")
    ap.add_argument("--check", default="", help="image to classify, for a sanity check")
    a = ap.parse_args()
    if a.kind == "timm":
        sys.exit(export_timm(a.model, a.out_dir, a.size, a.check))
    sys.exit(export_ultralytics(a.model, a.out_dir, a.imgsz, a.trunc, a.check))


if __name__ == "__main__":
    main()
