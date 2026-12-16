"""
make_calib.py - builds what the Hailo compiler needs around a model exported by export_onnx.py:

  calib_set.npy   N x H x W x 3 float32, RGB, values 0..255, resized (NHWC, as the Dataflow
                  Compiler's guide shows). This is the calibration set: the compiler runs the
                  model on it to choose the INT8 scales. No normalisation here: it is declared
                  to Hailo as a layer of its own (normalization in the model script).
  test_set.npz    a few images (same preprocessing) with the ONNX Runtime logits and argmax, as a
                  reference to measure what quantification cost once the HEF exists.

Usage: python make_calib.py <image folder> <model info.json> <out dir> [--n 112] [--test 16]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path, size):
    """H x W x 3 float32, RGB, 0..255, square resize."""
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("info")
    ap.add_argument("out_dir")
    ap.add_argument("--n", type=int, default=112)
    ap.add_argument("--test", type=int, default=16)
    a = ap.parse_args()
    info = json.loads(Path(a.info).read_text(encoding="utf-8"))
    onnx_path = Path(a.info).with_name(info["file"])
    size = info["input_shape"][2]
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(files) < a.n:
        sys.exit(f"only {len(files)} images in {a.images}, {a.n} asked")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    calib = np.stack([load_rgb(p, size) for p in files[: a.n]])
    np.save(out / "calib_set.npy", calib)
    print(f"calib_set.npy {calib.shape} {calib.dtype} min {calib.min():.0f} max {calib.max():.0f}")

    # reference outputs of the original model; the ONNX has a fixed batch of 1 (one run per image)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_files = files[a.n: a.n + a.test] if len(files) >= a.n + a.test else files[: a.test]
    images = np.stack([load_rgb(p, size) for p in test_files])
    mean = np.array(info["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(info["std"], dtype=np.float32).reshape(3, 1, 1)
    if mean.max() > 5:  # mean and std given on the 0..255 scale
        norm = lambda im: (im.transpose(2, 0, 1) - mean) / std
    else:
        norm = lambda im: (im.transpose(2, 0, 1) / 255.0 - mean) / std
    logits = np.concatenate([sess.run(None, {"input": norm(im)[None]})[0] for im in images])
    np.savez(out / "test_set.npz", images=images, logits=logits.astype(np.float32),
             files=np.array([p.name for p in test_files]), top1=logits.argmax(-1))
    print(f"test_set.npz images {images.shape} logits {logits.shape}; top-1 of the first images: "
          f"{logits.argmax(-1)[:8].tolist()}")


if __name__ == "__main__":
    main()
