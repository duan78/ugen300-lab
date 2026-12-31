#!/usr/bin/env python3
"""E3 (NEXT_WORKSTREAMS): wrap each attention Softmax with an identity Transpose pair.

Root cause (read in OUR DFC 5.5.0, onnx_graph.py):
  - is_transpose_before_matmul() on the Transpose that follows an attention Softmax calls
    pred.get_softmax_info(); get_softmax_info RAISES UnsupportedSoftmaxLayerError when the
    softmax node has no propagated output_format (Moonshine's rope/MHA graph never gets one).
Surgery (mathematically an identity, verified numerically against onnxruntime):
  MatMul -> Softmax -> TransposeA([0,2,1,3]) -> TransposeB([0,2,1,3]) -> (original Transpose)
A . B = identity, so the original consumer sees the identical tensor; in
is_transpose_before_matmul the pattern Transpose's predecessor becomes a Transpose, so the
softmax-info branch is never reached; Transpose nodes get their output_format propagated
reliably (permuted dims), unlike Moonshine's softmax.

Usage: python tools/softmax_transpose_wrap.py --in <onnx> --out <onnx> [--verify]
"""
import argparse
from pathlib import Path

import numpy as np


def wrap(in_path: Path, out_path: Path) -> int:
    """Insert Mul(x, 1.0) after each attention Softmax.

    Why not a Transpose sandwich: DFC's legacy fuser composes consecutive Transposes and
    REMOVES identity chains before _update_vertices_info, so any identity sandwich is
    transparent and the softmax becomes the predecessor again. Mul(x, 1.0) is numerically
    an exact identity but a real elementwise layer the fuser keeps.
    """
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(in_path))
    g = m.graph
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="softmax_wrap_one")
    g.initializer.append(one)

    n_wrapped = 0
    new_nodes = []
    for n in g.node:
        if n.op_type == "Softmax":
            succs = [x for x in g.node if n.output[0] in x.input]
            if not succs or succs[0].op_type != "Transpose":
                continue
            base = n.output[0].replace("/", "_").replace(".", "_")
            mul_out = f"{base}__ident_out"
            mul = helper.make_node("Mul", [n.output[0], "softmax_wrap_one"], [mul_out],
                                   name=f"{base}__ident")
            for s in succs:
                for k, inp in enumerate(s.input):
                    if inp == n.output[0]:
                        s.input[k] = mul_out
            new_nodes.append((n, mul))
            n_wrapped += 1

    rebuilt = []
    for n in g.node:
        rebuilt.append(n)
        for softmax, mul in new_nodes:
            if n is softmax:
                rebuilt.append(mul)
    del g.node[:]
    g.node.extend(rebuilt)
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))
    return n_wrapped


def verify(orig: Path, wrapped: Path, t: int = 100) -> float:
    import onnxruntime as ort

    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, t, 416)).astype(np.float32)
    lens = np.asarray([t], dtype=np.int32)  # args_1 is int32 in this export
    for model in (orig, wrapped):
        sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        outs = sess.run(None, {"args_0": x, "args_1": lens})
        if model is orig:
            ref = outs
    sess = ort.InferenceSession(str(wrapped), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"args_0": x, "args_1": lens})
    return max(float(np.abs(a - b).max()) for a, b in zip(ref, got))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    n = wrap(Path(a.inp), Path(a.out))
    print(f"wrapped {n} softmax nodes -> {a.out}")
    if a.verify:
        diff = verify(Path(a.inp), Path(a.out))
        print(f"max diff vs original: {diff:.2e}")
        assert diff < 1e-3, "wrapped model is NOT numerically identical"


if __name__ == "__main__":
    main()
