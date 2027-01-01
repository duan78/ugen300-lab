"""e3_squeeze_5d.py - E3: drop the Keras-style trailing [1,1] from Moonshine's rank-5 tensors.

Moonshine's ONNX export (TF/Keras) carries everything as [B,T,C,1,1]; DFC 5.5.0 rejects
those rank-5 reshapes (UnsupportedShuffleLayerError, e.g. Reshape [100,416] -> [1,100,416,1,1]).
Rule: every Reshape target that has >=3 dims and ends with two 1s loses them, so every
[1,T,C,1,1] in the graph becomes [1,T,C] end to end. Total element counts are unchanged, so
the bridging reshapes to/from GAP-facing [1,C,T,1] stay valid. Softmax over a size-1 axis is
the identity: after the squeeze its axis no longer exists, so such nodes are removed.
Validation: onnx.checker + ORT parity on random inputs (allclose <= 1e-4).
Run: python -I custom_models/tools/e3_squeeze_5d.py [--src <onnx>] [--dst <onnx>]
"""
from __future__ import annotations

import argparse

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="custom_models/_downloads/moonshine/encode_wrapped_static.sim.onnx")
    ap.add_argument("--dst", default="custom_models/_downloads/moonshine/moonshine_squeezed.onnx")
    a = ap.parse_args()

    m = onnx.load(a.src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}

    dropped, removed_sm = 0, 0
    # pass 1: rewrite Reshape target initializers ending in [.., 1, 1]
    for n in g.node:
        if n.op_type != "Reshape" or len(n.input) < 2 or n.input[1] not in inits:
            continue
        shape = numpy_helper.to_array(inits[n.input[1]])
        if shape.ndim == 1 and len(shape) >= 3 and shape[-1] == 1 and shape[-2] == 1:
            new = shape[:-2].astype(np.int64)
            inits[n.input[1]].CopyFrom(numpy_helper.from_array(new, n.input[1]))
            dropped += 1

    # pass 2: Softmax over a size-1 axis is the identity -> remove
    dead: list[onnx.NodeProto] = []
    shapes = {vi.name: vi for vi in list(g.value_info) + list(g.input)}
    for n in g.node:
        if n.op_type != "Softmax":
            continue
        vi = shapes.get(n.input[0])
        dims = [d.dim_value if d.HasField("dim_value") else None for d in vi.type.tensor_type.shape.dim] if vi and vi.type.tensor_type.HasField("shape") else None
        if dims is None:
            continue
        axis = next((at.i for at in n.attribute if at.name == "axis"), -1)
        if dims[axis] == 1:  # normalizing over a singleton = identity
            dead.append(n)
            removed_sm += 1
            consumers = [c for c in g.node if n.output[0] in c.input]
            producers = [p for p in g.node if n.input[0] in p.output]
            if len(consumers) == 1 and len(producers) == 1:
                idx = consumers[0].input.index(n.output[0])
                consumers[0].input[idx] = n.input[0]
    for n in dead:
        g.node.remove(n)

    # pass 1b: drop a single trailing 1 from reshape targets consumed ONLY by elementwise
    # ops (rope/cos style [1,H,T,1]) so elementwise partners stay broadcast-compatible;
    # GAP/Conv-facing reshapes are left alone.
    ELEMENTWISE = {"Mul", "Add", "Sub", "Div", "Sigmoid", "Tanh", "Erf", "Sqrt", "Reciprocal", "Neg"}
    out_users = {}
    for n in g.node:
        for i in n.input:
            out_users.setdefault(i, []).append(n)
    for n in g.node:
        if n.op_type != "Reshape" or len(n.input) < 2 or n.input[1] not in inits:
            continue
        shape = numpy_helper.to_array(inits[n.input[1]])
        if not (shape.ndim == 1 and len(shape) >= 3 and shape[-1] == 1 and shape[-2] != 1):
            continue
        if not all(c.op_type in ELEMENTWISE or c.op_type == "Reshape" for c in out_users.get(n.output[0], [])):
            continue
        inits[n.input[1]].CopyFrom(numpy_helper.from_array(shape[:-1].astype(np.int64), n.input[1]))
        dropped += 1

    onnx.checker.check_model(m)
    onnx.save(m, a.dst)
    print(f"[e3] reshapes rewritten: {dropped}, identity softmax removed: {removed_sm} -> {a.dst}")

    # parity vs the source model on random inputs
    rng = np.random.default_rng(0)
    feeds = {}
    for i in g.input:
        dims = [d.dim_value if d.HasField("dim_value") else 1 for d in i.type.tensor_type.shape.dim]
        dt = i.type.tensor_type.elem_type
        arr = rng.standard_normal(dims).astype(np.float32)
        feeds[i.name] = arr.astype(np.int32) if dt == onnx.TensorProto.INT32 else arr.astype(np.float32)
    ref = ort.InferenceSession(a.src, providers=["CPUExecutionProvider"]).run(None, feeds)
    got = ort.InferenceSession(a.dst, providers=["CPUExecutionProvider"]).run(None, feeds)
    err = max(float(np.max(np.abs(r - o))) for r, o in zip(ref, got))
    print(f"[e3] parity max|diff| = {err:.2e}")
    assert err < 1e-4, "squeeze changed semantics"


if __name__ == "__main__":
    main()
