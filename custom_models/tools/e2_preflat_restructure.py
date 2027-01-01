"""e2_preflat_restructure.py - E2: remove the s<->h Transpose from the attention tail.

Replaces, per ALBERT layer, the attention-output tail
    attn [1,12,128,64] -> Transpose(0,2,1,3) -> Reshape -> [1,128,768]
with Transpose-free matmuls on flat 3-D shapes:
    attn -> Reshape [1,1536,64] -> MatMul(P [1,1536,1536], row permutation) -> Reshape [1,128,768]
The permutation maps row h*128+s (head-major) to s*12+h (seq-major); reshaping
[1536,64] -> [128,768] then groups rows 12s..12s+11 into columns h*64+dh, exactly the
HF concat order. No 5-D packed layout survives; the keras shapes that broke the
quantized rebuild (extra seq dim) have nothing left to double-count.
Run: python -I custom_models/tools/e2_preflat_restructure.py
Input : custom_models/_downloads/kokoro_encoder_ab/kokoro_encoder_qkv_masked.onnx (cos 1.0)
Output: kokoro_encoder_preflat.onnx + float cos vs kokoro_enc_cpu.onnx (gate 0.999)
"""
from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

AB = "custom_models/_downloads/kokoro_encoder_ab"
SRC = f"{AB}/kokoro_encoder_qkv_masked.onnx"
DST = f"{AB}/kokoro_encoder_preflat.onnx"
H, NH, DH, SEQ = 768, 12, 64, 128
LAYERS = 12


def row_perm() -> np.ndarray:
    """P[j,i]=1 with j=s*NH+h (dest) and i=h*SEQ+s (source)."""
    P = np.zeros((NH * SEQ, NH * SEQ), np.float32)
    for h in range(NH):
        for s in range(SEQ):
            P[s * NH + h, h * SEQ + s] = 1.0
    return P


def main() -> None:
    m = onnx.load(SRC)
    g = m.graph
    nodes = list(g.node)
    P = row_perm()
    P3 = np.ascontiguousarray(P[np.newaxis])  # [1,1536,1536]: MatMul(P3, X) permutes rows
    perm_init = numpy_helper.from_array(P3, "preflat_row_perm")

    replaced = 0
    new_nodes: list[onnx.NodeProto] = []
    for n in nodes:
        is_tail_t = (
            n.op_type == "Transpose"
            and [list(a.ints) for a in n.attribute if a.name == "perm"] == [[0, 2, 1, 3]]
        )
        if not is_tail_t:
            new_nodes.append(n)
            continue
        mm_out = n.input[0]                       # scores @ V, [1,12,128,64]
        t_out = n.output[0]
        # the Reshape consuming the transpose -> [1,128,768]
        rs = next(r for r in nodes if r.op_type == "Reshape" and r.input[0] == t_out)
        final = rs.output[0]
        flat = f"{mm_out}_pf"
        pm = f"{mm_out}_pfp"
        new_nodes += [
            helper.make_node("Reshape", [mm_out, f"{flat}_shape"], [flat], name=f"{flat}_rs"),
            helper.make_node("MatMul", ["preflat_row_perm", flat], [pm], name=f"{pm}_mm"),
            helper.make_node("Reshape", [pm, f"{final}_shape"], [final], name=f"{final}_rs"),
        ]
        g.initializer.extend([
            numpy_helper.from_array(np.array([1, NH * SEQ, DH], np.int64), f"{flat}_shape"),
            numpy_helper.from_array(np.array([1, SEQ, H], np.int64), f"{final}_shape"),
        ])
        nodes.remove(rs)  # keep scanning the rest from the filtered list
        replaced += 1
    assert replaced == LAYERS, replaced
    g.initializer.append(perm_init)
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.checker.check_model(m)
    onnx.save(m, DST)
    print(f"[preflat] rewired {replaced} attention tails -> {DST}")

    # float validation vs the FP32 CPU reference
    calib = np.load("custom_models/_downloads/kokoro_full/kokoro_calib.npy").astype(np.float32)[:8]
    ref_s = ort.InferenceSession("custom_models/_downloads/kokoro_full/kokoro_enc_cpu.onnx",
                                 providers=["CPUExecutionProvider"])
    LN = "/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0"
    ids = np.zeros((1, 128), np.int64)
    got_s = ort.InferenceSession(DST, providers=["CPUExecutionProvider"])
    got_in = got_s.get_inputs()[0].name
    cos = []
    for i in range(8):
        ref = ref_s.run(None, {LN: calib[i][None], "input_ids": ids})[0].reshape(-1)
        got = got_s.run(None, {got_in: calib[i][None]})[0].reshape(-1)
        cos.append(float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got))))
    print(f"[preflat] float cos vs FP32 ref: {[round(c, 4) for c in cos]} mean={np.mean(cos):.4f}")
    assert np.mean(cos) > 0.999, "restructured graph is not float-faithful"


if __name__ == "__main__":
    main()
