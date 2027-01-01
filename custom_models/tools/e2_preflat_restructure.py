"""e2_preflat_restructure.py - E2: remove the s<->h Transpose from the attention tail.

Replaces, per ALBERT layer, the attention-output tail
    attn [1,12,128,64] -> Transpose(0,2,1,3) -> Reshape -> [1,128,768]
with per-head gathers (the only reshape-free formulation DFC 5.5.0 accepts — the
row-permutation-matmul version died on UnsupportedShuffleLayerError for [1,12,128,64]
-> [1,1536,64]):
    for h: scores[:, h] [1,128,128] Gather(axis=1) @ value[:, h] [1,128,64] -> [1,128,64]
    Concat(axis=2) of the 12 heads -> [1,128,768]
Every tail op is 3-D [1,*,C] — no transpose, no packed layout, no seq-dim reshape.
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


def blk(name: str) -> str:
    # 'attention_5' suffix from '.../albert_layers.0/attention_5/Transpose_3'
    seg = name.split("/albert_layers.0/")[-1]
    return seg.split("/")[0].replace("attention", "") or "0"


def main() -> None:
    m = onnx.load(SRC)
    g = m.graph
    nodes = list(g.node)

    def add_init(name: str, arr: np.ndarray) -> None:
        g.initializer.append(numpy_helper.from_array(arr, name))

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
        rs = next(r for r in nodes if r.op_type == "Reshape" and r.input[0] == t_out)
        final = rs.output[0]
        # scores = the MatMul's first input; value = its second input (both [1,12,*,*])
        scores_name, value_name = None, None
        for mm in nodes:
            if mm.op_type == "MatMul" and mm.output[0] == mm_out:
                scores_name, value_name = mm.input[0], mm.input[1]
        assert scores_name and value_name
        head_outs = []
        for h in range(NH):
            b = blk(n.name)
            sh = f"pf{b}_h{h}"
            vh = f"pf{b}_v{h}"
            ah = f"pf{b}_a{h}"
            new_nodes += [
                helper.make_node("Gather", [scores_name, f"{sh}_idx"], [sh], axis=1, name=f"{sh}_g"),
                helper.make_node("Gather", [value_name, f"{vh}_idx"], [vh], axis=1, name=f"{vh}_g"),
                helper.make_node("MatMul", [sh, vh], [ah], name=f"{ah}_mm"),
            ]
            add_init(f"{sh}_idx", np.array(h, np.int64))
            add_init(f"{vh}_idx", np.array(h, np.int64))
            head_outs.append(ah)
        new_nodes.append(helper.make_node("Concat", head_outs, [final], axis=2, name=f"{final}_c"))
        nodes.remove(rs)
        replaced += 1
    assert replaced == LAYERS, replaced
    del g.node[:]
    g.node.extend(new_nodes)
    onnx.checker.check_model(m)
    onnx.save(m, DST)
    print(f"[preflat] rewired {replaced} attention tails (per-head gather/matmul/concat) -> {DST}")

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
