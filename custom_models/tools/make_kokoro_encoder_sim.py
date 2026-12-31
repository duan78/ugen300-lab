"""E2 extraction chain (validated): full HF model -> single-input encoder ONNX for DFC.

Chain: pin input_ids [1,128] -> shape inference -> onnxsim (attention_fusion_backend=
'none': the fused composite Attention op is unparseable by DFC 5.5.0) -> extract from
the post-embedding LayerNorm to the final 768->512 projection (renamed by onnxsim;
located dynamically as the Gemm following full_layer_layer_norm_11) -> rename the
input to 'hidden' (DFC rejects '/'-prefixed start nodes). cos vs the unsimplified
extraction = 0.9995 (fp32 accumulation order only).

Compile then needs replace_pow3_with_mul.py (12 gelu x^3 nodes).

REMAINING BLOCKER (both E2 and E3): on DFC 5.5.0 the optimizer's keras shadow model
and the HN translation disagree on the packed attention shapes
(AccelerasValueError conv5 [-1,128,128,768] vs [-1,1,128,768] on the original graph;
UnsupportedSoftmaxLayerError + UnsupportedShuffleLayerError on the attention
Transposes of the simplified graph). One attention-block rewriting pass for DFC
5.5.0 would unlock both tickets.
"""
import numpy as np
import onnx
from pathlib import Path

SEQ = 128
LN = "/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0"


def build(full_onnx: str, out_dir: str) -> str:
    OUTDIR = Path(out_dir)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    m = onnx.load(full_onnx)
    for inp in m.graph.input:
        if inp.name == "input_ids":
            dims = inp.type.tensor_type.shape.dim
            dims[0].dim_value = 1
            dims[0].ClearField("dim_param")
            dims[1].dim_value = SEQ
            dims[1].ClearField("dim_param")
    try:
        m = onnx.shape_inference.infer_shapes(m)
    except Exception as e:  # noqa: BLE001
        print("infer_shapes failed:", type(e).__name__)
    import onnxsim
    m, ok = onnxsim.simplify(m, attention_fusion_backend="none")
    assert ok, "onnxsim failed"
    interim = OUTDIR / "kokoro_full_sim.onnx"
    onnx.save(m, str(interim))
    g = m.graph
    succ = {}
    for n in g.node:
        for i in n.input:
            succ.setdefault(i, []).append(n)
    ln11 = next(n for n in g.node
                if n.op_type == "LayerNormalization" and "full_layer_layer_norm_11" in n.name)
    t = ln11.output[0]
    pick = succ[t][0]
    while pick.op_type == "Reshape":
        t = pick.output[0]
        pick = succ[t][0]
    assert pick.op_type in ("Gemm", "MatMul"), pick.op_type
    target = pick.output[0]
    print("extract target:", target)
    onnx.utils.extract_model(str(interim), str(OUTDIR / "kokoro_encoder_sim.onnx"), [LN], [target])
    out = onnx.load(str(OUTDIR / "kokoro_encoder_sim.onnx"))
    for i in out.graph.input:
        if i.name == LN:
            i.name = "hidden"
    for n in out.graph.node:
        for k, x in enumerate(n.input):
            if x == LN:
                n.input[k] = "hidden"
    onnx.checker.check_model(out)
    final = str(OUTDIR / "kokoro_encoder_sim_clean.onnx")
    onnx.save(out, final)
    return final


if __name__ == "__main__":
    import sys
    full = sys.argv[1] if len(sys.argv) > 1 else "/ugen300/custom_models/_downloads/kokoro_full/model.onnx"
    out = sys.argv[2] if len(sys.argv) > 2 else "/ugen300/custom_models/_downloads/kokoro_encoder_ab"
    final = build(full, out)
    import onnxruntime as ort
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, SEQ, 128)).astype(np.float32)
    ref = ort.InferenceSession(str(Path(out).parent / "kokoro_full" / "kokoro_enc_cpu.onnx"),
                               providers=["CPUExecutionProvider"]).run(
        None, {LN: x, "input_ids": np.zeros((1, SEQ), dtype=np.int64)})[0].reshape(-1)
    got = ort.InferenceSession(final, providers=["CPUExecutionProvider"]).run(None, {"hidden": x})[0].reshape(-1)
    print("cos vs reference:", round(float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got))), 6))
