"""E2 restructure: replicate MiniLM's exact attention head formation (concat qkv).

Per layer: Concat(q,k,v projections) [1,128,2304] -> Reshape [1,128,3,12,64]
-> Transpose(2,0,3,1,4) -> [3,1,12,128,64] -> Gather(0)=q / Gather(1)=k / Gather(2)=v.
k then goes through Transpose(0,1,3,2) (k^T) exactly like MiniLM's Transpose_1.
The original q/k/v reshapes+transposes are deleted; downstream consumers are rewired
by tensor name. The output side (Transpose_3->Reshape_3) is untouched.
"""
import re

import numpy as np
import onnx
from onnx import helper

P = r"C:\Users\Arnaud\AppData\Local\Temp\ugen_audit\kokoro_encoder_oldsim_clean.onnx"
OUT = r"C:\Users\Arnaud\AppData\Local\Temp\ugen_audit\kokoro_encoder_qkv.onnx"

m = onnx.load(P)
g = m.graph

# pass 0: identify per-layer q/k/v (transpose with src reshape; the reshape's data
# input comes from a query/key/value Add)
prod_op = {}
prod_name = {}
for n in g.node:
    for o in n.output:
        prod_op[o] = n.op_type
        prod_name[o] = n.name

layers = {}  # layer-key -> {'q': (reshape, transpose), ...}
for n in g.node:
    if n.op_type != "Transpose":
        continue
    perm = tuple(int(x) for a in n.attribute if a.name == "perm" for x in a.ints)
    src_name = n.input[0]
    if perm not in ((0, 2, 1, 3), (0, 2, 3, 1)) or prod_op.get(src_name) != "Reshape":
        continue
    reshape = next(x for x in g.node if x.output[0] == src_name)
    proj = reshape.input[0]  # the projection Add output tensor
    kind = None
    for tag in ("query", "key", "value"):
        if tag in prod_name.get(proj, "") or tag in src_name:
            kind = tag
    if kind is None:
        continue
    msuf = re.search(r"/attention(_\d+)?/", n.name)
    key = "L" + (msuf.group(1) if msuf and msuf.group(1) else "0")
    layers.setdefault(key, {})[kind] = (reshape, n, proj)

print("layers identified:", len(layers))
import collections
kk = collections.Counter(len(v) for v in layers.values())
print("kinds per layer:", dict(kk))
assert len(layers) == 12, len(layers)
for key, d in layers.items():
    assert set(d) == {"query", "key", "value"}, (key, set(d))

# pass 1: emit
final = []
rewire = {}  # deleted transpose output -> new tensor
deleted = set()
done_layers = set()
ctr = 0
for n in g.node:
    for k, inp in enumerate(n.input):
        if inp in rewire:
            n.input[k] = rewire[inp]

    if n.op_type == "Reshape":
        # is this one of the detour reshapes? find its layer
        for key, d in layers.items():
            for kind, (reshape, tr, proj) in d.items():
                if reshape is n and key not in done_layers:
                    done_layers.add(key)
                    qname = d["query"][2]
                    kname = d["key"][2]
                    vname = d["value"][2]
                    cname = f"qkv_concat_{ctr}"
                    cat = helper.make_node("Concat", [qname, kname, vname], [cname + "_out"],
                                           name=cname, axis=2)
                    shape_name = f"qkv_shape_{ctr}"
                    g.initializer.append(helper.make_tensor(
                        shape_name, onnx.TensorProto.INT64, dims=[5],
                        vals=np.array([1, 128, 3, 12, 64], dtype=np.int64)))
                    rs = helper.make_node("Reshape", [cat.output[0], shape_name],
                                          [cname + "_rs"], name=cname + "_rs")
                    tp = helper.make_node("Transpose", [rs.output[0]], [cname + "_tp"],
                                          name=cname + "_tp", perm=[2, 0, 3, 1, 4])
                    gathers = []
                    for gi, kind in enumerate(("query", "key", "value")):
                        idx_name = f"qkv_idx_{ctr}_{gi}"
                        g.initializer.append(helper.make_tensor(
                            idx_name, onnx.TensorProto.INT64, dims=[],
                            vals=np.array(gi, dtype=np.int64)))
                        ga = helper.make_node("Gather", [tp.output[0], idx_name],
                                              [f"{cname}_{kind}_g"], name=f"{cname}_{kind}_g",
                                              axis=0)
                        gathers.append(ga)
                    rewire[d["query"][1].output[0]] = gathers[0].output[0]
                    rewire[d["value"][1].output[0]] = gathers[2].output[0]
                    # k^T: gather -> transpose(0,1,3,2) -> [1,12,64,128]
                    kt = helper.make_node("Transpose", [gathers[1].output[0]],
                                          [f"{cname}_kt"], name=cname + "_kt", perm=[0, 1, 3, 2])
                    rewire[d["key"][1].output[0]] = kt.output[0]
                    for kind in ("query", "key", "value"):
                        deleted.add(id(d[kind][0]))
                        deleted.add(id(d[kind][1]))
                    final.append(cat)
                    final.append(rs)
                    final.append(tp)
                    for ga in gathers:
                        final.append(ga)
                    final.append(kt)
                    ctr += 1
                    break

    if id(n) in deleted:
        continue
    final.append(n)

print("layers restructured:", ctr)
assert ctr == 12
del g.node[:]
g.node.extend(final)
onnx.checker.check_model(m)
onnx.save(m, OUT)
print("saved", OUT)

import onnxruntime as ort

rng = np.random.default_rng(3)
x = rng.standard_normal((1, 128, 128)).astype(np.float32)
ref = ort.InferenceSession(
    r"C:\Users\Arnaud\Desktop\ugen300\custom_models\_downloads\kokoro_full\kokoro_enc_cpu.onnx",
    providers=["CPUExecutionProvider"]).run(
    None, {"/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0": x,
           "input_ids": np.zeros((1, 128), dtype=np.int64)})[0].reshape(-1)
got = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"]).run(None, {"hidden": x})[0].reshape(-1)
cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got)))
print("cos vs reference:", round(cos, 6))
assert cos > 0.999
print("RESTRUCTURE OK")
