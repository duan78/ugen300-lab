"""
fix_onnx_for_dfc.py - two mechanical rewrites that bring an export to the exact form the
Dataflow Compiler fuser expects (the zoo's deit_tiny has this shape):

  1. inline Constant nodes into graph initializers (deit: every shape/index/scale constant is
     an initializer; the fuser's pattern match keys on initializer inputs)
  2. drop no-op Cast nodes (everything is float32; deit has none)

Usage: python fix_onnx_for_dfc.py <in.onnx> <out.onnx>
"""
import sys

import onnx
from onnx import AttributeProto, TensorProto, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src, load_external_data=False)
g = m.graph

n_const = n_cast = 0
drop = []
for n in g.node:
    if n.op_type == "Constant":
        val = next(a for a in n.attribute if a.name == "value")
        arr = numpy_helper.to_array(val.t)
        g.initializer.append(numpy_helper.from_array(arr, n.output[0]))
        drop.append(n)
        n_const += 1
    elif n.op_type == "Cast" and n.attribute[0].i in (TensorProto.FLOAT, TensorProto.FLOAT16):
        inp = n.input[0]
        for n2 in g.node:
            n2.input[:] = [inp if i == n.output[0] else i for i in n2.input]
        for o in g.output:
            if o.name == n.output[0]:
                o.name = inp
        drop.append(n)
        n_cast += 1
for n in drop:
    g.node.remove(n)
onnx.save(m, dst)
print(f"fixed: {n_const} constants -> initializers, {n_cast} casts removed; saved {dst}")
