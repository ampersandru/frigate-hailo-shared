#!/usr/bin/env python3
"""Bake the v5 input contract into the dequantized bird ONNX:
   new input: uint8 NHWC [1,224,224,3] raw 0-255
   -> Cast float -> (x-128)*0.0078125  (native tflite input quant: scale=1/128 zp=128)
   -> Transpose NHWC->CHW -> feed existing graph (expects [1,3,224,224] float).
   Also globally sanitize node+tensor names to flat underscores (DFC Pitfall 1).
"""
import onnx, re, sys
from onnx import helper, TensorProto, numpy_helper
import numpy as np

SRC = "bird_float.onnx"
DST = "bird_baked_clean.onnx"
m = onnx.load(SRC)
g = m.graph
orig_in = g.input[0].name
orig_in_shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
print("orig graph input:", orig_in, orig_in_shape)  # expect [1,3,224,224]

# --- preprocessing nodes ---
def add_const(name, arr):
    g.initializer.append(numpy_helper.from_array(np.array(arr, dtype=np.float32), name=name))

add_const("pre_sub_128", [128.0])
add_const("pre_mul_scale", [0.0078125])
pre = [
    helper.make_node("Cast", [orig_in], ["pre_f32"], name="pre_cast", to=TensorProto.FLOAT),
    helper.make_node("Sub", ["pre_f32", "pre_sub_128"], ["pre_sub"], name="pre_sub"),
    helper.make_node("Mul", ["pre_sub", "pre_mul_scale"], ["pre_scaled"], name="pre_mul"),
    helper.make_node("Transpose", ["pre_scaled"], ["norm"], name="pre_transpose", perm=[0, 3, 1, 2]),
]
# NOTE: preprocessing consumes orig_in (the uint8 NHWC input we will declare). The
# existing graph body must NOT consume orig_in anymore; its first consumer gets "norm".

# Replace consumers of orig_in (in the ORIGINAL body) with "norm".
# But pre_cast also consumes orig_in -> skip pre nodes.
for n in g.node:
    for i, x in enumerate(n.input):
        if x == orig_in:
            n.input[i] = "norm"

# Insert preprocessing at the front.
nodes = list(pre) + list(g.node)

# --- global name sanitization (nodes + tensors + initializers) ---
def clean(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s)
# build mapping over all tensor names used anywhere
names = set()
for n in nodes:
    names.update(n.input); names.update(n.output)
for init in g.initializer:
    names.add(init.name)
for vi in list(g.input) + list(g.output) + list(g.value_info):
    names.add(vi.name)
names.discard("")
mapping = {n: clean(n) for n in names if n}
# ensure unique
seen = {}
for k, v in list(mapping.items()):
    if v in seen:
        mapping[k] = v + "_" + str(len(seen))
    seen[mapping[k]] = 1

def mp(s):
    return mapping.get(s, s) if s else s

new_nodes = []
for n in nodes:
    nn = helper.make_node(
        n.op_type, [mp(x) for x in n.input], [mp(x) for x in n.output],
        name=clean(n.name), doc_string=n.doc_string,
    )
    for a in n.attribute:
        nn.attribute.append(a)
    new_nodes.append(nn)

# initializers with sanitized names
new_inits = []
for init in g.initializer:
    ni = numpy_helper.to_array(init)
    new_inits.append(numpy_helper.from_array(ni, name=mp(init.name)))

# graph input: uint8 NHWC [1,224,224,3] named orig_in (sanitized)
gin_name = mp(orig_in)
gin = helper.make_tensor_value_info(gin_name, TensorProto.UINT8, [1, 224, 224, 3])
# graph output: the logits (float [1,965])
gout = []
for o in g.output:
    gout.append(helper.make_tensor_value_info(mp(o.name), TensorProto.FLOAT,
                 [d.dim_value for d in o.type.tensor_type.shape.dim]))

newg = helper.make_graph(new_nodes, "bird_species", [gin], gout, initializer=new_inits)
newm = helper.make_model(newg, opset_imports=list(m.opset_import))
newm.ir_version = m.ir_version
onnx.checker.check_model(newm)
onnx.save(newm, DST)
print("WROTE", DST, "input=", gin_name, "out=", [o.name for o in gout])
