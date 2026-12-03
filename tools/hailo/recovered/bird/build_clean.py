#!/usr/bin/env python3
"""Turn the tflite2onnx fake-quant graph into a clean float ONNX with the v5 contract:
   - strip all QuantizeLinear/DequantizeLinear fake-quant pairs (identity)
   - insert Reshape [1,1280,1,1] -> [1,1280] before the classifier Gemm (missing flatten)
   - output PRE-SOFTMAX logits (drop Softmax + trailing QDQ)
   - prepend uint8 NHWC [1,224,224,3] -> Cast -> (x-128)*0.0078125 -> Transpose->CHW
   - global flat-name sanitization
"""
import onnx, re
from onnx import helper, TensorProto
from onnx import numpy_helper as nh
import numpy as np

m = onnx.load("bird_float.onnx")
g = m.graph
orig_in = g.input[0].name

# ---- 1. QDQ removal map: for each DequantizeLinear whose input is a QuantizeLinear output,
#         map dq.output -> q.input (the real pre-quant float / weight initializer).
qdq_outs = set()
qmap = {}
q_nodes = {n.name: n for n in g.node if n.op_type == "QuantizeLinear"}
for n in g.node:
    if n.op_type == "DequantizeLinear":
        src = n.input[0]
        # find the QuantizeLinear that produced src
        qn = next((q for q in q_nodes.values() if src in q.output), None)
        if qn is not None:
            qmap[n.output[0]] = qn.input[0]
            qdq_outs.add(n.output[0]); qdq_outs.add(qn.output[0])
drop = {"QuantizeLinear", "DequantizeLinear"}

def remap(x):
    return qmap.get(x, x)

body = []
for n in g.node:
    if n.op_type in drop:
        continue
    if n.op_type == "Softmax":
        continue  # drop softmax; we output logits
    nn = helper.make_node(n.op_type, [remap(x) for x in n.input], list(n.output), name=n.name)
    nn.attribute.extend(n.attribute)
    body.append(nn)

# ---- 2. locate Gemm and insert Reshape before it
feat_src = None
for n in body:
    if n.op_type == "Gemm":
        feat_src = n.input[0]  # now the real AvgPool output (QDQ stripped)
        break
assert feat_src, "no Gemm"
import onnx.numpy_helper as _nh
flat_shape = _nh.from_array(np.array([1, 1280], dtype=np.int64), name="flat_shape")
g.initializer.append(flat_shape)
reshape = helper.make_node("Reshape", [feat_src, "flat_shape"], ["feat_flat"], name="feat_reshape")

# logits tensor = Gemm output (pre-softmax). find it
logits_out = None
for idx, n in enumerate(body):
    if n.op_type == "Gemm":
        n.input[0] = "feat_flat"
        logits_out = n.output[0]
assert logits_out
# insert reshape right after the node that produces feat_src (topological order)
prod_idx = next(i for i, n in enumerate(body) if feat_src in n.output)
body.insert(prod_idx + 1, reshape)

# ---- 3. preprocessing: uint8 NHWC -> norm CHW
g.initializer.append(_nh.from_array(np.array([128.0], dtype=np.float32), name="pre_sub_128"))
g.initializer.append(_nh.from_array(np.array([0.0078125], dtype=np.float32), name="pre_mul_scale"))
pre = [
    helper.make_node("Cast", [orig_in], ["pre_f32"], name="pre_cast", to=TensorProto.FLOAT),
    helper.make_node("Sub", ["pre_f32", "pre_sub_128"], ["pre_sub"], name="pre_sub"),
    helper.make_node("Mul", ["pre_sub", "pre_mul_scale"], ["pre_scaled"], name="pre_mul"),
    helper.make_node("Transpose", ["pre_scaled"], ["norm"], name="pre_transpose", perm=[0, 3, 1, 2]),
]
# point body consumers of orig_in -> norm
for n in body:
    for i, x in enumerate(n.input):
        if x == orig_in:
            n.input[i] = "norm"

nodes = pre + body

# ---- 4. global rename (nodes + all tensors + initializers)
names = set()
for n in nodes:
    names.update(n.input); names.update(n.output)
for init in g.initializer:
    names.add(init.name)
def clean(s): return re.sub(r"[^A-Za-z0-9_]", "_", s)
mapping = {}
for nm in sorted(names):
    if not nm: continue
    c = clean(nm)
    if c in mapping.values(): c = c + "_u" + str(len(mapping))
    mapping[nm] = c
def mp(s): return mapping.get(s, s) if s else s

new_nodes = []
for n in nodes:
    nn = helper.make_node(n.op_type, [mp(x) for x in n.input], [mp(x) for x in n.output], name=clean(n.name))
    nn.attribute.extend(n.attribute)
    new_nodes.append(nn)
new_inits = [ _nh.from_array(_nh.to_array(init), name=mp(init.name)) for init in g.initializer ]

gin = helper.make_tensor_value_info(mp(orig_in), TensorProto.UINT8, [1, 224, 224, 3])
gout = helper.make_tensor_value_info(mp(logits_out), TensorProto.FLOAT, [1, 965])
newg = helper.make_graph(new_nodes, "bird_species", [gin], [gout], initializer=new_inits)
newm = helper.make_model(newg, opset_imports=list(m.opset_import)); newm.ir_version = m.ir_version
onnx.checker.check_model(newm)
onnx.save(newm, "bird_clean.onnx")
print("WROTE bird_clean.onnx  in=", mp(orig_in), " out=", mp(logits_out), "nodes=", len(new_nodes))
