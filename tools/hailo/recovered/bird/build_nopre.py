#!/usr/bin/env python3
"""Variant: strip QDQ + fix Gemm + output logits, but DO NOT bake preprocessing/transpose.
Used only to probe whether DFC auto-converts NCHW->NHWC at the input."""
import onnx, re
from onnx import helper, TensorProto
import onnx.numpy_helper as _nh
import numpy as np

m = onnx.load("bird_float.onnx"); g = m.graph
orig_in = g.input[0].name
q_nodes = {n.name: n for n in g.node if n.op_type == "QuantizeLinear"}
qmap = {}
for n in g.node:
    if n.op_type == "DequantizeLinear":
        qn = next((q for q in q_nodes.values() if n.input[0] in q.output), None)
        if qn: qmap[n.output[0]] = qn.input[0]
drop = {"QuantizeLinear", "DequantizeLinear", "Softmax"}
def remap(x): return qmap.get(x, x)
body = []
for n in g.node:
    if n.op_type in drop: continue
    nn = helper.make_node(n.op_type, [remap(x) for x in n.input], list(n.output), name=n.name)
    nn.attribute.extend(n.attribute); body.append(nn)
feat_src = next(n.input[0] for n in body if n.op_type == "Gemm")
g.initializer.append(_nh.from_array(np.array([1,1280],dtype=np.int64), name="flat_shape"))
reshape = helper.make_node("Reshape",[feat_src,"flat_shape"],["feat_flat"],name="feat_reshape")
for n in body:
    if n.op_type=="Gemm": n.input[0]="feat_flat"; logits_out=n.output[0]
prod_idx=next(i for i,n in enumerate(body) if feat_src in n.output); body.insert(prod_idx+1, reshape)
nodes = body
names=set()
for n in nodes: names.update(n.input); names.update(n.output)
for init in g.initializer: names.add(init.name)
def clean(s): return re.sub(r"[^A-Za-z0-9_]","_",s)
mapping={}
for nm in sorted(names):
    if not nm: continue
    c=clean(nm)
    if c in mapping.values(): c+="_u"+str(len(mapping))
    mapping[nm]=c
def mp(s): return mapping.get(s,s) if s else s
new_nodes=[]
for n in nodes:
    nn=helper.make_node(n.op_type,[mp(x) for x in n.input],[mp(x) for x in n.output],name=clean(n.name))
    nn.attribute.extend(n.attribute); new_nodes.append(nn)
new_inits=[_nh.from_array(_nh.to_array(i),name=mp(i.name)) for i in g.initializer]
gin=helper.make_tensor_value_info(mp(orig_in),TensorProto.FLOAT,[1,3,224,224])
gout=helper.make_tensor_value_info(mp(logits_out),TensorProto.FLOAT,[1,965])
newg=helper.make_graph(new_nodes,"bird_nopre",[gin],[gout],initializer=new_inits)
newm=helper.make_model(newg,opset_imports=list(m.opset_import)); newm.ir_version=m.ir_version
onnx.checker.check_model(newm); onnx.save(newm,"bird_nopre.onnx")
print("WROTE bird_nopre.onnx in=",mp(orig_in),"out=",mp(logits_out))
