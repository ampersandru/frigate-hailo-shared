"""Recovered bird conversion, adapted for portable paths and validated graph removal.

Retains all upstream activation and weight QDQ operations. Raw uint8 NHWC
input is normalized once; output is requantized pre-softmax logits.
The audit checked ONNX behavior, not DFC acceptance or hardware execution.
"""

import tempfile
from pathlib import Path

import numpy as np
import onnx
import tflite2onnx
from onnx import TensorProto, helper
from onnx import numpy_helper as nh


def convert(tflite_path: Path, out_path: Path):
    """Preserve QDQ semantics; compilation support must be checked separately."""
    with tempfile.TemporaryDirectory(prefix="bird-convert-") as directory:
        tmp = str(Path(directory) / "converted.onnx")
        tflite2onnx.convert(str(tflite_path), tmp)
        m = onnx.load(tmp)
    g = m.graph

    # Remove only the terminal probability chain, retaining all upstream QDQ.
    softmaxes = [n for n in g.node if n.op_type == "Softmax"]
    if len(softmaxes) != 1:
        raise ValueError("Expected exactly one classifier Softmax")
    softmax = softmaxes[0]
    logits_out = softmax.input[0]
    drop_outputs = set(softmax.output)
    terminal = set(softmax.output)
    for op in ("QuantizeLinear", "DequantizeLinear"):
        matches = [n for n in g.node if n.op_type == op and n.input[0] in terminal]
        if len(matches) != 1:
            raise ValueError("Unexpected terminal probability QDQ chain")
        terminal = set(matches[0].output)
        drop_outputs.update(terminal)
    if g.output[0].name not in terminal:
        raise ValueError("Softmax chain does not lead to graph output")
    body = [n for n in g.node if not set(n.output).intersection(drop_outputs)]

    # 3. explicit flatten before Gemm
    gemm = next(n for n in body if n.op_type == "Gemm")
    feat = gemm.input[0]
    g.initializer.append(
        nh.from_array(np.array([1, 1280], dtype=np.int64), name="flat_shape")
    )
    rs = helper.make_node(
        "Reshape", [feat, "flat_shape"], ["feat_flat"], name="feat_reshape"
    )
    gemm.input[0] = "feat_flat"
    idx = next(i for i, n in enumerate(body) if feat in n.output)
    body.insert(idx + 1, rs)

    # 4. input contract: uint8 NHWC -> Cast -> (x-128)*1/128 -> Transpose -> CHW float
    orig_in = g.input[0].name
    g.initializer.append(
        nh.from_array(np.array([128.0], dtype=np.float32), name="pre_sub_128")
    )
    g.initializer.append(
        nh.from_array(np.array([0.0078125], dtype=np.float32), name="pre_mul_scale")
    )
    pre = [
        helper.make_node(
            "Cast", [orig_in], ["pre_f32"], name="pre_cast", to=TensorProto.FLOAT
        ),
        helper.make_node(
            "Sub", ["pre_f32", "pre_sub_128"], ["pre_sub"], name="pre_sub"
        ),
        helper.make_node(
            "Mul", ["pre_sub", "pre_mul_scale"], ["pre_scaled"], name="pre_mul"
        ),
        helper.make_node(
            "Transpose",
            ["pre_scaled"],
            ["norm"],
            name="pre_transpose",
            perm=[0, 3, 1, 2],
        ),
    ]
    for n in body:
        for i, x in enumerate(n.input):
            if x == orig_in:
                n.input[i] = "norm"
    nodes = pre + body

    # 5. flat name sanitization
    names = set()
    for n in nodes:
        names.update(n.input)
        names.update(n.output)
    for init in g.initializer:
        names.add(init.name)
    names.discard("")
    import re

    def clean(s):
        return re.sub(r"[^A-Za-z0-9_]", "_", s)

    mapping, seen = {}, set()
    for nm in sorted(names):
        c = clean(nm)
        while c in seen:
            c += "_u"
        seen.add(c)
        mapping[nm] = c
    mp = lambda s: mapping.get(s, s) if s else s
    new_nodes = []
    for n in nodes:
        nn = helper.make_node(
            n.op_type,
            [mp(x) for x in n.input],
            [mp(x) for x in n.output],
            name=f"bird_node_{len(new_nodes)}_{n.op_type}",
        )
        nn.attribute.extend(n.attribute)
        new_nodes.append(nn)
    new_inits = [nh.from_array(nh.to_array(i), name=mp(i.name)) for i in g.initializer]
    gin = helper.make_tensor_value_info(
        mp(orig_in), TensorProto.UINT8, [1, 224, 224, 3]
    )
    gout = helper.make_tensor_value_info(mp(logits_out), TensorProto.FLOAT, [1, 965])
    newg = helper.make_graph(
        new_nodes, "bird_species_faithful", [gin], [gout], initializer=new_inits
    )
    newm = helper.make_model(newg, opset_imports=list(m.opset_import))
    newm.ir_version = m.ir_version
    onnx.checker.check_model(newm)
    onnx.save(newm, out_path)
    print(
        f"WROTE {out_path} in={mp(orig_in)}(uint8 NHWC 1,224,224,3) out={mp(logits_out)}(float logits 1,965) nodes={len(new_nodes)}"
    )
