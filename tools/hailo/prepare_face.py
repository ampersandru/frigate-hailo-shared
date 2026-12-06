"""Bake the baseline ArcFace pixel normalization into a checked ONNX graph."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BASELINE_SHA256 = "ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83"


def prepare_model(model):
    """Preserve NCHW channel order and normalize raw float pixels once."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    result = onnx.ModelProto()
    result.CopyFrom(model)
    if len(result.graph.input) != 1:
        raise ValueError("Expected one ArcFace image input")
    image = result.graph.input[0]
    shape = [d.dim_value for d in image.type.tensor_type.shape.dim]
    if (
        image.type.tensor_type.elem_type != TensorProto.FLOAT
        or len(shape) != 4
        or shape[1:] != [3, 112, 112]
    ):
        raise ValueError("Expected float NCHW [N,3,112,112] baseline ArcFace")
    occupied = {x for n in result.graph.node for x in list(n.input) + list(n.output)}
    occupied.update(i.name for i in result.graph.initializer)
    prefix = "hailo_arcface_pre_"
    while any(name.startswith(prefix) for name in occupied):
        prefix += "x_"
    for node in result.graph.node:
        for index, value in enumerate(node.input):
            if value == image.name:
                node.input[index] = prefix + "normalized"
    result.graph.initializer.extend(
        [
            numpy_helper.from_array(
                np.array(127.5, dtype=np.float32), prefix + "divisor"
            ),
            numpy_helper.from_array(np.array(1.0, dtype=np.float32), prefix + "offset"),
        ]
    )
    nodes = [
        helper.make_node("Div", [image.name, prefix + "divisor"], [prefix + "scaled"]),
        helper.make_node(
            "Sub", [prefix + "scaled", prefix + "offset"], [prefix + "normalized"]
        ),
    ] + list(result.graph.node)
    del result.graph.node[:]
    result.graph.node.extend(nodes)
    for index, node in enumerate(result.graph.node):
        node.name = f"arcface_node_{index}_{node.op_type}"
    onnx.checker.check_model(result)
    return result


def main() -> None:
    """Write a new prepared model only after checking the source identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if digest != BASELINE_SHA256:
        raise ValueError("Source hash does not match the supported baseline ArcFace")
    if args.output.exists():
        raise FileExistsError(args.output)
    import onnx

    result = prepare_model(onnx.load(args.source))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(result, args.output)
    args.output.with_suffix(".prepare.json").write_text(
        json.dumps(
            {
                "source_sha256": digest,
                "prepared_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                "onnx_input": "float32 NCHW raw pixels, 0..255",
                "normalization": "pixels / 127.5 - 1",
                "sdk_calibration": "uint8 NHWC RGB, [N,112,112,3]",
                "hardware_verified": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
