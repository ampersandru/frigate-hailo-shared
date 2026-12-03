"""Prepare fixed-shape LPR candidates without changing Frigate or its worker."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.utils import Extractor

PROFILES = {
    "plate": ("yolov9-256-license-plates.onnx", 256, 256, [0.0] * 3, [255.0] * 3),
    "text": (
        "detection_v5-small.onnx",
        640,
        640,
        [123.675, 116.28, 103.53],
        [58.395, 57.12, 57.375],
    ),
    "orientation": ("classification.onnx", 48, 192, [127.5] * 3, [127.5] * 3),
    "recognition": ("recognition_v4.onnx", 48, 320, [127.5] * 3, [127.5] * 3),
}


def normalize(raw: np.ndarray, profile: str) -> np.ndarray:
    """Apply source-model normalization to an already sized NCHW tensor."""
    _, _, _, mean, std = PROFILES[profile]
    return (
        raw.astype(np.float32) - np.array(mean, np.float32)[None, :, None, None]
    ) / np.array(std, np.float32)[None, :, None, None]


def reference_model(source: Path, profile: str) -> onnx.ModelProto:
    """Fix batch/spatial sizes and expose raw YOLO heads before DFL and NMS."""
    _, height, width, _, _ = PROFILES[profile]
    model = onnx.load(source)
    if len(model.graph.input) != 1:
        raise ValueError("Expected exactly one image input")
    shape = model.graph.input[0].type.tensor_type.shape
    del shape.dim[:]
    for value in (1, 3, height, width):
        shape.dim.add().dim_value = value
    # Clear stale symbolic intermediates before re-inferring the fixed input.
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    if profile == "plate":
        outputs = []
        for stride_index in range(3):
            for branch in (2, 3):
                name = f"/model/model.22/cv{branch}.{stride_index}/cv{branch}.{stride_index}.2/Conv"
                matches = [
                    n
                    for n in model.graph.node
                    if n.name == name and n.op_type == "Conv"
                ]
                if len(matches) != 1:
                    raise ValueError(f"Pinned YOLO head changed: {name}")
                outputs.append(matches[0].output[0])
        model = Extractor(model).extract_model([model.graph.input[0].name], outputs)
    onnx.checker.check_model(model)
    return model


def prepare_model(reference: onnx.ModelProto, profile: str) -> onnx.ModelProto:
    """Bake normalization with a uint8 input and collision-free flat names."""
    model = onnx.ModelProto()
    model.CopyFrom(reference)
    graph = model.graph
    input_name = graph.input[0].name
    _, _, _, mean, std = PROFILES[profile]
    occupied = {x for n in graph.node for x in list(n.input) + list(n.output)}
    occupied.update(x.name for x in graph.initializer)
    prefix = "hailo_lpr_pre_"
    while any(name.startswith(prefix) for name in occupied):
        prefix += "x_"
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == input_name:
                node.input[i] = prefix + "normalized"
    graph.initializer.extend(
        [
            numpy_helper.from_array(
                np.array(mean, np.float32)[None, :, None, None], prefix + "mean"
            ),
            numpy_helper.from_array(
                np.array(std, np.float32)[None, :, None, None], prefix + "std"
            ),
        ]
    )
    nodes = [
        helper.make_node(
            "Cast", [input_name], [prefix + "float"], to=TensorProto.FLOAT
        ),
        helper.make_node(
            "Sub", [prefix + "float", prefix + "mean"], [prefix + "centered"]
        ),
        helper.make_node(
            "Div", [prefix + "centered", prefix + "std"], [prefix + "normalized"]
        ),
    ] + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    graph.input[0].type.tensor_type.elem_type = TensorProto.UINT8
    names = {x for n in graph.node for x in list(n.input) + list(n.output) if x}
    names.update(
        x.name
        for x in list(graph.input)
        + list(graph.output)
        + list(graph.value_info)
        + list(graph.initializer)
    )
    mapping = {
        name: f"t{i}_{re.sub('[^A-Za-z0-9_]', '_', name)}"
        for i, name in enumerate(sorted(names))
    }
    for i, node in enumerate(graph.node):
        node.name = f"node_{i}_{node.op_type}"
        for values in (node.input, node.output):
            for j, name in enumerate(values):
                if name:
                    values[j] = mapping[name]
    for value in (
        list(graph.input)
        + list(graph.output)
        + list(graph.value_info)
        + list(graph.initializer)
    ):
        value.name = mapping[value.name]
    onnx.checker.check_model(model)
    return model


def main() -> None:
    """Save checked candidates and prove preprocessing equivalence on test tensors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("At least one equivalence sample is required")
    import onnxruntime as ort

    filename, height, width, mean, std = PROFILES[args.profile]
    source = args.sources / filename
    reference = reference_model(source, args.profile)
    candidate = prepare_model(reference, args.profile)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sessions = [
        ort.InferenceSession(
            m.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        for m in (reference, candidate)
    ]
    rng = np.random.default_rng(42)
    max_error = 0.0
    for _ in range(args.samples):
        raw = rng.integers(0, 256, (1, 3, height, width), dtype=np.uint8)
        outputs = [
            s.run(None, {s.get_inputs()[0].name: x})
            for s, x in zip(sessions, (normalize(raw, args.profile), raw), strict=True)
        ]
        for a, b in zip(*outputs, strict=True):
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("Nonfinite model output")
            np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
            max_error = max(max_error, float(np.max(np.abs(a - b))))
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"{args.profile}.onnx"
    if target.exists():
        raise FileExistsError(target)
    onnx.save(candidate, target)
    report = {
        "profile": args.profile,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "input_shape_nchw": [1, 3, height, width],
        "sdk_calibration_shape_nhwc": [height, width, 3],
        "input_dtype": "uint8",
        "mean": mean,
        "std": std,
        "channel_order": "unchanged from caller; match native Frigate LPR tensors",
        "outputs": [
            {"name": o.name, "shape": o.shape} for o in sessions[1].get_outputs()
        ],
        "equivalence_samples": args.samples,
        "max_abs_error": max_error,
        "equivalence_scope": "synthetic fixed-shape normalized-source vs baked-input; raw heads only for plate",
        "accuracy_verified": False,
        "dfc_parse_verified": False,
        "hardware_verified": False,
    }
    target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
