"""Parse an experimental LPR candidate; compile only with explicit calibration."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def load_calibration(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    """Reject normalized, empty, or wrong-layout data for baked-input graphs."""
    data = np.load(path, allow_pickle=False)
    if (
        data.dtype != np.uint8
        or data.ndim != 4
        or tuple(data.shape[1:]) != shape
        or len(data) < 1
    ):
        raise ValueError(
            f"Expected raw uint8 calibration [N,{','.join(map(str, shape))}]"
        )
    return data


def main() -> None:
    """Save parsed/quantized HARs, compiler bytes, and separate stage status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--stage", choices=("parse", "compile"), default="parse")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--hw-arch", choices=("hailo8", "hailo8l"), default="hailo8")
    args = parser.parse_args()
    if args.stage == "compile" and not args.calibration:
        parser.error("--stage compile requires representative --calibration")
    spec = json.loads(args.onnx.with_suffix(".json").read_text())
    if hashlib.sha256(args.onnx.read_bytes()).hexdigest() != spec["onnx_sha256"]:
        raise ValueError("Candidate does not match its preparation report")
    from hailo_sdk_client import ClientRunner

    args.output.mkdir(parents=True, exist_ok=False)
    runner = ClientRunner(hw_arch=args.hw_arch)
    runner.translate_onnx_model(str(args.onnx), net_name=f"lpr_{spec['profile']}")
    shapes = [
        list(layer.output_shape) for layer in runner.get_hn_model().get_input_layers()
    ]
    expected = tuple(spec["sdk_calibration_shape_nhwc"])
    if len(shapes) != 1 or tuple(shapes[0][-3:]) != expected:
        raise ValueError(f"SDK input {shapes} differs from expected NHWC {expected}")
    runner.save_har(str(args.output / "parsed.har"))
    report = {
        "profile": spec["profile"],
        "hw_arch": args.hw_arch,
        "onnx_sha256": spec["onnx_sha256"],
        "sdk_input_shapes": shapes,
        "parse_passed": True,
        "compile_passed": False,
        "hardware_verified": False,
        "accuracy_verified": False,
    }
    (args.output / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.stage == "compile":
        data = load_calibration(args.calibration, expected)
        runner.optimize(data)
        runner.save_har(str(args.output / "quantized.har"))
        hef = runner.compile()
        target = args.output / f"lpr_{spec['profile']}.hef"
        target.write_bytes(hef)
        report.update(
            {
                "compile_passed": True,
                "hef_sha256": hashlib.sha256(hef).hexdigest(),
                "calibration_shape": list(data.shape),
                "calibration_sha256": hashlib.sha256(
                    args.calibration.read_bytes()
                ).hexdigest(),
            }
        )
        (args.output / "build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
