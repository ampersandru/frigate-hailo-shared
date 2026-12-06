"""Compile an approved prepared ONNX or parsed HAR with explicit calibration."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np


def file_digest(path: Path) -> str:
    """Hash large input files without duplicating them in memory."""
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def load_calibration(path: Path, size: int) -> np.ndarray:
    """Reject implicit layout or normalization changes before SDK optimization."""
    data = np.load(path, allow_pickle=False)
    if (
        data.dtype != np.uint8
        or data.ndim != 4
        or data.shape[1:] != (size, size, 3)
        or not len(data)
    ):
        raise ValueError(
            f"Expected nonempty RGB uint8 NHWC calibration [N,{size},{size},3]"
        )
    return data


def main() -> None:
    """Save compilation artifacts and provenance without relying on runner.hef."""
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--onnx", type=Path)
    sources.add_argument("--har", type=Path)
    parser.add_argument("--network", default="bird_species")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument(
        "--input-size", choices=(112, 224, 640), type=int, required=True
    )
    parser.add_argument("--model-script", type=Path)
    parser.add_argument("--hw-arch", choices=("hailo8", "hailo8l"), default="hailo8")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = load_calibration(args.calibration, args.input_size)
    from hailo_sdk_client import ClientRunner

    if args.har:
        runner = ClientRunner(hw_arch=args.hw_arch, har=str(args.har))
    else:
        runner = ClientRunner(hw_arch=args.hw_arch)
        runner.translate_onnx_model(str(args.onnx), net_name=args.network)
    layers = runner.get_hn_model().get_input_layers()
    shapes = [list(layer.output_shape) for layer in layers]
    if len(shapes) != 1 or tuple(shapes[0][-3:]) != (
        args.input_size,
        args.input_size,
        3,
    ):
        raise ValueError(
            f"Parsed SDK input is {shapes}; confirm the input layout before calibration"
        )
    if args.model_script:
        runner.load_model_script(args.model_script.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner.save_har(str(args.output.with_suffix(".parsed.har")))
    runner.optimize(data)
    runner.save_har(str(args.output.with_suffix(".quantized.har")))
    hef = runner.compile()
    args.output.write_bytes(hef)
    source = args.onnx or args.har
    try:
        version = importlib.metadata.version("hailo_dataflow_compiler")
    except importlib.metadata.PackageNotFoundError:
        version = "record from SDK installation"
    report = {
        "source": source.name,
        "source_sha256": file_digest(source),
        "hef": args.output.name,
        "hef_sha256": hashlib.sha256(hef).hexdigest(),
        "hw_arch": args.hw_arch,
        "compiler": version,
        "sdk_input_shapes": shapes,
        "calibration_shape": list(data.shape),
        "calibration_dtype": str(data.dtype),
        "calibration_sha256": file_digest(args.calibration),
        "model_script_sha256": hashlib.sha256(
            args.model_script.read_bytes()
        ).hexdigest()
        if args.model_script
        else None,
        "accuracy_verified": False,
        "hardware_inference_verified": False,
    }
    args.output.with_suffix(".build.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
