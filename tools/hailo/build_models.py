"""Download hash-pinned public sources and prepare models without deploying them."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

SOURCES = {
    "face": (
        "https://github.com/NickM-27/facenet-onnx/releases/download/v1.0/arcface.onnx",
        "ec639a0429b4819130d1405a2d3b38beaa4cc4a6c5bd9cf48b94fdf65461de83",
        "arcface.onnx",
    ),
    "bird": (
        (
            "https://raw.githubusercontent.com/google-coral/test_data/master/"
            "mobilenet_v2_1.0_224_inat_bird_quant.tflite"
        ),
        "350fcd8cf1df1560060d464595dfed8b174b05792788052896004848d9ad04f9",
        "bird.tflite",
    ),
    "labels": (
        (
            "https://raw.githubusercontent.com/google-coral/test_data/master/"
            "inat_bird_labels.txt"
        ),
        "a16108dfe3f8daff015b87a97ab6a17e717b9b1bccd719f6d8f747746d7b9277",
        "birdmap.txt",
    ),
}


def fetch_checked(directory: Path, source: tuple[str, str, str]) -> Path:
    """Never reuse or prepare an unrecognized source file."""
    url, expected, name = source
    path = directory / name
    if not path.exists():
        request = urllib.request.Request(
            url, headers={"User-Agent": "frigate-model-builder"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Download hash mismatch: {url}")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source hash mismatch: {path}")
    return path


def main() -> None:
    """Prepare source graphs only; SDK and hardware gates remain explicit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("face", "bird"), required=True)
    parser.add_argument("--output", type=Path, default=Path(".hailo-build/output"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = fetch_checked(args.output, SOURCES[args.model])
    output = args.output / f"{args.model}.prepared.onnx"
    if args.model == "bird":
        from convert_bird import convert

        fetch_checked(args.output, SOURCES["labels"])
        convert(source, output)
    else:
        import onnx
        from prepare_face import prepare_model

        onnx.save(prepare_model(onnx.load(source)), output)
    report = {
        "source_url": SOURCES[args.model][0],
        "source_sha256": SOURCES[args.model][1],
        "prepared_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "compiled": False,
        "hardware_verified": False,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
