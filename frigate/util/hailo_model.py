"""Validate shared Hailo object models without opening the device."""

import hashlib
import json
import re
from pathlib import Path


def tensor_contract(spec: dict) -> str:
    """Identify a manifest's tensor semantics as well as its model bytes."""
    return hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def validate_tensor_spec(name: str, spec: dict) -> None:
    """Require explicit static IO contracts for optional enrichment models."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) or spec.get("kind") != "tensor":
        raise ValueError("Additional models require a named tensor contract")
    shape = spec.get("input_shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or shape[2] != 3
        or any(type(value) is not int or value <= 0 for value in shape)
        or shape[0] * shape[1] * 3 * 4 > 15 * 1024**2
        or spec.get("input_dtype") != "uint8"
        or shape != [224, 224, 3]
        or type(spec.get("enabled", True)) is not bool
        or not re.fullmatch(r"[a-f0-9]{64}", spec.get("sha256", ""))
    ):
        raise ValueError("Invalid tensor model shape, dtype, loading flag, or SHA256")
    if (
        not isinstance(spec.get("labels"), list)
        or not spec["labels"]
        or any(not isinstance(label, str) or not label for label in spec["labels"])
        or spec.get("output_kind") not in ("probabilities", "logits")
    ):
        raise ValueError("Classifier models require ordered labels and output kind")


def file_sha256(path: str | Path) -> str:
    """Hash model files without loading a large HEF into memory."""
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def plus_detector_type(detector: str | None) -> str | None:
    """Use the official Hailo artifact compatibility for the shared transport."""
    return "hailo8l" if detector == "hailo_shared" else detector


def cached_plus_model(cache: Path, selection: dict) -> dict:
    """Resolve a previously downloaded Hailo Frigate+ artifact, without network IO."""
    model_id = selection.get("plus_id")
    if not isinstance(model_id, str) or not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,128}", model_id
    ):
        raise ValueError("Invalid Frigate+ model ID")
    path = cache / model_id
    info_path = cache / (model_id + ".json")
    for item in (path, info_path):
        if not item.is_file() or item.resolve().parent != cache.resolve():
            raise ValueError("Frigate+ model and metadata must be in the shared cache")
    info = json.loads(info_path.read_text())
    if "hailo8l" not in info.get("supportedDetectors", []):
        raise ValueError("Request a Frigate+ model built for your Hailo hardware")
    width, height = info.get("width"), info.get("height")
    if (width, height) not in ((320, 320), (640, 640)):
        raise ValueError("Shared Hailo supports 320 or 640 square object models")
    if (
        info.get("inputShape") != "nhwc"
        or info.get("pixelFormat") != "rgb"
        or info.get("inputDataType", "int") != "int"
    ):
        raise ValueError("Shared Hailo requires RGB NHWC uint8 Frigate+ models")
    labels = info.get("labelMap")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("Frigate+ model metadata must include its label map")
    if any(
        not str(key).isdigit() or not isinstance(value, str)
        for key, value in labels.items()
    ):
        raise ValueError("Invalid Frigate+ label map")
    digest, metadata_digest = file_sha256(path), file_sha256(info_path)
    if digest != selection.get("sha256") or metadata_digest != selection.get(
        "metadata_sha256"
    ):
        raise ValueError("Frigate+ model or metadata hash differs between containers")
    return {
        "path": str(path),
        "sha256": digest,
        "metadata_sha256": metadata_digest,
        "plus_id": model_id,
        "input_shape": [height, width, 3],
        "label_count": max(map(int, labels)) + 1,
    }
