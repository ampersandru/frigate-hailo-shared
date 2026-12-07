"""Experimental Model Zoo LPR and CLIP math and downloads, without SDK imports."""

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from frigate.util.hailo_model_download import download_pinned

ASSETS = json.loads(
    Path(__file__).with_name("hailo_experimental_assets.json").read_text()
)


def fetch_asset(directory: Path, name: str) -> Path:
    """Download only pinned official assets, never arbitrary URLs from config."""
    spec = ASSETS[name]
    target = directory / name
    download_pinned(
        str(target), spec["url"], spec["sha256"], name, spec["bytes"] + 1024
    )
    return target


def normalize_embedding(vector: np.ndarray) -> np.ndarray:
    """Normalize a 512-D CLIP vector and zero-pad for the existing 768-D index."""
    vector = np.asarray(vector, np.float32).reshape(-1)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError("Expected finite 512-element CLIP embedding")
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        raise ValueError("Zero CLIP embedding")
    return np.pad(vector / norm, (0, 256)).astype(np.float32)


def clip_image_pixels(image: bytes | Image.Image) -> np.ndarray:
    """Resize the short side and center-crop RGB for the baked CLIP encoder."""
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    image = image.convert("RGB")
    width, height = image.size
    if min(width, height) <= 0:
        raise ValueError("Empty CLIP image")
    scale = 224 / min(width, height)
    image = image.resize(
        (int(width * scale), int(height * scale)), Image.Resampling.BICUBIC
    )
    left, top = (image.width - 224) // 2, (image.height - 224) // 2
    return np.asarray(image.crop((left, top, left + 224, top + 224)), np.uint8).copy()


def decode_lprnet(output: np.ndarray) -> tuple[str, list[float]]:
    """Use Model Zoo's height mean and blank/repeat CTC rules (digits only)."""
    output = np.asarray(output, np.float32)
    if output.shape not in ((1, 19, 11), (5, 19, 11)) or not np.isfinite(output).all():
        raise ValueError("LPRNet requires finite [1,19,11] or [5,19,11] output")
    logits = output.mean(axis=0)
    probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    ids = logits.argmax(axis=-1)
    previous = 10
    text, scores = [], []
    for step, token in enumerate(ids):
        if token != 10 and token != previous:
            text.append(str(token))
            scores.append(float(probabilities[step, token]))
        previous = token
    return "".join(text), scores


def lpr_pixels(bgr: np.ndarray) -> np.ndarray:
    """Resize a plate crop to the Model Zoo's RGB 75x300 input."""
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        raise ValueError("Expected nonempty uint8 BGR plate crop")
    return cv2.cvtColor(
        cv2.resize(bgr, (300, 75), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB
    )
