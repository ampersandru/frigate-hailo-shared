"""Experimental DB and PP-OCRv6 adapters for Frigate's native LPR pipeline."""

import json
import logging
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from frigate.util.hailo_mps import MPSModel

logger = logging.getLogger(__name__)


def save_text_debug(prefix: Path, image, output=None, details=None):
    """Best-effort opt-in evidence before postprocessing can reject all boxes."""
    try:
        pixels, (nh, nw) = letterbox(image, 640)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(prefix) + "_input.png", image):
            raise OSError("Unable to write LPR debug crop")
        np.save(str(prefix) + "_input.npy", pixels, allow_pickle=False)
        summary = {
            "image_shape": list(image.shape),
            "model_input_shape": list(pixels.shape),
            "resized_shape": [nh, nw],
            "padding": "top-left content, zero padding",
            "channel_order": "BGR",
            **(details or {}),
        }
        if output is not None:
            np.save(str(prefix) + "_probability.npy", output, allow_pickle=False)
            cv2.imwrite(
                str(prefix) + "_probability.png",
                (output.clip(0, 1) * 255).astype(np.uint8),
            )
            summary.update(
                output_shape=list(output.shape),
                probability_min=float(output.min()),
                probability_max=float(output.max()),
                probability_mean=float(output.mean()),
            )
        Path(str(prefix) + "_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError, cv2.error):
        logger.warning("Unable to save Hailo LPR text diagnostic", exc_info=True)


def image_u8(image: np.ndarray) -> np.ndarray:
    """Reject empty or incompatible images before native inference."""
    if (
        image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ValueError("Hailo LPR expects a nonempty uint8 BGR image")
    return image


def letterbox(image: np.ndarray, size: int):
    """Top-left letterbox with actual resized dimensions for inverse mapping."""
    image_u8(image)
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = np.zeros((size, size, 3), np.uint8)
    canvas[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, (nh, nw)


def recognition_input(image: np.ndarray, enhancement: int = 0) -> np.ndarray:
    """Use Model Zoo's 48px aspect resize and raw 128 right padding."""
    image_u8(image)
    if enhancement:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if enhancement > 3:
            gray = cv2.bilateralFilter(
                gray, 5 + enhancement, 10 * enhancement, 10 * enhancement
            )
            gray = cv2.filter2D(
                gray, -1, np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
            )
        gray = cv2.createCLAHE(
            clipLimit=2 if enhancement > 5 else 1.5, tileGridSize=(8, 4)
        ).apply(gray)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    nw = min(int(48 * w / h) + 1, 320)
    canvas = np.full((48, 320, 3), 128, np.uint8)
    canvas[:, :nw] = cv2.resize(image, (nw, 48))
    return canvas


def load_characters(path: str) -> list[str]:
    """Load ordered Unicode/byte labels without permitting pickle execution."""
    source = Path(path)
    if source.suffix.lower() == ".npz":
        with np.load(source, allow_pickle=False) as data:
            labels = data["dictionary"]
            if labels.ndim != 1 or labels.dtype.kind not in "SU":
                raise ValueError("Dictionary must be a one-dimensional string array")
            labels = labels.tolist()
    else:
        labels = source.read_text(encoding="utf-8").splitlines()
    characters = [x.decode("utf-8") if isinstance(x, bytes) else x for x in labels]
    if not 1 <= len(characters) <= 50000 or any(not x for x in characters):
        raise ValueError("LPR character dictionary is empty or has blank entries")
    return characters


def decode_ctc(output: np.ndarray, characters: list[str], kind: str):
    """Preserve blank-separated repeats and return bounded character scores."""
    scores = np.asarray(output, np.float32)
    if scores.ndim == 3 and scores.shape[0] == 1:
        scores = scores[0]
    if (
        scores.ndim != 2
        or scores.shape[0] != 40
        or scores.shape[1] not in (len(characters) + 2, len(characters) + 3)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid PP-OCRv6 output contract")
    if kind == "logits":
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    elif kind != "probabilities" or (scores < 0).any() or (scores > 1.0001).any():
        raise ValueError("Invalid LPR probability output")
    totals = scores.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("LPR output contains an empty probability distribution")
    scores = scores / totals
    indices = scores.argmax(axis=1)
    text, confidence = [], []
    for step, index in enumerate(indices):
        if index in (0, 1) or (step > 0 and index == indices[step - 1]):
            continue
        if index >= len(characters) + 2:
            continue
        text.append(characters[index - 2])
        confidence.append(float(scores[step, index]))
    return "".join(text), confidence


def rectify(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Validate and warp a convex quad, retaining a landscape text crop."""
    image_u8(image)
    points = np.asarray(points, np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("LPR crop requires four finite points")
    hull = cv2.convexHull(points).reshape(-1, 2)
    if len(hull) != 4 or abs(cv2.contourArea(hull)) < 4:
        raise ValueError("Degenerate LPR quadrilateral")
    # Sort a convex cycle, then start at its upper-left corner.
    center = hull.mean(axis=0)
    angles = np.arctan2(hull[:, 1] - center[1], hull[:, 0] - center[0])
    quad = hull[np.argsort(angles)]
    quad = np.roll(quad, -int(quad.sum(axis=1).argmin()), axis=0)
    width = round(
        max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3]))
    )
    height = round(
        max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1]))
    )
    if min(width, height) < 2 or max(width, height) > 16384:
        raise ValueError("Invalid LPR crop extent")
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32
    )
    crop = cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(quad, target),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE) if height > width else crop


def decode_plate(outputs: dict[str, np.ndarray], resized, original, threshold):
    """Decode six raw single-class YOLO DFL heads and inverse-map the best box."""
    maps = {tuple(value.shape): value for value in outputs.values()}
    best, best_score = None, threshold
    for size in (32, 16, 8):
        logits = maps[(size, size, 1)][:, :, 0]
        scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        score = float(scores[row, col])
        if score < best_score:
            continue
        bins = maps[(size, size, 64)][row, col].reshape(4, 16)
        weights = np.exp(bins - bins.max(axis=1, keepdims=True))
        distances = (weights / weights.sum(axis=1, keepdims=True)) @ np.arange(16)
        stride = 256 / size
        left, top, right, bottom = distances * stride
        x, y = (col + 0.5) * stride, (row + 0.5) * stride
        best = np.array([x - left, y - top, x + right, y + bottom])
        best_score = score
    if best is None:
        return None
    nh, nw = resized
    h, w = original[:2]
    best *= np.array([w / nw, h / nh, w / nw, h / nh])
    expansion = (best[2:] - best[:2]) * 0.05
    best += np.array([-expansion[0], -expansion[1], expansion[0], expansion[1]])
    best = best.clip(0, [w, h, w, h]).astype(int)
    return tuple(best) if best[2] > best[0] and best[3] > best[1] else None


class HailoLPRModels:
    """Own configured OCR service clients; no per-request model loading."""

    def __init__(self, config):
        self.characters = load_characters(config.character_dict)
        self.output_kind = config.recognition_output
        with ExitStack() as stack:
            self.text = MPSModel(config.detection_model, (640, 640, 3), "lpr_text")
            stack.callback(self.text.close)
            self.recognizer = MPSModel(
                config.recognition_model,
                (48, 320, 3),
                "lpr_recognition",
                len(self.characters),
            )
            stack.callback(self.recognizer.close)
            self.plate = None
            if config.plate_model:
                self.plate = MPSModel(config.plate_model, (256, 256, 3), "lpr_plate")
                stack.callback(self.plate.close)
            self.stack = stack.pop_all()

    def detect_text(self, image):
        """Remove padded map rows/columns before native DB inverse mapping."""
        pixels, (nh, nw) = letterbox(image, 640)
        output = next(iter(self.text.run(pixels).values()))[:, :, 0]
        if output.min() < -0.0001 or output.max() > 1.0001:
            raise ValueError("Text detector must emit probabilities, not logits")
        return output[:nh, :nw].clip(0, 1)

    def recognize(self, images, enhancement=0):
        """Return strings and character confidences to native LPR filtering."""
        texts, scores = [], []
        for image in images:
            output = next(
                iter(
                    self.recognizer.run(recognition_input(image, enhancement)).values()
                )
            )
            text, confidence = decode_ctc(output, self.characters, self.output_kind)
            texts.append(text)
            scores.append(confidence)
        return texts, scores

    def detect_plate(self, image, threshold):
        """Use optional raw-head plate HEF in place of native localization."""
        pixels, resized = letterbox(image, 256)
        return decode_plate(self.plate.run(pixels), resized, image.shape, threshold)

    def close(self):
        """Release clients in reverse order without affecting other processes."""
        self.stack.close()
