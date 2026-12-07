"""Frigate face and bird model adapters using the vendor HailoRT service."""

from pathlib import Path

import numpy as np

from frigate.util.hailo_face import decode_scrfd, prepare_scrfd, restore_scrfd
from frigate.util.hailo_model_download import (
    ensure_bird_model,
    ensure_mobilefacenet_model,
    ensure_r50_model,
    ensure_scrfd_model,
)
from frigate.util.hailo_mps import MPSModel


class HailoFaceModels:
    """Keep SCRFD and the encoder configured without a custom inference server."""

    def __init__(self, config):
        ensure_scrfd_model(config.detection_model)
        ensure_r50_model(
            config.recognition_model,
            getattr(config, "recognition_model_type", "arcface_r100"),
        )
        ensure_mobilefacenet_model(
            config.recognition_model,
            getattr(config, "recognition_model_type", "arcface_r100"),
        )
        self.detector = MPSModel(config.detection_model, (640, 640, 3), "scrfd")
        try:
            self.encoder = MPSModel(
                config.recognition_model, (112, 112, 3), "embedding"
            )
        except Exception:
            self.detector.close()
            raise

    def detect(self, image: np.ndarray, threshold: float) -> np.ndarray:
        """Decode both anchor slots and retry a smaller content canvas if needed."""
        for content_size in (640, 320):
            pixels, resized = prepare_scrfd(image, content_size)
            outputs = self.detector.run(pixels)
            faces = restore_scrfd(
                decode_scrfd(list(outputs.values()), threshold), image.shape, resized
            )
            if len(faces):
                return faces
        return np.empty((0, 15), np.float32)

    def embedding(self, rgb: np.ndarray) -> np.ndarray:
        """Return the dequantized face vector in the encoder's own space."""
        return next(iter(self.encoder.run(rgb).values())).reshape(-1)

    def close(self):
        """Release each configured model's service client."""
        self.encoder.close()
        self.detector.close()


class HailoBirdInterpreter:
    """Expose the native bird interpreter interface around a service-backed HEF."""

    def __init__(self, config):
        ensure_bird_model(config.model, config.labelmap, config.output_kind)
        self.labels = []
        for line in Path(config.labelmap).read_text(encoding="utf-8").splitlines():
            label = line.strip()
            if not label:
                raise ValueError("Blank bird label would change class ordering")
            start, end = label.find("("), label.find(")")
            self.labels.append(
                label[start + 1 : end] if start >= 0 and end > start else label
            )
        self.model = MPSModel(config.model, (224, 224, 3), "bird", len(self.labels))
        self.output_kind = config.output_kind
        self.input = None
        self.output = None

    def get_input_details(self):
        """Describe the existing uint8 batch-one input slot."""
        return [{"index": 0, "shape": np.array([1, 224, 224, 3]), "dtype": np.uint8}]

    def get_output_details(self):
        """Describe probabilities in source label order."""
        return [
            {"index": 0, "shape": np.array([1, len(self.labels)]), "dtype": np.float32}
        ]

    def set_tensor(self, index: int, image: np.ndarray):
        """Reject malformed tensors before changing hardware buffers."""
        if index != 0 or image.dtype != np.uint8 or image.shape != (1, 224, 224, 3):
            raise ValueError("Expected uint8 bird input [1,224,224,3]")
        self.input = image[0].copy()
        self.output = None

    def invoke(self):
        """Apply softmax only to logits, never to declared probabilities."""
        self.output = None
        if self.input is None:
            raise ValueError("Bird input is not set")
        output = next(iter(self.model.run(self.input).values())).reshape(-1)
        if self.output_kind == "logits":
            output = np.exp(output - output.max())
        elif (output < 0).any():
            raise ValueError("Bird probabilities cannot be negative")
        total = float(output.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Invalid bird class distribution")
        self.output = (output / total)[None].astype(np.float32)

    def get_tensor(self, index: int):
        """Read a completed probability vector."""
        if index != 0 or self.output is None:
            raise ValueError("Bird inference has not completed")
        return self.output.copy()

    def close(self):
        """Release the bird model without stopping other service clients."""
        self.model.close()
