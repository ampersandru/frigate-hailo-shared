"""SCRFD and face recognition through the vendor HailoRT service."""

import logging
import os
import queue
import threading
import time
from typing import cast

import cv2
import numpy as np

from frigate.config import FrigateConfig
from frigate.const import FACE_DIR
from frigate.data_processing.common.face.recognizer import (
    FaceRecognizer,
    build_class_mean,
    similarity_to_confidence,
)
from frigate.util.hailo_diagnostics import FaceDiagnostics
from frigate.util.hailo_face import align_scrfd, validate_image
from frigate.util.hailo_models import HailoFaceModels

logger = logging.getLogger(__name__)


class HailoFaceRecognizer(FaceRecognizer):
    """Keep model-specific vectors in memory and use SCRFD alignment throughout."""

    def __init__(self, config: FrigateConfig) -> None:
        self.config = config
        if config.face_recognition.hailo is None:
            raise ValueError("The Hailo face backend is not configured")
        self.models = HailoFaceModels(config.face_recognition.hailo)
        self.diagnostics = FaceDiagnostics()
        self.mean_embs: dict[str, np.ndarray] = {}
        self.pending: queue.Queue[tuple[int, dict[str, np.ndarray]]] | None = None
        self.generation = 0
        self.retry_after = 0.0
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.builder: threading.Thread | None = None

    def detect(
        self, image: np.ndarray, threshold: float, source: str = "live"
    ) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
        """Return the largest detected face and its aligned RGB crop."""
        validate_image(image)
        started = time.monotonic()
        faces = self.models.detect(image, threshold)
        self.diagnostics.stage(f"{source}_detection", time.monotonic() - started)
        if faces.ndim != 2 or faces.shape[1] != 15 or not np.isfinite(faces).all():
            raise ValueError("Invalid Hailo MPS face response")
        if not len(faces):
            return None
        face = max(faces, key=lambda row: (row[2] - row[0]) * (row[3] - row[1]))
        started = time.monotonic()
        aligned = align_scrfd(image, face[5:].reshape(5, 2))
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)
        self.diagnostics.stage(f"{source}_alignment", time.monotonic() - started)
        return (int(face[0]), int(face[1]), int(face[2]), int(face[3])), rgb

    def clear(self) -> None:
        """Invalidate pending work as well as the current gallery."""
        with self.lock:
            self.mean_embs = {}
            self.generation += 1
            self.retry_after = 0.0

    def _embedding(self, rgb: np.ndarray, source: str = "live") -> np.ndarray:
        started = time.monotonic()
        embedding = self.models.embedding(rgb)
        self.diagnostics.stage(f"{source}_embedding", time.monotonic() - started)
        if embedding.shape != (512,) or not np.isfinite(embedding).all():
            raise ValueError("Invalid Hailo MPS embedding response")
        norm = np.linalg.norm(embedding)
        if norm < 1e-9:
            raise ValueError("Zero Hailo MPS embedding")
        return np.asarray(embedding / norm)

    def build(self) -> None:
        """Build the model-specific gallery on a bounded background thread."""
        if self.stopping.is_set():
            return
        if self.pending is not None:
            try:
                generation, gallery = self.pending.get_nowait()
            except queue.Empty:
                return
            self.pending = None
            with self.lock:
                if generation == self.generation:
                    self.mean_embs = gallery
                    self.retry_after = time.monotonic() + 30
            self.diagnostics.gallery(len(self.mean_embs), False)
            return
        if time.monotonic() < self.retry_after:
            return
        result_queue: queue.Queue[tuple[int, dict[str, np.ndarray]]] = queue.Queue(
            maxsize=1
        )
        self.pending = result_queue
        generation = self.generation
        self.diagnostics.gallery(len(self.mean_embs), True)

        def build_gallery() -> None:
            gallery = {}
            try:
                for person in sorted(os.listdir(FACE_DIR)):
                    folder = os.path.join(FACE_DIR, person)
                    if person == "train" or not os.path.isdir(folder):
                        continue
                    embeddings = []
                    for filename in sorted(os.listdir(folder)):
                        if self.stopping.is_set():
                            return
                        image = cast(
                            "np.ndarray | None",
                            cv2.imread(os.path.join(folder, filename)),
                        )
                        if image is None:
                            continue
                        detected = self.detect(image, 0.5, source="gallery")
                        if detected is not None:
                            embeddings.append(
                                self._embedding(detected[1], source="gallery")
                            )
                    if embeddings:
                        gallery[person] = build_class_mean(embeddings)
            except (OSError, ValueError, RuntimeError):
                logger.exception("Unable to build the Hailo MPS face gallery")
                gallery = {}
            finally:
                result_queue.put((generation, gallery))

        self.builder = threading.Thread(
            target=build_gallery, name="hailo-face-gallery", daemon=True
        )
        self.builder.start()

    def classify_aligned(
        self, rgb: np.ndarray, original: np.ndarray
    ) -> tuple[str, float]:
        """Classify a face already aligned with the SCRFD landmarks."""
        embedding = self._embedding(rgb)
        if not self.mean_embs:
            self.build()
            if not self.mean_embs:
                return "unknown", 0.0
        label, confidence = "", 0.0
        with self.lock:
            gallery = dict(self.mean_embs)
        started = time.monotonic()
        for name, mean in gallery.items():
            cosine = float(
                np.dot(embedding, mean) / max(float(np.linalg.norm(mean)), 1e-9)
            )
            candidate = similarity_to_confidence(cosine)
            if candidate > confidence:
                label, confidence = name, candidate
        reduction = self.get_blur_confidence_reduction(original)
        self.diagnostics.stage("live_match", time.monotonic() - started)
        return label, max(0.0, round(confidence - reduction, 2))

    def classify(self, face_image: np.ndarray) -> tuple[str, float] | None:
        """Detect and align gallery/reprocessing crops before embedding them."""
        try:
            detected = self.detect(face_image, 0.5)
            if detected is None:
                return None
            return self.classify_aligned(detected[1], face_image)
        except (OSError, ValueError, RuntimeError):
            logger.exception("Experimental Hailo face recognition unavailable")
            return None

    def close(self) -> None:
        """Stop gallery submissions before releasing configured service clients."""
        self.stopping.set()
        if self.builder is not None:
            self.builder.join(timeout=15)
            if self.builder.is_alive():
                logger.error(
                    "Hailo gallery thread did not stop; leaving live buffers for process exit"
                )
                return
        self.models.close()
        self.diagnostics.close()
