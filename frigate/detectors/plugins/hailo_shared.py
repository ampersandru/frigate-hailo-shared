"""Object detector client for the experimental shared Hailo worker."""

import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import BaseDetectorConfig
from frigate.util.hailo_model import file_sha256
from frigate.util.hailo_shared import HailoClient


class SharedHailoDetectorConfig(BaseDetectorConfig):
    """Configure IPC, leaving hardware ownership to the worker."""

    type: Literal["hailo_shared"]
    endpoint: str = Field(default="/run/hailo-shared/worker.sock")


class SharedHailoDetector(DetectionApi):
    """Use Frigate's existing detection queue with a remote Hailo owner."""

    type_key = "hailo_shared"

    def __init__(self, detector_config: SharedHailoDetectorConfig):
        model = detector_config.model
        if model is None or (model.width, model.height) not in ((320, 320), (640, 640)):
            raise ValueError("Shared Hailo requires a 320 or 640 square object model")
        if model.input_tensor != "nhwc" or model.input_dtype != "int":
            raise ValueError("Shared Hailo requires NHWC uint8 object inputs")
        if model.input_pixel_format != "rgb":
            raise ValueError("Shared Hailo requires RGB object inputs")
        self.client = HailoClient(detector_config.endpoint, timeout=5)
        self.shape = (model.height, model.width, 3)
        self.model_sha256 = file_sha256(model.path) if model.path else None
        self.metadata_sha256 = (
            file_sha256(Path(str(model.path) + ".json"))
            if model.plus_model_id
            else None
        )
        # Frigate has already authenticated, downloaded, and parsed the model.
        # The worker only reads this cache; it never needs the Plus API key.
        deadline = time.monotonic() + 60
        selection_sent = False
        while True:
            try:
                status = self.client.control("status")
                loaded = status["models"]["object"]
                if self.model_sha256 is None:
                    self.model_sha256 = status["default_object_sha256"]
                if (
                    status.get("online")
                    and not status.get("restart_pending")
                    and loaded.get("loaded")
                    and loaded["sha256"] == self.model_sha256
                    and loaded.get("metadata_sha256") == self.metadata_sha256
                    and loaded.get("plus_id") == model.plus_model_id
                ):
                    if tuple(loaded["input_shape"]) != self.shape:
                        raise ValueError(
                            "Frigate configuration and loaded HEF shape differ"
                        )
                    break
                if not selection_sent and not status.get("restart_pending"):
                    self.client.control(
                        "configure_object",
                        selection={
                            "plus_id": model.plus_model_id,
                            "sha256": self.model_sha256,
                            "metadata_sha256": self.metadata_sha256,
                        },
                    )
                    selection_sent = True
            except (OSError, ConnectionError):
                # A supervised worker restart removes/recreates the socket.
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Shared Hailo model did not become ready; check worker cache, model compatibility, and restart policy"
                )
            time.sleep(0.5)

    def detect_raw(self, tensor_input: np.ndarray) -> np.ndarray:
        """Return sorted 20x6 detections or fail visibly on a worker error."""
        if tensor_input.shape != (1, *self.shape) or tensor_input.dtype != np.uint8:
            raise ValueError("Unexpected shared Hailo object tensor")
        result = self.client.request(
            "object",
            tensor_input[0],
            model_sha256=self.model_sha256,
            metadata_sha256=self.metadata_sha256,
        )
        if result.shape != (20, 6) or result.dtype != np.float32:
            raise ValueError("Invalid shared Hailo detector response")
        return result
