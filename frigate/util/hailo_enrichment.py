"""Explicit shared-worker adapters for compiled enrichment tensor models."""

import numpy as np

from frigate.util.hailo_shared import HailoClient


class HailoTensorRunner:
    """Submit static tensors without changing their normalization or colors."""

    def __init__(self, config, input_name: str = "x"):
        self.config = config
        self.input_name = input_name
        self.client = HailoClient(config.endpoint)
        status = self.client.control("status")
        self.model = status.get("models", {}).get(config.model, {})
        if (
            not status.get("online")
            or status.get("restart_pending")
            or not self.model.get("loaded")
            or self.model.get("kind") != "tensor"
            or self.model.get("sha256") != config.sha256
        ):
            raise ValueError(
                "Configured Hailo enrichment model is not loaded or has a different SHA256"
            )
        self.shape = tuple(self.model["input_shape"])
        self.dtype = np.dtype(self.model["input_dtype"])

    def get_input_names(self) -> list[str]:
        """Match the single-input runner contract used by BaseEmbedding."""
        return [self.input_name]

    def run(self, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Serialize a caller batch as bounded batch-one hardware requests."""
        if set(inputs) != {self.input_name}:
            raise ValueError("Unexpected Hailo enrichment input name")
        batch = inputs[self.input_name]
        if batch.ndim != 4 or not 0 < len(batch) <= 32:
            raise ValueError("Expected a bounded image tensor batch")
        results = []
        for tensor in batch:
            if (
                tensor.shape != self.shape
                or tensor.dtype != self.dtype
                or not np.isfinite(tensor).all()
            ):
                raise ValueError(
                    "Hailo enrichment requires the compiled input shape and dtype; no implicit resizing or normalization"
                )
            result = self.client.request(
                "tensor",
                np.ascontiguousarray(tensor),
                model=self.config.model,
                model_sha256=self.config.sha256,
                contract_sha256=self.model["contract_sha256"],
            )
            if result.dtype != np.float32 or not np.isfinite(result).all():
                raise ValueError("Invalid Hailo enrichment output")
            results.append(result)
        return [np.stack(results)]


class HailoClassifierInterpreter:
    """Run the bird species HEF with explicit class and score semantics."""

    def __init__(self, config):
        self.runner = HailoTensorRunner(config)
        self.labels = self.runner.model.get("labels")
        self.output_kind = self.runner.model.get("output_kind")
        if (
            self.runner.shape != (224, 224, 3)
            or self.runner.dtype != np.uint8
            or config.input_layout != "nhwc"
            or not self.labels
            or self.output_kind not in ("probabilities", "logits")
        ):
            raise ValueError(
                "Classifier HEF requires RGB uint8 224x224 input, labels, and an output kind"
            )
        self.input = None
        self.output = None

    def get_input_details(self) -> list[dict]:
        """Expose the unchanged classifier input slot."""
        return [{"index": 0, "shape": np.array([1, 224, 224, 3])}]

    def get_output_details(self) -> list[dict]:
        """Expose the unchanged classifier output slot."""
        return [{"index": 0}]

    def set_tensor(self, index: int, tensor: np.ndarray) -> None:
        """Validate classifier input before it reaches shared hardware."""
        if index != 0 or tensor.shape != (1, 224, 224, 3) or tensor.dtype != np.uint8:
            raise ValueError("Invalid Hailo classifier input")
        self.input = tensor

    def invoke(self) -> None:
        """Return normalized class scores to the existing recognition pipeline."""
        if self.input is None:
            raise ValueError("Classifier input has not been set")
        scores = self.runner.run({"x": self.input})[0].reshape(-1)
        if scores.size != len(self.labels):
            raise ValueError("Classifier output size differs from its labels")
        if self.output_kind == "logits":
            scores = np.exp(scores.astype(np.float64) - scores.max())
        if not np.isfinite(scores).all() or np.any(scores < 0) or scores.sum() <= 0:
            raise ValueError("Invalid classifier probabilities")
        self.output = (scores / scores.sum()).astype(np.float32)[None]

    def get_tensor(self, index: int) -> np.ndarray:
        """Read class probabilities after a successful invocation."""
        if index != 0 or self.output is None:
            raise ValueError("Classifier output is not available")
        return self.output
