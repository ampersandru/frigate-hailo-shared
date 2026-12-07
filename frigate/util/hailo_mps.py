"""Persistent process-local inference clients for HailoRT's multi-process service."""

import logging
import os
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from frigate.util.hailo_diagnostics import ModelDiagnostics

logger = logging.getLogger(__name__)
SHARED_GROUP_ID = "SHARED"


def vdevice_params(api, use_service: bool):
    """Use the vendor scheduler and a common group for service clients."""
    params = api.VDevice.create_params()
    params.scheduling_algorithm = api.HailoSchedulingAlgorithm.ROUND_ROBIN
    if use_service:
        params.multi_process_service = True
        params.group_id = SHARED_GROUP_ID
    return params


def validate_outputs(kind: str, shapes: dict[str, tuple], classes: int | None):
    """Reject unrelated HEFs before configuring their streams."""
    if kind == "scrfd":
        expected = {
            (size, size, channels) for size in (80, 40, 20) for channels in (8, 2, 20)
        }
        if len(shapes) != 9 or set(shapes.values()) != expected:
            raise ValueError("SCRFD requires nine raw 640px box/score/landmark outputs")
    elif kind == "embedding":
        if len(shapes) != 1 or np.prod(next(iter(shapes.values()))) != 512:
            raise ValueError("Face encoder requires one 512-element output")
    elif kind == "bird":
        if (
            classes is None
            or not 2 <= classes <= 10000
            or len(shapes) != 1
            or np.prod(next(iter(shapes.values()))) != classes
        ):
            raise ValueError("Bird output size must match the ordered label map")
    elif kind == "lpr":
        # The pinned compiled HEF exposes avgpool1, with height already pooled.
        # Source/other exports may retain height 5 for the host's mean reduction.
        if len(shapes) != 1 or next(iter(shapes.values())) not in (
            (1, 19, 11),
            (5, 19, 11),
        ):
            raise ValueError(f"Unexpected lpr output contract: {shapes}")
    elif kind in ("semantic_image", "semantic_text"):
        expected = {
            "semantic_image": 512,
            "semantic_text": 77 * 512,
        }[kind]
        if len(shapes) != 1 or np.prod(next(iter(shapes.values()))) != expected:
            raise ValueError(f"Unexpected {kind} output contract: {shapes}")
    else:
        raise ValueError("Unsupported Hailo enrichment model")


class MPSModel:
    """Keep one model configured and never pass its native handles across a fork."""

    def __init__(
        self,
        path: str,
        shape: tuple[int, int, int],
        kind: str,
        classes: int | None = None,
        input_dtype: str = "uint8",
    ):
        self.path = str(Path(path))
        if not Path(self.path).is_file():
            raise FileNotFoundError(f"Hailo model not found: {self.path}")
        import hailo_platform as api

        self.api = api
        self.shape = shape
        self.kind = kind
        self.classes = classes
        if input_dtype not in ("uint8", "float32"):
            raise ValueError("Unsupported Hailo input dtype")
        self.input_dtype = np.dtype(input_dtype)
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.stack = None
        self.closed = False
        self.retry_at = 0.0
        self.diagnostics = ModelDiagnostics(kind, self.path)
        try:
            self._open()
        except api.HailoRTException as error:
            raise RuntimeError(
                "Cannot connect to HailoRT MPS; install the matching service-enabled runtime and start hailort_service"
            ) from error

    def _open(self):
        """Configure through the service, releasing partial initialization on failure."""
        with ExitStack() as stack:
            device = stack.enter_context(
                self.api.VDevice(vdevice_params(self.api, True))
            )
            stack.callback(self._clear_handles)
            hef = self.api.HEF(self.path)
            self.model = device.create_infer_model(self.path)
            self.model.set_batch_size(1)
            if tuple(self.model.input().shape) != self.shape:
                raise ValueError(
                    f"Hailo input must be {self.shape}, got {self.model.input().shape}"
                )
            self.model.input().set_format_type(
                self.api.FormatType.FLOAT32
                if self.input_dtype == np.dtype("float32")
                else self.api.FormatType.UINT8
            )
            self.outputs = {
                info.name: tuple(info.shape) for info in hef.get_output_vstream_infos()
            }
            validate_outputs(self.kind, self.outputs, self.classes)
            for name in self.outputs:
                self.model.output(name).set_format_type(self.api.FormatType.FLOAT32)
            self.configured = stack.enter_context(self.model.configure())
            buffers = {
                name: np.empty(shape, np.float32)
                for name, shape in self.outputs.items()
            }
            self.bindings = self.configured.create_bindings(output_buffers=buffers)
            self.stack = stack.pop_all()
            self.diagnostics.loaded = True
            self.diagnostics.publish(force=True)

    def _clear_handles(self):
        """Drop bindings and model handles after shutdown but before VDevice release."""
        self.bindings = None
        self.configured = None
        self.model = None

    def run(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Validate before submission and copy outputs before buffers are reused."""
        if os.getpid() != self.pid:
            raise RuntimeError(
                "Create Hailo MPS models in their owning process after fork"
            )
        if image.dtype != self.input_dtype or image.shape != self.shape:
            raise ValueError(f"Expected {self.input_dtype} input {self.shape}")
        if not np.isfinite(image).all():
            raise ValueError("Non-finite Hailo input")
        started = time.monotonic()
        with self.lock:
            if self.closed:
                raise RuntimeError("Hailo MPS model is closed")
            if self.stack is None:
                if time.monotonic() < self.retry_at:
                    raise RuntimeError("HailoRT service reconnect is backing off")
                self.retry_at = time.monotonic() + 5
                try:
                    self._open()
                except self.api.HailoRTException as error:
                    raise RuntimeError("Cannot reconnect to HailoRT MPS") from error
            # Keep the copied input and all output buffers alive through completion.
            pixels = np.array(image, copy=True, order="C")
            self.bindings.input().set_buffer(pixels)
            try:
                self.configured.run([self.bindings], 5000)
            except self.api.HailoRTException as error:
                self.diagnostics.loaded = False
                self.diagnostics.record(time.monotonic() - started, False)
                self.retry_at = time.monotonic() + 5
                old_stack, self.stack = self.stack, None
                try:
                    old_stack.close()
                except self.api.HailoRTException:
                    logger.exception("HailoRT cleanup failed after inference failure")
                raise RuntimeError(
                    "HailoRT MPS inference failed; the next request will reconnect"
                ) from error
            try:
                result = {
                    name: np.asarray(self.bindings.output(name).get_buffer()).copy()
                    for name in self.outputs
                }
                if any(
                    value.shape != self.outputs[name] or not np.isfinite(value).all()
                    for name, value in result.items()
                ):
                    raise ValueError("Invalid Hailo MPS output")
            except (ValueError, TypeError, self.api.HailoRTException):
                self.diagnostics.record(time.monotonic() - started, False)
                raise
            self.diagnostics.record(time.monotonic() - started, True)
            return result

    def close(self):
        """Release configured models before the service client, once per process."""
        if os.getpid() != self.pid:
            return
        with self.lock:
            self.closed = True
            self.diagnostics.close()
            stack, self.stack = self.stack, None
            if stack is not None:
                stack.close()
