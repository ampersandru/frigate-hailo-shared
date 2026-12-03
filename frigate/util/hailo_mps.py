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
    elif kind == "lpr_text":
        if len(shapes) != 1 or next(iter(shapes.values())) != (640, 640, 1):
            raise ValueError("LPR text HEF requires one 640x640x1 probability map")
    elif kind == "lpr_recognition":
        shape = next(iter(shapes.values())) if len(shapes) == 1 else ()
        if len(shape) == 3 and shape[0] == 1:
            shape = shape[1:]
        if (
            classes is None
            or len(shape) != 2
            or shape[0] != 40
            or shape[1] not in (classes + 2, classes + 3)
        ):
            raise ValueError(
                "LPR recognition requires 40 steps and dictionary + 2 or 3 output classes"
            )
    elif kind == "lpr_plate":
        expected = {(size, size, c) for size in (32, 16, 8) for c in (64, 1)}
        if len(shapes) != 6 or set(shapes.values()) != expected:
            raise ValueError("LPR plate HEF requires six raw 256px DFL/class heads")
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
    ):
        self.path = str(Path(path))
        if not Path(self.path).is_file():
            raise FileNotFoundError(f"Hailo model not found: {self.path}")
        import hailo_platform as api

        self.api = api
        # 4.21's invalid-status wrapper is not a HailoRTException and is not
        # exported at the package root. Include it at the native boundary.
        invalid_status = getattr(api, "HailoStatusInvalidValueException", None)
        if invalid_status is None:
            from hailo_platform.pyhailort.pyhailort import (
                HailoStatusInvalidValueException,
            )

            invalid_status = HailoStatusInvalidValueException
        self.sdk_errors = (api.HailoRTException, invalid_status)
        self.shape = shape
        self.kind = kind
        self.classes = classes
        self.pid = os.getpid()
        self.lock = threading.Lock()
        self.stack = None
        self.closed = False
        self.retry_at = 0.0
        self.diagnostics = ModelDiagnostics(kind, self.path)
        try:
            self._open()
        except self.sdk_errors as error:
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
            self.model.input().set_format_type(self.api.FormatType.UINT8)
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
        if image.dtype != np.uint8 or image.shape != self.shape:
            raise ValueError(f"Expected uint8 HWC image {self.shape}")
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
                except self.sdk_errors as error:
                    raise RuntimeError("Cannot reconnect to HailoRT MPS") from error
            # Keep the copied input and all output buffers alive through completion.
            pixels = np.array(image, copy=True, order="C")
            try:
                self.bindings.input().set_buffer(pixels)
                self.configured.run([self.bindings], 5000)
            except self.sdk_errors as error:
                self.diagnostics.loaded = False
                self.diagnostics.record(time.monotonic() - started, False)
                self.retry_at = time.monotonic() + 5
                old_stack, self.stack = self.stack, None
                try:
                    old_stack.close()
                except self.sdk_errors:
                    # Do not configure replacement clients after failed cleanup.
                    # Exception normalization cannot make native teardown safe.
                    self.closed = True
                    logger.exception("HailoRT cleanup failed after inference failure")
                raise RuntimeError(
                    "HailoRT MPS inference failed; restart required after cleanup failure"
                    if self.closed
                    else "HailoRT MPS inference failed; the next request will reconnect"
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
            except self.sdk_errors as error:
                self.diagnostics.record(time.monotonic() - started, False)
                raise RuntimeError("Cannot read HailoRT MPS output") from error
            except (ValueError, TypeError):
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
                try:
                    stack.close()
                except self.sdk_errors as error:
                    raise RuntimeError(
                        "Cannot cleanly close HailoRT MPS model"
                    ) from error
