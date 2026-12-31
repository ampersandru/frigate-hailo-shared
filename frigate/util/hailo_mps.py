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


class HailoInferenceError(RuntimeError):
    """A submitted job completed unsuccessfully, or never invoked its callback."""


_ABANDONED_WORKER_SESSIONS = []


class _SessionStack(ExitStack):
    """Keep partial SDK sessions alive until the disposable child exits."""

    def __init__(self, owner=None):
        super().__init__()
        self.owner = owner

    def __exit__(self, *error):
        if error[0] is not None and self.owner is not None and self.owner.worker:
            # ExitStack itself has no destructor. Retain its callbacks and all
            # native handles until os._exit, including failed initialization.
            _ABANDONED_WORKER_SESSIONS.append(self.pop_all())
            return False
        return super().__exit__(*error)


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
    elif kind == "lpr_ppocr":
        if len(shapes) != 1 or next(iter(shapes.values())) != (1, 40, 38):
            raise ValueError("PP-OCR requires one raw [1,40,38] output")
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

    def __new__(cls, *args, _worker=False, **kwargs):
        if (
            not _worker
            and (
                os.environ.get("HAILO_MPS_GENERATION_FILE")
                or os.environ.get("HAILO_MPS_GENERATION_URL")
            )
            and os.environ.get("HAILO_MPS_ISOLATE_ENRICHMENT") != "1"
        ):
            raise ValueError(
                "Service-generation checks require isolated enrichment ownership"
            )
        if not _worker and os.environ.get("HAILO_MPS_ISOLATE_ENRICHMENT") == "1":
            from frigate.util.hailo_isolation import IsolatedModel

            return IsolatedModel(*args, **kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        path: str,
        shape: tuple[int, int, int],
        kind: str,
        classes: int | None = None,
        input_dtype: str = "uint8",
        native_outputs: bool = False,
        _worker: bool = False,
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
        self.native_outputs = (
            native_outputs or os.environ.get("HAILO_MPS_NATIVE_OUTPUTS") == "1"
        )
        self.worker = _worker
        self.queue_timeout = float(
            os.environ.get("HAILO_MPS_QUEUE_TIMEOUT_SECONDS", "5")
        )
        self.rate = float(os.environ.get(f"HAILO_MPS_RATE_{kind.upper()}", "0"))
        if not np.isfinite(self.queue_timeout) or self.queue_timeout <= 0:
            raise ValueError("Hailo queue timeout must be positive and finite")
        if not np.isfinite(self.rate) or self.rate < 0:
            raise ValueError("Hailo model rate must be nonnegative and finite")
        self.admission = threading.BoundedSemaphore(2)
        self.next_call = 0.0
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
        with _SessionStack(self) as stack:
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
            infos = {info.name: info for info in hef.get_output_vstream_infos()}
            self.outputs = {name: tuple(info.shape) for name, info in infos.items()}
            validate_outputs(self.kind, self.outputs, self.classes)
            self.output_formats = {}
            for name, info in infos.items():
                dtype, scale, zero = np.float32, 1.0, 0.0
                format_type = self.api.FormatType.FLOAT32
                if self.native_outputs:
                    format_type = info.format.type
                    supported = {
                        self.api.FormatType.UINT8: np.uint8,
                        self.api.FormatType.UINT16: np.uint16,
                        self.api.FormatType.FLOAT32: np.float32,
                    }
                    if format_type not in supported:
                        raise ValueError("Unsupported native Hailo output format")
                    dtype = supported[format_type]
                    if dtype != np.float32:
                        scale, zero = (
                            float(info.quant_info.qp_scale),
                            float(info.quant_info.qp_zp),
                        )
                        if (
                            not np.isfinite(scale)
                            or scale <= 0
                            or not np.isfinite(zero)
                        ):
                            raise ValueError("Invalid native Hailo output quantization")
                self.output_formats[name] = (dtype, scale, zero)
                self.model.output(name).set_format_type(format_type)
            self.configured = stack.enter_context(self.model.configure())
            buffers = {
                name: np.empty(shape, self.output_formats[name][0])
                for name, shape in self.outputs.items()
            }
            self.bindings = self.configured.create_bindings(output_buffers=buffers)
            self.stack = stack.pop_all()
            self.diagnostics.loaded = True
            self.diagnostics.publish(force=True)
            if not self.worker:
                from frigate.util.hailo_diagnostics import report_hailo_device

                report_hailo_device(self.path, self.kind)

    def _clear_handles(self):
        """Drop bindings and model handles after shutdown but before VDevice release."""
        self.bindings = None
        self.configured = None
        self.model = None
        self.pending = None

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
        if not self.admission.acquire(blocking=False):
            raise TimeoutError("Hailo enrichment admission queue is full")
        try:
            return self._run_admitted(image, started)
        finally:
            self.admission.release()

    def _run_admitted(self, image, started):
        if not self.lock.acquire(timeout=self.queue_timeout):
            raise TimeoutError("Hailo enrichment queue deadline exceeded")
        try:
            delay = max(0.0, self.next_call - time.monotonic())
            if time.monotonic() - started + delay > self.queue_timeout:
                raise TimeoutError("Hailo enrichment rate deadline exceeded")
            if delay:
                time.sleep(delay)
            if self.rate:
                self.next_call = time.monotonic() + 1 / self.rate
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
            self.diagnostics.details["active_call_started"] = time.time()
            self.diagnostics.details["call_timeout_seconds"] = 5
            self.diagnostics.publish(force=True)
            try:
                completion = []
                finished = threading.Event()

                def completed(completion_info):
                    # Never raise through the native SDK callback thread.
                    completion.append(completion_info.exception)
                    finished.set()

                job = self.configured.run_async([self.bindings], completed)
                self.pending = (pixels, job)
                job.wait(5000)
                if not finished.is_set() or not completion:
                    raise HailoInferenceError("Hailo completion callback missing")
                if completion[0] is not None:
                    raise HailoInferenceError(
                        "Hailo enrichment completion failed"
                    ) from completion[0]
            except (self.api.HailoRTException, HailoInferenceError) as error:
                self.diagnostics.loaded = False
                self.diagnostics.record(time.monotonic() - started, False)
                self.retry_at = time.monotonic() + 5
                if self.worker:
                    # The dedicated SDK child exits without native destructors.
                    # Never release possibly stale handles into a restarted daemon.
                    raise RuntimeError(
                        "Hailo SDK session failed; discard child"
                    ) from error
                old_stack, self.stack = self.stack, None
                try:
                    old_stack.close()
                except self.api.HailoRTException:
                    logger.exception("HailoRT cleanup failed after inference failure")
                raise RuntimeError(
                    "HailoRT MPS inference failed; the next request will reconnect"
                ) from error
            try:
                result = {name: self._decode_output(name) for name in self.outputs}
                if any(
                    value.shape != self.outputs[name] or not np.isfinite(value).all()
                    for name, value in result.items()
                ):
                    raise ValueError("Invalid Hailo MPS output")
            except (ValueError, TypeError, self.api.HailoRTException):
                self.diagnostics.record(time.monotonic() - started, False)
                raise
            self.pending = None
            self.diagnostics.record(time.monotonic() - started, True)
            return result
        finally:
            self.diagnostics.details["active_call_started"] = None
            self.diagnostics.publish(force=True)
            self.lock.release()

    def _decode_output(self, name):
        """Copy native codes and apply scalar HEF quantization exactly once."""
        raw = np.asarray(self.bindings.output(name).get_buffer())
        dtype, scale, zero = self.output_formats[name]
        value = raw.astype(np.float32, copy=True)
        return (value - zero) * scale if dtype != np.float32 else value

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
