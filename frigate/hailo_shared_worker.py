"""Experimental single-owner Hailo worker for object and face inference."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import logging
import os
import signal
import socket
import socketserver
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from frigate.util.hailo_face import (
    decode_scrfd,
    nms_to_frigate,
    prepare_scrfd,
    restore_scrfd,
    validate_image,
)
from frigate.util.hailo_model import (
    cached_plus_model,
    tensor_contract,
    validate_tensor_spec,
)
from frigate.util.hailo_shared import (
    decode_array,
    encode_array,
    receive_message,
    send_message,
)
from frigate.util.hailo_telemetry import read_device_telemetry

logger = logging.getLogger(__name__)


class DeviceInferenceError(RuntimeError):
    """A submitted hardware request failed and its streams may be unusable."""


class Model:
    """Keep one configured model and its mapped buffers alive until shutdown."""

    def __init__(
        self,
        device,
        path: str,
        kind: str,
        stack: contextlib.ExitStack,
        spec: dict | None = None,
    ):
        from hailo_platform import FormatOrder, FormatType

        self.infer = device.create_infer_model(path)
        self.infer.set_batch_size(1)
        if len(self.infer.input_names) != 1:
            raise ValueError("Shared Hailo requires single-input models")
        spec = spec or {}
        if spec.get("input_dtype", "uint8") != "uint8":
            raise ValueError("Shared Hailo image models require uint8 inputs")
        self.dtype = np.dtype("uint8")
        self.infer.input().set_format_type(FormatType.UINT8)
        for name in self.infer.output_names:
            self.infer.output(name).set_format_type(
                FormatType.FLOAT32 if kind in ("object", "tensor") else FormatType.UINT8
            )
        self.kind = kind
        self.min_class_count = 0
        if kind == "object":
            if len(self.infer.output_names) != 1:
                raise ValueError("Expected a single Hailo NMS-by-class output")
            output = self.infer.output(self.infer.output_names[0])
            allowed = [
                getattr(FormatOrder, name, None)
                for name in ("HAILO_NMS", "HAILO_NMS_BY_CLASS")
            ]
            if not output.is_nms or output.format.order not in allowed:
                raise ValueError("Object HEF must expose Hailo NMS-by-class output")
        self.shape = tuple(self.infer.input().shape)
        expected = {
            "object": (320, 320, 3),
            "scrfd": (640, 640, 3),
            "embedding": (112, 112, 3),
            "tensor": tuple(spec.get("input_shape", [])),
        }
        valid_shape = (
            self.shape in ((320, 320, 3), (640, 640, 3))
            if kind == "object"
            else self.shape == expected[kind]
        )
        if not valid_shape:
            raise ValueError(
                "Model input shape does not match the experimental contract"
            )
        self.configured = stack.enter_context(self.infer.configure())
        self.bindings = self.configured.create_bindings()
        self.input = np.empty((1, *self.shape), self.dtype)
        self.bindings.input().set_buffer(self.input)
        self.outputs = {}
        for name in self.infer.output_names:
            output_shape = tuple(self.infer.output(name).shape)
            if kind == "object":
                # HailoRT 4.21 indexes packed NMS data as raw[offset]. A batch
                # axis makes that expression an array instead of a scalar.
                output_shape = (int(np.prod(output_shape)),)
            else:
                output_shape = (1, *output_shape)
            buffer = np.empty(
                output_shape,
                np.float32 if kind in ("object", "tensor") else np.uint8,
            )
            self.outputs[name] = buffer
            self.bindings.output(name).set_buffer(buffer)
        if kind == "object" and len(self.outputs) != 1:
            raise ValueError("Expected a single Hailo NMS-by-class output")
        if kind == "tensor" and len(self.outputs) != 1:
            raise ValueError("Enrichment tensor models require one output")
        if kind == "tensor" and self.infer.output(next(iter(self.outputs))).is_nms:
            raise ValueError(
                "Tensor enrichment models require raw output, not packed NMS"
            )
        if kind == "embedding" and (
            len(self.outputs) != 1 or next(iter(self.outputs.values())).size != 512
        ):
            raise ValueError("Expected one 512-dimensional embedding output")
        self.lock = threading.Lock()
        self.admission = threading.BoundedSemaphore(4)
        self.completed = 0
        self.last_ms = 0.0

    def run(self, tensor: np.ndarray):
        """Run one request, validating it before changing mapped buffers."""
        if (
            tensor.shape != self.shape
            or tensor.dtype != self.dtype
            or not np.isfinite(tensor).all()
        ):
            raise ValueError("Invalid model input shape or dtype")
        if not self.admission.acquire(blocking=False):
            raise RuntimeError("Hailo model queue is full")
        try:
            if not self.lock.acquire(timeout=0.5):
                raise RuntimeError("Hailo model queue deadline exceeded")
            try:
                np.copyto(self.input[0], tensor)
                start = time.monotonic()
                try:
                    self.configured.run([self.bindings], 2000)
                except Exception as error:
                    raise DeviceInferenceError("Hailo inference failed") from error
                self.completed += 1
                self.last_ms = (time.monotonic() - start) * 1000
                if self.kind == "tensor":
                    result = next(iter(self.outputs.values()))[0].copy()
                    if not np.isfinite(result).all():
                        raise ValueError("Non-finite tensor model output")
                    return result
                if self.kind == "object":
                    name = next(iter(self.outputs))
                    # Public HailoRT conversion handles packed NMS counts/padding.
                    result = self.bindings.output(name).get_buffer()
                    if not isinstance(result, list):
                        raise ValueError("Expected decoded Hailo NMS-by-class output")
                    if len(result) < self.min_class_count:
                        raise ValueError(
                            "HEF class count does not cover the Frigate+ label map"
                        )
                    return nms_to_frigate(result)
                results = []
                for name, output in self.outputs.items():
                    quant = self.infer.output(name).quant_infos
                    if len(quant) != 1 or quant[0].qp_scale <= 0:
                        raise ValueError("Expected per-tensor output quantization")
                    results.append(
                        (output[0].astype(np.float32) - quant[0].qp_zp)
                        * quant[0].qp_scale
                    )
                return results
            finally:
                self.lock.release()
        finally:
            self.admission.release()


class Engine:
    """Operate three models through one scheduled VDevice, without MPS."""

    def __init__(
        self,
        manifest: dict,
        face_models_enabled: bool = True,
        state_path: Path | None = None,
        object_selection: dict | None = None,
        cache_dir: Path = Path("/config/model_cache"),
    ):
        from hailo_platform import HailoSchedulingAlgorithm, VDevice

        self.failed = threading.Event()
        self.closed = False
        self.stack = contextlib.ExitStack()
        self.models = {}
        self.base_manifest = manifest
        self.cache_dir = cache_dir
        self.object_selection = object_selection
        self.manifest = dict(manifest)
        if object_selection:
            self.manifest["object"] = cached_plus_model(cache_dir, object_selection)
        manifest = self.manifest
        self.face_models_enabled = face_models_enabled
        self.state_path = state_path
        self.control_lock = threading.Lock()
        self.restart_requested = threading.Event()
        self.physical_devices = []
        self.telemetry = {"devices": [], "sampled_at": None}
        self.started_at = time.time()
        self.metric_sample_at = time.monotonic()
        self.metric_counts = {}
        self.model_rates = {}
        self.process = None
        try:
            import psutil

            self.process = psutil.Process()
            self.process.cpu_percent()
        except (ImportError, OSError):
            pass
        # Check every enabled model before acquiring the hardware.
        if (
            not {"object", "scrfd", "embedding"}.issubset(manifest)
            or len(manifest) > 16
        ):
            raise ValueError(
                "Worker requires its base models and at most 16 total models"
            )
        for kind in manifest:
            spec = manifest[kind]
            if kind not in ("object", "scrfd", "embedding"):
                validate_tensor_spec(kind, spec)
                if not spec.get("enabled", True):
                    continue
            path = Path(spec["path"])
            if not path.is_file():
                raise ValueError("Missing %s model" % kind)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != spec["sha256"].lower():
                raise ValueError("SHA256 mismatch for %s" % kind)
            logger.info("Verified %s model sha256=%s", kind, digest)
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        self.device = VDevice(params)
        try:
            for kind, spec in manifest.items():
                if kind in ("scrfd", "embedding") and not face_models_enabled:
                    continue
                if not spec.get("enabled", True):
                    continue
                self.models[kind] = Model(
                    self.device,
                    spec["path"],
                    kind if kind in ("object", "scrfd", "embedding") else "tensor",
                    self.stack,
                    spec,
                )
                if kind == "object":
                    self.models[kind].min_class_count = spec.get("label_count", 0)
                    expected_shape = spec.get("input_shape")
                    if (
                        expected_shape
                        and tuple(expected_shape) != self.models[kind].shape
                    ):
                        raise ValueError("Frigate+ metadata and HEF input shape differ")
        except Exception:
            self.close()
            raise
        self.refresh_telemetry()

    def refresh_telemetry(self) -> None:
        """Sample chip sensors using control handles within the owning process."""
        try:
            if not self.physical_devices:
                self.physical_devices = list(self.device.get_physical_devices())
            self.telemetry = {
                "devices": read_device_telemetry(self.physical_devices),
                "sampled_at": time.time(),
            }
        except Exception as error:  # noqa: BLE001 - sensors must not stop inference
            self.telemetry = {
                "devices": [],
                "sampled_at": time.time(),
                "error": type(error).__name__,
            }
        if self.process is not None:
            try:
                self.telemetry["worker"] = {
                    "cpu_percent": self.process.cpu_percent(),
                    "rss_mb": round(self.process.memory_info().rss / 1024**2, 1),
                }
            except OSError:
                self.telemetry["worker"] = {}
        now = time.monotonic()
        elapsed = max(now - self.metric_sample_at, 1e-6)
        self.model_rates = {
            kind: round(
                (model.completed - self.metric_counts.get(kind, 0)) / elapsed, 2
            )
            for kind, model in self.models.items()
        }
        self.metric_counts = {
            kind: model.completed for kind, model in self.models.items()
        }
        self.metric_sample_at = now

    def status(self) -> dict:
        """Return cached chip sensors, model-loading state, and execution counters."""
        try:
            runtime = importlib.metadata.version("hailort")
        except importlib.metadata.PackageNotFoundError:
            runtime = None
        models = {}
        for kind, spec in self.manifest.items():
            model = self.models.get(kind)
            models[kind] = {
                "file": Path(spec["path"]).name,
                "sha256": spec["sha256"],
                "loaded": model is not None,
                "completed": model.completed if model else 0,
                "last_inference_ms": model.last_ms
                if model and model.completed
                else None,
                "calls_per_second": self.model_rates.get(kind),
                "input_shape": list(model.shape) if model else None,
                "plus_id": spec.get("plus_id"),
                "metadata_sha256": spec.get("metadata_sha256"),
                "kind": spec.get("kind"),
                "input_dtype": spec.get("input_dtype", "uint8"),
                "labels": spec.get("labels"),
                "output_kind": spec.get("output_kind"),
                "contract_sha256": tensor_contract(spec)
                if spec.get("kind") == "tensor"
                else None,
            }
        return {
            "online": not self.failed.is_set(),
            "pid": os.getpid(),
            "uptime_seconds": round(time.time() - self.started_at, 1),
            "runtime_version": runtime,
            "models": models,
            "default_object_sha256": self.base_manifest["object"]["sha256"],
            "face_models_enabled": self.face_models_enabled,
            "restart_pending": self.restart_requested.is_set(),
            **self.telemetry,
        }

    def configure_face(self, enabled: bool) -> dict:
        """Persist face-model loading and restart, avoiding unsafe hot unloading."""
        if type(enabled) is not bool:
            raise ValueError("face_models_enabled must be a boolean")
        if self.state_path is None:
            raise RuntimeError("Worker model settings are not configured")
        with self.control_lock:
            if self.restart_requested.is_set():
                raise RuntimeError("A Hailo worker restart is already pending")
            if enabled == self.face_models_enabled:
                return {"restart_required": False, "face_models_enabled": enabled}
            self.persist_settings(enabled, getattr(self, "object_selection", None))
            self.restart_requested.set()
            return {"restart_required": True, "face_models_enabled": enabled}

    def persist_settings(self, face_enabled: bool, selection: dict | None) -> None:
        """Atomically preserve both model choices across supervised restarts."""
        if self.state_path is None:
            raise RuntimeError("Worker model settings are not configured")
        state = {"face_models_enabled": face_enabled}
        if selection:
            state["object"] = selection
        with tempfile.NamedTemporaryFile(
            mode="w", dir=self.state_path.parent, delete=False, encoding="utf-8"
        ) as target:
            temporary = Path(target.name)
            json.dump(state, target)
        try:
            os.chmod(temporary, 0o600)
            temporary.replace(self.state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def configure_object(self, selection: dict) -> dict:
        """Select a cached Frigate+ HEF or the pinned manifest object model."""
        if not isinstance(selection, dict) or set(selection) - {
            "plus_id",
            "sha256",
            "metadata_sha256",
        }:
            raise ValueError("Invalid object model selection")
        if selection.get("plus_id") is not None:
            desired = cached_plus_model(self.cache_dir, selection)
            persisted = {
                key: desired[key] for key in ("plus_id", "sha256", "metadata_sha256")
            }
        else:
            desired = self.base_manifest["object"]
            if selection.get("sha256") != desired["sha256"]:
                raise ValueError("Object model differs from the pinned worker manifest")
            persisted = None
        with self.control_lock:
            if self.restart_requested.is_set():
                raise RuntimeError("A Hailo worker restart is already pending")
            if persisted == self.object_selection:
                return {"restart_required": False}
            self.persist_settings(self.face_models_enabled, persisted)
            self.restart_requested.set()
            return {"restart_required": True}

    def infer(self, kind: str, tensor: np.ndarray):
        """Mark the worker unhealthy on runtime failures instead of reusing streams."""
        if self.failed.is_set():
            raise RuntimeError("Hailo worker requires restart")
        if kind not in self.models:
            raise RuntimeError("Requested Hailo model is not loaded")
        try:
            return self.models[kind].run(tensor)
        except DeviceInferenceError:
            self.failed.set()
            logger.exception(
                "Hailo runtime failure; stopping worker for supervised restart"
            )
            raise
        except (ValueError, RuntimeError):
            # Local validation/admission errors never reach the device.
            raise
        except Exception:
            # Submission failures are wrapped as DeviceInferenceError. An
            # output decoding failure does not establish an aborted stream.
            logger.exception("Hailo output processing failed")
            raise

    def dispatch(self, operation: str, image: np.ndarray, options: dict) -> np.ndarray:
        """Process RGB object tensors, BGR face images, or aligned RGB faces."""
        if operation == "tensor":
            name = options.get("model")
            spec = self.manifest.get(name, {}) if isinstance(name, str) else {}
            if (
                spec.get("kind") != "tensor"
                or options.get("model_sha256") != spec.get("sha256")
                or options.get("contract_sha256") != tensor_contract(spec)
            ):
                raise ValueError("Tensor model identity or contract mismatch")
            return self.infer(name, image)
        validate_image(image)
        if operation == "object":
            spec = self.manifest["object"]
            # Bind every Frigate request to the loaded model and label metadata.
            # This also rejects a stale client after a worker model switch.
            if (spec.get("plus_id") or "model_sha256" in options) and (
                options.get("model_sha256") != spec["sha256"]
                or options.get("metadata_sha256") != spec.get("metadata_sha256")
            ):
                raise ValueError("Object model identity mismatch; restart Frigate")
            return self.infer("object", image)
        if operation == "embedding":
            result = self.infer("embedding", image)[0].reshape(-1)
            norm = np.linalg.norm(result)
            if not np.isfinite(result).all() or norm < 1e-9:
                raise ValueError("Invalid embedding output")
            return (result / norm).astype(np.float32)
        if operation != "face":
            raise ValueError("Unknown shared Hailo operation")
        threshold = float(options.get("threshold", 0.7))
        if not np.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Invalid face detection threshold")
        # The HEF contract is RGB uint8 pixels. Normalization must be baked
        # into the selected HEF, not applied a second time here.
        for content_size in (640, 320):
            rgb, resized_shape = prepare_scrfd(image, content_size)
            faces = decode_scrfd(self.infer("scrfd", rgb), threshold)
            faces = restore_scrfd(faces, image.shape, resized_shape)
            if len(faces):
                return faces
        # A tight face crop can become an excessively large face at 640px.
        # One bounded smaller-scale retry preserves context without reflection,
        # threshold changes, or using a different frame/coordinate system.
        return np.empty((0, 15), np.float32)

    def close(self) -> None:
        """Stop configured streams before dropping bindings and the VDevice."""
        if self.closed:
            return
        self.closed = True
        logger.info("Closing shared Hailo configured models")
        try:
            self.stack.close()
        finally:
            self.models.clear()
            for device in self.physical_devices:
                device.release()
            self.physical_devices.clear()
            self.device.release()


class Server(
    socketserver.ThreadingMixIn,
    getattr(socketserver, "UnixStreamServer", socketserver.TCPServer),
):
    """Bound local connections and wait for request threads before releasing Hailo."""

    daemon_threads = False
    block_on_close = True

    def __init__(self, endpoint: str, engine: Engine):
        self.engine = engine
        self.slots = threading.BoundedSemaphore(16)
        super().__init__(endpoint, Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            request.close()
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


class Handler(socketserver.BaseRequestHandler):
    """Handle one bounded request per local connection."""

    def handle(self):
        self.request.settimeout(5)
        try:
            metadata = json.loads(receive_message(self.request))
            if not isinstance(metadata, dict):
                raise TypeError("Invalid request metadata")
            operation = metadata.get("operation")
            if operation in ("status", "configure_face", "configure_object"):
                if operation == "status":
                    result = self.server.engine.status()
                elif operation == "configure_face":
                    result = self.server.engine.configure_face(
                        metadata.get("face_models_enabled")
                    )
                else:
                    result = self.server.engine.configure_object(
                        metadata.get("selection")
                    )
                send_message(
                    self.request, json.dumps({"ok": True, "result": result}).encode()
                )
                return
            image = decode_array(receive_message(self.request))
            result = self.server.engine.dispatch(
                metadata.get("operation"), image, metadata
            )
            payload = encode_array(result)
            send_message(self.request, b'{"ok":true}')
            send_message(self.request, payload)
        except Exception as error:  # noqa: BLE001 - isolate each RPC request
            # A request boundary must isolate malformed requests and runtime errors.
            logger.warning("Shared Hailo request failed: %s", type(error).__name__)
            with contextlib.suppress(OSError):
                send_message(
                    self.request,
                    json.dumps({"ok": False, "error": str(error)}).encode(),
                )
        finally:
            if (
                self.server.engine.failed.is_set()
                or self.server.engine.restart_requested.is_set()
            ):
                threading.Thread(target=self.server.shutdown, daemon=True).start()


def main() -> None:
    """Start a local worker with explicit model hashes and socket permissions."""
    if os.name != "posix":
        raise RuntimeError("The shared Hailo worker requires a Linux host")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--endpoint", default="/run/hailo-shared/worker.sock")
    parser.add_argument("--model-cache", default="/config/model_cache")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    endpoint = Path(args.endpoint)
    endpoint.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if endpoint.exists():
        if not endpoint.is_socket():
            raise RuntimeError("Worker endpoint exists and is not a socket")
        with socket.socket(socket.AF_UNIX) as probe:
            try:
                probe.connect(str(endpoint))
            except ConnectionRefusedError:
                endpoint.unlink()
            else:
                raise RuntimeError("A worker already owns this socket")
    with open(args.manifest) as source:
        manifest = json.load(source)
    state_path = endpoint.with_name("models-state.json")
    face_enabled = True
    object_selection = None
    if state_path.exists():
        state = json.loads(state_path.read_text())
        face_enabled = state["face_models_enabled"]
        if type(face_enabled) is not bool:
            raise ValueError("Invalid persisted face model setting")
        object_selection = state.get("object")
    engine = Engine(
        manifest,
        face_models_enabled=face_enabled,
        state_path=state_path,
        object_selection=object_selection,
        cache_dir=Path(args.model_cache),
    )
    bound = False
    try:
        with Server(str(endpoint), engine) as server:
            bound = True
            os.chmod(endpoint, 0o600)

            def stop(_signum, _frame):
                threading.Thread(target=server.shutdown, daemon=True).start()

            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            monitor_stop = threading.Event()

            def monitor():
                last_log = time.monotonic()
                while not monitor_stop.wait(5):
                    engine.refresh_telemetry()
                    if time.monotonic() - last_log < 30:
                        continue
                    last_log = time.monotonic()
                    for name, model in engine.models.items():
                        logger.info(
                            "Shared Hailo %s completed=%d last_inference_ms=%.2f",
                            name,
                            model.completed,
                            model.last_ms,
                        )

            monitor_thread = threading.Thread(target=monitor, daemon=True)
            monitor_thread.start()
            logger.info("Shared Hailo worker ready at %s", endpoint)
            try:
                server.serve_forever(poll_interval=0.2)
            finally:
                monitor_stop.set()
                # Do not release native control handles while a sensor call
                # is still running. The container stop timeout is the outer bound.
                monitor_thread.join()
    finally:
        if bound:
            endpoint.unlink(missing_ok=True)
        engine.close()
    if engine.failed.is_set() or engine.restart_requested.is_set():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
