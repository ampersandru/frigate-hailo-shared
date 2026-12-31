import logging
import multiprocessing as mp
import os
import queue
import subprocess
import threading
import time
import urllib.request
from functools import partial
from typing import Literal

import cv2
import numpy as np
from pydantic import ConfigDict, Field

from frigate.const import MODEL_CACHE_DIR
from frigate.detectors.detection_api import DetectionApi
from frigate.detectors.detector_config import (
    BaseDetectorConfig,
)
from frigate.object_detection.util import RequestStore, ResponseStore
from frigate.util.runtime_deps import (
    ArchiveDest,
    ArchiveMapping,
    Artifact,
    ArtifactKind,
    RuntimeManifest,
    find_tool,
)

logger = logging.getLogger(__name__)
_ABANDONED_OBJECT_SESSIONS = []


# ----------------- Utility Functions ----------------- #


def preprocess_tensor(image: np.ndarray, model_w: int, model_h: int) -> np.ndarray:
    """
    Resize an image with unchanged aspect ratio using padding.
    Assumes input image shape is (H, W, 3).
    """
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]

    h, w = image.shape[:2]
    scale = min(model_w / w, model_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    padded_image = np.full((model_h, model_w, 3), 114, dtype=image.dtype)
    x_offset = (model_w - new_w) // 2
    y_offset = (model_h - new_h) // 2
    padded_image[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = (
        resized_image
    )
    return padded_image


# ----------------- Global Constants ----------------- #
DETECTOR_KEY = "hailo"
ARCH = None
H8_DEFAULT_MODEL = "yolov6n.hef"
H8L_DEFAULT_MODEL = "yolov6n.hef"
H8_DEFAULT_URL = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.14.0/hailo8/yolov6n.hef"
H8L_DEFAULT_URL = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.14.0/hailo8l/yolov6n.hef"
# Async mode: the most queued requests the scheduler runs as one burst. A burst
# loads the model's contexts once, so larger bursts amortize that load. Capped
# by the device's async queue.
ASYNC_BURST_MAX = 16
# how long receive_output waits for a result
ASYNC_WAIT_S = 1.0
# A send waits at most this long for a free slot and for the device to be
# ready, then raises. Longer than the pipelined runner's SEND_STUCK_S, so the
# runner restarts a stuck detector first.
ASYNC_SEND_LIMIT_S = 10.0
# the most of a camera's regions in flight at once (parallel_regions)
MAX_REGIONS_IN_FLIGHT = 4


def read_output(bindings) -> object:
    """A finished request's raw output, as to_detections takes it."""
    if len(bindings._output_names) == 1:
        return bindings.output().get_buffer()
    return {
        name: np.expand_dims(bindings.output(name).get_buffer(), axis=0)
        for name in bindings._output_names
    }


def to_detections(infer_results) -> np.ndarray:
    """Convert NMS-by-class output to Frigate's (20, 6) detections array."""
    if isinstance(infer_results, list) and len(infer_results) == 1:
        infer_results = infer_results[0]

    threshold = 0.4
    all_detections = []
    for class_id, detection_set in enumerate(infer_results):
        if not isinstance(detection_set, np.ndarray) or detection_set.size == 0:
            continue
        for det in detection_set:
            if det.shape[0] < 5:
                continue
            score = float(det[4])
            if score < threshold:
                continue
            all_detections.append([class_id, score, det[0], det[1], det[2], det[3]])

    if len(all_detections) == 0:
        detections_array = np.zeros((20, 6), dtype=np.float32)
    else:
        detections_array = np.array(all_detections, dtype=np.float32)
        if detections_array.shape[0] > 20:
            detections_array = detections_array[:20, :]
        elif detections_array.shape[0] < 20:
            pad = np.zeros((20 - detections_array.shape[0], 6), dtype=np.float32)
            detections_array = np.vstack((detections_array, pad))

    return detections_array


# HailoRT is installed at first start rather than shipped in the image. The
# tarball carries libhailort and hailortcli, the wheel the python bindings.
HAILORT_VERSION = "4.21.0"
HAILORT_RELEASE = (
    f"https://github.com/frigate-nvr/hailort/releases/download/v{HAILORT_VERSION}"
)
HAILORT_MAPPINGS = (
    ArchiveMapping("rootfs/usr/local/lib/", ArchiveDest.lib),
    ArchiveMapping("rootfs/usr/local/bin/", ArchiveDest.bin),
)
HAILORT_MANIFEST = RuntimeManifest(
    name=DETECTOR_KEY,
    version=HAILORT_VERSION,
    artifacts=(
        Artifact(
            url=f"{HAILORT_RELEASE}/hailort-debian12-amd64.tar.gz",
            sha256="0a57ac5f7cc8c2c3668133189d9285b55f498e8cb219797e203f6f5015fec4b3",
            kind=ArtifactKind.archive,
            mappings=HAILORT_MAPPINGS,
            machines=("x86_64",),
        ),
        Artifact(
            url=f"{HAILORT_RELEASE}/hailort-debian12-arm64.tar.gz",
            sha256="dd840548eb5d0d147c99aee2cb013d39d64be09c5bc63061171fcfacf4547b3f",
            kind=ArtifactKind.archive,
            mappings=HAILORT_MAPPINGS,
            machines=("aarch64",),
        ),
        Artifact(
            url=f"{HAILORT_RELEASE}/hailort-{HAILORT_VERSION}-cp311-cp311-linux_x86_64.whl",
            sha256="8112a973ab48095399b29d883f31987828df5861b8553f614c89f098a67b3fb6",
            kind=ArtifactKind.wheel,
            machines=("x86_64",),
        ),
        Artifact(
            url=f"{HAILORT_RELEASE}/hailort-{HAILORT_VERSION}-cp311-cp311-linux_aarch64.whl",
            sha256="658432a43573280d472f6402d7934669effe7f163ba3dffa31c50bbeeaa7c01d",
            kind=ArtifactKind.wheel,
            machines=("aarch64",),
        ),
    ),
    preload=(f"libhailort.so.{HAILORT_VERSION}",),
    import_check="hailo_platform",
)


def detect_hailo_arch():
    try:
        result = subprocess.run(
            [find_tool("hailortcli"), "fw-control", "identify"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            logger.error(f"Inference error: {result.stderr}")
            return None
        for line in result.stdout.split("\n"):
            if "Device Architecture" in line:
                if "HAILO8L" in line:
                    return "hailo8l"
                elif "HAILO8" in line:
                    return "hailo8"
        logger.error("Inference error: Could not determine Hailo architecture.")
        return None
    except Exception as e:
        logger.error(f"Inference error: {e}")
        return None


# ----------------- HailoAsyncInference Class ----------------- #
class HailoAsyncInference:
    def __init__(
        self,
        hef_path: str,
        input_store: RequestStore,
        output_store: ResponseStore,
        batch_size: int = 1,
        input_type: str | None = None,
        output_type: dict[str, str] | None = None,
        send_original_frame: bool = False,
        multi_process_service: bool = False,
    ) -> None:
        # when importing hailo it activates the driver
        # which leaves processes running even though it may not be used.
        try:
            import hailo_platform as hailo_api
            from hailo_platform import (
                HEF,
                FormatType,
                VDevice,
            )
        except ModuleNotFoundError:
            raise ImportError(
                "HailoRT is not installed. Frigate installs it at startup when a "
                "Hailo detector is configured; check the startup log for errors."
            ) from None

        self.input_store = input_store
        self.output_store = output_store
        self.service_enabled = multi_process_service
        self.service_error = None
        self.stopping = False
        self.service_watcher = None
        from frigate.util.hailo_diagnostics import ModelDiagnostics

        self.diagnostics = (
            ModelDiagnostics("object", hef_path) if multi_process_service else None
        )

        if self.diagnostics:
            self.diagnostics.details.update(
                async_mode=False, batch_size=batch_size, max_in_flight=1
            )

        from frigate.util.hailo_mps import vdevice_params

        params = vdevice_params(hailo_api, multi_process_service)

        if multi_process_service:
            from frigate.util.hailo_recovery import ServiceWatcher

            self.service_watcher = ServiceWatcher(
                lambda error: self.fail_service(error, during_close=True)
            )
        self.check_service(force=True)
        self.hef = HEF(hef_path)
        self.target = VDevice(params)
        self.infer_model = self.target.create_infer_model(hef_path)
        self.infer_model.set_batch_size(batch_size)

        if input_type is not None:
            self.infer_model.input().set_format_type(getattr(FormatType, input_type))

        if output_type is not None:
            for output_name, output_type in output_type.items():
                self.infer_model.output(output_name).set_format_type(
                    getattr(FormatType, output_type)
                )

        self.output_type = output_type
        self.send_original_frame = send_original_frame

    def fail_service(self, error, *, during_close=False):
        """Only a dedicated detector process may exit without stale SDK teardown."""
        if not self.service_enabled or (self.stopping and not during_close):
            return
        if self.service_error is None:
            self.service_error = error
            _ABANDONED_OBJECT_SESSIONS.append(self)
            if self.diagnostics:
                self.diagnostics.loaded = False
                self.diagnostics.details.update(
                    service_state="failed", reason="session_lost"
                )
                self.diagnostics.publish(force=True)
            logger.error(
                "Hailo object session lost; detector process must restart: %s", error
            )
        if mp.current_process().name.startswith("frigate.detector:"):
            os._exit(1)

    def check_service(self, force=False):
        """Reject stale sessions before submission, output access or cleanup."""
        if self.service_error is not None:
            raise RuntimeError(
                "Hailo object session is stale; process restart required"
            )
        if self.service_watcher is not None:
            try:
                self.service_watcher.check(force=force)
            except RuntimeError as error:
                self.fail_service(error, during_close=True)
                raise

    def begin_close(self):
        """A known stale client must never release into a new daemon."""
        if self.service_error is None:
            try:
                self.check_service(force=True)
            except RuntimeError:
                pass
        self.stopping = True
        if self.service_watcher is not None:
            self.service_watcher.close()
        return self.service_error is None

    def callback(
        self,
        completion_info,
        bindings_list: list,
        input_batch: list,
        request_ids: list[int],
        started: float,
    ):
        if completion_info.exception:
            self.fail_service(completion_info.exception)
            if self.diagnostics:
                self.diagnostics.record(
                    time.monotonic() - started,
                    False,
                    metadata={
                        "async_mode": False,
                        "batch_limit": 1,
                        "in_flight_at_submit": 1,
                    },
                )
            logger.error(f"Inference error: {completion_info.exception}")
        else:
            try:
                self.check_service()
            except RuntimeError:
                # Never raise through the native completion callback.
                return
            for i, bindings in enumerate(bindings_list):
                try:
                    if len(bindings._output_names) == 1:
                        result = bindings.output().get_buffer()
                    else:
                        result = {
                            name: np.expand_dims(
                                bindings.output(name).get_buffer(), axis=0
                            )
                            for name in bindings._output_names
                        }
                except (ValueError, TypeError, RuntimeError):
                    if self.diagnostics:
                        self.diagnostics.record(
                            time.monotonic() - started,
                            False,
                            metadata={
                                "async_mode": False,
                                "batch_limit": 1,
                                "in_flight_at_submit": 1,
                            },
                        )
                    logger.exception("Unable to decode Hailo object output")
                    return
                if self.diagnostics:
                    self.diagnostics.record(
                        time.monotonic() - started,
                        True,
                        metadata={
                            "async_mode": False,
                            "batch_limit": 1,
                            "in_flight_at_submit": 1,
                        },
                    )
                self.output_store.put(request_ids[i], (input_batch[i], result))

    def _create_bindings(self, configured_infer_model) -> object:
        if self.output_type is None:
            output_buffers = {
                output_info.name: np.empty(
                    self.infer_model.output(output_info.name).shape,
                    dtype=getattr(
                        np, str(output_info.format.type).split(".")[1].lower()
                    ),
                )
                for output_info in self.hef.get_output_vstream_infos()
            }
        else:
            output_buffers = {
                name: np.empty(
                    self.infer_model.output(name).shape,
                    dtype=getattr(np, self.output_type[name].lower()),
                )
                for name in self.output_type
            }
        return configured_infer_model.create_bindings(output_buffers=output_buffers)

    def get_input_shape(self) -> tuple[int, ...]:
        return self.hef.get_input_vstream_infos()[0].shape

    def run(self) -> None:
        job = None
        try:
            self.check_service(force=True)
            with self.infer_model.configure() as configured_infer_model:
                self.check_service(force=True)
                if self.diagnostics:
                    self.diagnostics.loaded = True
                    self.diagnostics.publish(force=True)
                while True:
                    self.check_service()
                    batch_data = self.input_store.get()

                    if batch_data is None:
                        break

                    request_id, frame_data = batch_data
                    started = time.monotonic()
                    preprocessed_batch = [frame_data]
                    request_ids = [request_id]
                    input_batch = preprocessed_batch  # non-send_original_frame mode

                    bindings_list = []
                    for frame in preprocessed_batch:
                        bindings = self._create_bindings(configured_infer_model)
                        bindings.input().set_buffer(np.array(frame))
                        bindings_list.append(bindings)
                    self.check_service()
                    configured_infer_model.wait_for_async_ready(timeout_ms=10000)
                    job = configured_infer_model.run_async(
                        bindings_list,
                        partial(
                            self.callback,
                            input_batch=input_batch,
                            request_ids=request_ids,
                            bindings_list=bindings_list,
                            started=started,
                        ),
                    )

                if job is not None:
                    job.wait(10000)
        finally:
            if self.diagnostics:
                self.diagnostics.close()


class HailoPipeline:
    """Async mode: single requests in flight, up to the device's async queue.

    The scheduler runs whatever is queued as one burst of up to `burst` frames,
    loading the model's contexts once per burst rather than once per frame.
    No scheduler threshold or timeout is set, so a lone request is not delayed.
    """

    def __init__(
        self, engine: HailoAsyncInference, batch_size=4, max_in_flight=16
    ) -> None:
        self._check_service = getattr(engine, "check_service", lambda **kwargs: None)
        self._fail_service = getattr(engine, "fail_service", lambda error: None)
        self._check_service(force=True)
        model = engine.infer_model
        burst = min(batch_size, max_in_flight)
        while True:
            self._check_service(force=True)
            cim, self.burst = self._configure(model, burst)
            self._check_service(force=True)
            # the queue size is known only once configured, and must be read
            # before shutdown (a shut down model is unusable)
            self.queue_size = min(cim.get_async_queue_size(), max_in_flight)
            if self.queue_size < 1:
                cim.shutdown()
                raise RuntimeError("Hailo async queue has no available capacity")
            if self.burst <= self.queue_size:
                break
            cim.shutdown()
            burst = self.queue_size
        self.cim = cim
        self.diagnostics = getattr(engine, "diagnostics", None)
        self.started = {}
        self.call_details = {}
        if self.diagnostics:
            self.diagnostics.loaded = True
            self.diagnostics.details.update(
                async_mode=True,
                requested_batch_size=batch_size,
                requested_max_in_flight=max_in_flight,
                batch_size=self.burst,
                max_in_flight=self.queue_size,
            )
            self.diagnostics.publish(force=True)
        # one set of bindings per request the device can hold: a request owns
        # its set from send until its callback
        self._free: queue.Queue = queue.Queue()
        try:
            for _ in range(self.queue_size):
                self._free.put(engine._create_bindings(cim))
        except Exception:
            cim.shutdown()
            raise
        self._results: queue.Queue = queue.Queue()
        self.error: BaseException | None = None
        self._closing = False

    @staticmethod
    def _configure(model, burst: int):
        """Configure the model for the largest batch it accepts, halving from
        `burst` (a model or device may refuse a large batch)."""
        while True:
            model.set_batch_size(burst)
            try:
                return model.configure(), burst
            except Exception as e:
                if burst == 1 or "batch" not in str(e).lower():
                    raise
                logger.warning(
                    "Hailo: configure failed at batch %d (%s), trying %d",
                    burst,
                    e,
                    burst // 2,
                )
                burst //= 2

    def send(self, request: str, tensor: np.ndarray) -> None:
        """Start inference on one preprocessed tensor.

        Its result comes back from receive() under `request`. Waits for a free
        bindings slot.
        """
        self._check_service()
        # HailoRT shuts the pipeline down after a failed request
        if self.error is not None:
            raise RuntimeError(f"Hailo pipeline stopped: {self.error}")
        # A device that stops finishing requests blocks here, and the runner
        # restarts the detector; the raise only ends the send. One deadline
        # covers both waits, so a send never outlasts the runner's join at exit.
        deadline = time.monotonic() + ASYNC_SEND_LIMIT_S
        try:
            bindings = self._free.get(timeout=ASYNC_SEND_LIMIT_S)
        except queue.Empty:
            raise RuntimeError("Hailo: no request finished") from None
        if bindings is None:  # close() woke this send
            raise RuntimeError("Hailo pipeline closed")
        try:
            bindings.input().set_buffer(tensor)
            self.started[request] = time.monotonic()
            left_ms = int((deadline - time.monotonic()) * 1000)
            if left_ms <= 0:
                raise RuntimeError("Hailo: no request finished")
            self.cim.wait_for_async_ready(timeout_ms=left_ms)
            if self._closing:
                raise RuntimeError("Hailo pipeline closed")
            self.call_details[request] = {
                "async_mode": True,
                "batch_limit": self.burst,
                "in_flight_at_submit": len(self.started),
            }
            self.cim.run_async(
                [bindings], partial(self._done, bindings=bindings, request=request)
            )
        except Exception:
            started = self.started.pop(request, None)
            metadata = self.call_details.pop(request, None)
            if self.diagnostics and started is not None:
                self.diagnostics.record(
                    time.monotonic() - started, False, metadata=metadata
                )
            self._free.put(bindings)
            raise

    def _done(self, completion_info, bindings, request: str) -> None:
        # Runs on HailoRT's completion thread, so nothing may escape. The result
        # is postprocessed before the bindings go back: HailoRT's NMS output is
        # views into the bindings' buffer, which the next request overwrites.
        success = False
        try:
            if completion_info.exception:
                self._fail_service(completion_info.exception)
                # The first error ends the pipeline. HailoRT then aborts the
                # rest, and close() aborts what is in flight, so neither is
                # logged.
                if self.error is None and not self._closing:
                    logger.error("Inference error: %s", completion_info.exception)
                self.error = self.error or completion_info.exception
            else:
                self._check_service()
                self._results.put((request, to_detections(read_output(bindings))))
                success = True
        except Exception as e:
            # left unanswered: the runner expires it
            logger.error("Hailo: result for %s lost: %s", request, e)
        finally:
            started = self.started.pop(request, None)
            metadata = self.call_details.pop(request, None)
            if self.diagnostics and started is not None:
                self.diagnostics.record(
                    time.monotonic() - started, success, metadata=metadata
                )
            self._free.put(bindings)

    def receive(self) -> tuple[str | None, np.ndarray | None]:
        """The next finished request and its detections, or (None, None) after
        ASYNC_WAIT_S with nothing finished."""
        try:
            return self._results.get(timeout=ASYNC_WAIT_S)
        except queue.Empty:
            return None, None

    def close(self) -> None:
        """Stop taking sends, wake a waiting one, and shut the pipeline down."""
        if self._closing:
            return
        self._closing = True
        self._free.put(None)  # wakes a send waiting for a slot
        self._check_service(force=True)
        self.cim.shutdown()
        self._check_service(force=True)
        self.cim.__exit__(None, None, None)
        self.cim = None
        if self.diagnostics:
            self.diagnostics.close()


# ----------------- HailoDetector Class ----------------- #
class HailoDetector(DetectionApi):
    type_key = DETECTOR_KEY
    runtime_manifest = HAILORT_MANIFEST

    @classmethod
    def ensure_dependencies(cls):
        """Packaged MPS images already pin the matching wheel and native library."""
        if os.environ.get("HAILO_MPS_PACKAGED_RUNTIME") != "1":
            super().ensure_dependencies()

    @classmethod
    def activate_dependencies(cls):
        """Never preload a cached stock SDK over the image's MPS runtime."""
        if os.environ.get("HAILO_MPS_PACKAGED_RUNTIME") != "1":
            super().activate_dependencies()

    @classmethod
    def pipelined(cls, detector_config):
        return detector_config.async_mode

    @classmethod
    def regions_in_flight(cls, detector_config):
        return detector_config.parallel_regions

    def set_stop_event(self, stop_event):
        self.stop_event = stop_event

    def __init__(self, detector_config: "HailoDetectorConfig"):
        global ARCH
        self.activate_dependencies()
        # Do not open a direct control probe while the service owns inference.
        if detector_config.multi_process_service:
            if not detector_config.model.path:
                raise ValueError(
                    "Hailo MPS requires an explicit model.path or Frigate+ model"
                )
            ARCH = None
        else:
            ARCH = detect_hailo_arch()
        self.cache_dir = MODEL_CACHE_DIR
        self.device_type = detector_config.device
        self.model_height = (
            detector_config.model.height
            if hasattr(detector_config.model, "height")
            else None
        )
        self.model_width = (
            detector_config.model.width
            if hasattr(detector_config.model, "width")
            else None
        )
        self.model_type = (
            detector_config.model.model_type
            if hasattr(detector_config.model, "model_type")
            else None
        )
        self.tensor_format = (
            detector_config.model.input_tensor
            if hasattr(detector_config.model, "input_tensor")
            else None
        )
        self.pixel_format = (
            detector_config.model.input_pixel_format
            if hasattr(detector_config.model, "input_pixel_format")
            else None
        )
        self.input_dtype = (
            detector_config.model.input_dtype
            if hasattr(detector_config.model, "input_dtype")
            else None
        )
        self.output_type = "FLOAT32"
        self.set_path_and_url(detector_config.model.path)
        self.working_model_path = self.check_and_prepare()

        self.batch_size = 1
        self.input_store = RequestStore()
        self.response_store = ResponseStore()
        self.pipeline: HailoPipeline | None = None

        try:
            logger.debug(f"[INIT] Loading HEF model from {self.working_model_path}")
            self.inference_engine = HailoAsyncInference(
                self.working_model_path,
                self.input_store,
                self.response_store,
                self.batch_size,
                multi_process_service=detector_config.multi_process_service,
            )
            self.input_shape = self.inference_engine.get_input_shape()
            logger.debug(f"[INIT] Model input shape: {self.input_shape}")
            if detector_config.async_mode:
                self.pipeline = HailoPipeline(
                    self.inference_engine,
                    detector_config.batch_size,
                    detector_config.max_in_flight,
                )
                logger.info(
                    "Hailo async mode: up to %d requests in flight, bursts of up to %d",
                    self.pipeline.queue_size,
                    self.pipeline.burst,
                )
            else:
                self.inference_thread = threading.Thread(
                    target=self.inference_engine.run, daemon=True
                )
                self.inference_thread.start()
        except Exception as e:
            logger.error(f"[INIT] Failed to initialize HailoAsyncInference: {e}")
            raise

    def set_path_and_url(self, path: str = None):
        if not path:
            self.model_path = None
            self.url = None
            return
        if self.is_url(path):
            self.url = path
            self.model_path = None
        else:
            self.model_path = path
            self.url = None

    def is_url(self, url: str) -> bool:
        return (
            url.startswith("http://")
            or url.startswith("https://")
            or url.startswith("www.")
        )

    @staticmethod
    def extract_model_name(path: str = None, url: str = None) -> str:
        if path and path.endswith(".hef"):
            return os.path.basename(path)
        elif url and url.endswith(".hef"):
            return os.path.basename(url)
        else:
            if ARCH == "hailo8":
                return H8_DEFAULT_MODEL
            else:
                return H8L_DEFAULT_MODEL

    @staticmethod
    def download_model(url: str, destination: str):
        if not url.endswith(".hef"):
            raise ValueError("Invalid model URL. Only .hef files are supported.")
        try:
            urllib.request.urlretrieve(url, destination)
            logger.debug(f"Downloaded model to {destination}")
        except Exception as e:
            raise RuntimeError(f"Failed to download model from {url}: {str(e)}") from e

    def check_and_prepare(self) -> str:
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
        model_name = self.extract_model_name(self.model_path, self.url)
        cached_model_path = os.path.join(self.cache_dir, model_name)
        if not self.model_path and not self.url:
            if os.path.exists(cached_model_path):
                logger.debug(f"Model found in cache: {cached_model_path}")
                return cached_model_path
            else:
                logger.debug(f"Downloading default model: {model_name}")
                if ARCH == "hailo8":
                    self.download_model(H8_DEFAULT_URL, cached_model_path)
                else:
                    self.download_model(H8L_DEFAULT_URL, cached_model_path)
        elif self.url:
            logger.debug(f"Downloading model from URL: {self.url}")
            self.download_model(self.url, cached_model_path)
        elif self.model_path:
            if os.path.exists(self.model_path):
                logger.debug(f"Using existing model at: {self.model_path}")
                return self.model_path
            else:
                raise FileNotFoundError(f"Model file not found at: {self.model_path}")
        return cached_model_path

    def detect_raw(self, tensor_input):
        self.inference_engine.check_service()
        tensor_input = self.preprocess(tensor_input)

        if isinstance(tensor_input, np.ndarray) and len(tensor_input.shape) == 3:
            tensor_input = np.expand_dims(tensor_input, axis=0)

        request_id = self.input_store.put(tensor_input)

        try:
            _, infer_results = self.response_store.get(request_id, timeout=1.0)
        except TimeoutError:
            logger.error(
                f"Timeout waiting for inference results for request {request_id}"
            )

            if not self.inference_thread.is_alive():
                raise RuntimeError(
                    "HailoRT inference thread has stopped, restart required."
                ) from None

            return np.zeros((20, 6), dtype=np.float32)

        return to_detections(infer_results)

    # async mode, under PipelinedDetectorRunner
    def send_input(self, request: str, tensor_input: np.ndarray) -> None:
        """Start inference on a request (see DetectionApi.pipelined)."""
        assert self.pipeline is not None
        # preprocess makes a new array, so the device never reads the shared
        # memory the camera writes its next region into
        self.pipeline.send(request, self.preprocess(tensor_input))

    def receive_output(self) -> tuple[str | None, np.ndarray | None]:
        """A finished request and its detections (see DetectionApi.pipelined)."""
        # shutdown() may clear the pipeline while the result thread is here
        pipeline = self.pipeline
        if pipeline is None:
            return None, None
        return pipeline.receive()

    def shutdown(self) -> None:
        """Use the generation-aware close order for both async and serial modes."""
        self.close()

    def preprocess(self, image):
        if isinstance(image, np.ndarray):
            processed = preprocess_tensor(
                image, self.input_shape[1], self.input_shape[0]
            )
            return np.expand_dims(processed, axis=0)
        else:
            raise ValueError("Unsupported image format for preprocessing")

    def close(self):
        """Properly shuts down the inference engine and releases the VDevice."""
        logger.debug("[CLOSE] Closing HailoDetector")
        if not hasattr(self, "inference_engine") or getattr(self, "_closed", False):
            return
        self._closed = True
        if hasattr(self, "inference_thread") and self.inference_thread.is_alive():
            self.input_store.input_queue.put(None)
            self.inference_thread.join(timeout=15)
            if self.inference_thread.is_alive():
                logger.error(
                    "Hailo inference did not stop; preserving live buffers until process exit"
                )
                return
        if not self.inference_engine.begin_close():
            return
        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None:
            pipeline.close()
            self.pipeline = None
        self.inference_engine.infer_model = None
        self.inference_engine.target.release()

    def __del__(self):
        """Destructor to ensure cleanup when the object is deleted."""
        self.close()


# ----------------- HailoDetectorConfig Class ----------------- #
class HailoDetectorConfig(BaseDetectorConfig):
    """Hailo detector using HEF models and the HailoRT SDK for inference on Hailo hardware."""

    model_config = ConfigDict(
        title="Hailo",
    )

    type: Literal[DETECTOR_KEY]
    multi_process_service: bool = Field(
        default=False,
        title="Use HailoRT sharing service",
        description="Share the accelerator with other processes through HailoRT MPS. Automatically enabled when Hailo face or bird models are enabled. Requires a service-enabled runtime and a Frigate restart.",
    )
    device: str = Field(
        default="PCIe",
        title="Device Type",
        description="The device to use for Hailo inference (e.g. 'PCIe', 'M.2').",
    )
    async_mode: bool = Field(
        default=False,
        title="Async Mode",
        description="Keep many requests in flight so the device runs queued requests in bursts. Faster for models with several contexts.",
    )
    batch_size: int = Field(
        default=4,
        ge=1,
        le=16,
        title="Maximum object batch size",
        description="Maximum object burst in async mode, 1 to 16. Larger bursts may delay other models. Requires restart.",
    )
    max_in_flight: int = Field(
        default=16,
        ge=1,
        le=64,
        title="Maximum outstanding object requests",
        description="Bound request buffers and queued work in async mode, 1 to 64. Effective batch is capped by this limit and SDK capacity. Requires restart.",
    )
    parallel_regions: int = Field(
        default=1,
        ge=1,
        le=MAX_REGIONS_IN_FLIGHT,
        title="Parallel Regions",
        description="How many of a camera's regions are in flight at once. Used only in async mode, when this is the only detector.",
    )
