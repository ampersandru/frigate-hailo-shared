import itertools
import logging
import multiprocessing as mp
import queue
import random
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Queue, RawValue, Value
from multiprocessing.synchronize import Event as MpEvent
from typing import Any

import numpy as np
import zmq

from frigate.camera import CameraCounters, increment
from frigate.comms.object_detector_signaler import (
    DETECTION_TIMEOUT_S,
    ObjectDetectorPublisher,
    ObjectDetectorSubscriber,
    make_request,
    reply_topic,
    request_slot,
    slot_name,
)
from frigate.config import FrigateConfig
from frigate.const import (
    DETECTION_OUTPUT_SHAPE,
    DETECTION_OUTPUT_SIZE,
    PROCESS_PRIORITY_HIGH,
)
from frigate.detectors import (
    all_pipelined,
    create_detector,
    is_pipelined,
    model_detectors,
)
from frigate.detectors.detector_config import (
    BaseDetectorConfig,
    InputDTypeEnum,
    ModelConfig,
)
from frigate.util.builtin import EventsPerSecond, InferenceSpeed, load_labels
from frigate.util.image import SharedMemoryFrameManager, UntrackedSharedMemory
from frigate.util.process import FrigateProcess

from .util import tensor_transform

logger = logging.getLogger(__name__)

# A pipelined request unanswered this long stops being waited for and is counted
# as expired. Its result is still delivered if it is still its slot's latest
# request (a camera waits 5 s).
PENDING_EXPIRY_S = 2.0
# a send blocked this long counts as a dead detect thread
SEND_STUCK_S = 5.0


def next_request(detection_queue: Queue, backlog: dict[str, str]) -> str:
    """The next request to run, skipping any a later request for the same slot
    has superseded.

    A superseded request's camera has given up on it and overwritten its input,
    so running it is wasted work. The backlog holds at most one request per slot,
    and a newer request keeps its slot's place in line. Raises queue.Empty after
    1 s with nothing to run. It takes everything queued, so only a detector that
    is the queue's only consumer may use it.
    """
    if not backlog:
        request = detection_queue.get(timeout=1)
        backlog[request_slot(request)] = request

    while True:
        try:
            request = detection_queue.get_nowait()
        except queue.Empty:
            break

        backlog[request_slot(request)] = request

    return backlog.pop(next(iter(backlog)))


class ObjectDetector(ABC):
    @abstractmethod
    def detect(self, tensor_input: np.ndarray, threshold: float = 0.4) -> list:
        pass


class BaseLocalDetector(ObjectDetector):
    def __init__(
        self,
        detector_config: BaseDetectorConfig | None = None,
        labels: str | None = None,
        stop_event: MpEvent | None = None,
    ) -> None:
        self.fps = EventsPerSecond()
        if labels is None:
            self.labels: dict[int, str] = {}
        else:
            self.labels = load_labels(labels)

        if detector_config and detector_config.model:
            self.input_transform = tensor_transform(detector_config.model.input_tensor)
            self.dtype = detector_config.model.input_dtype
        else:
            self.input_transform = None
            self.dtype = InputDTypeEnum.int

        self.detect_api = create_detector(detector_config)

        # If the detector supports stop_event, pass it
        if hasattr(self.detect_api, "set_stop_event") and stop_event:
            self.detect_api.set_stop_event(stop_event)

    def _transform_input(self, tensor_input: np.ndarray) -> np.ndarray:
        # If the detector supports input transform offloading, return the frame unmodified
        if getattr(self.detect_api, "input_transform_offload", False) is True:
            return tensor_input

        if self.input_transform:
            tensor_input = np.transpose(tensor_input, self.input_transform)

        if self.dtype == InputDTypeEnum.float:
            tensor_input = tensor_input.astype(np.float32)
            tensor_input /= 255
        elif self.dtype == InputDTypeEnum.float_denorm:
            tensor_input = tensor_input.astype(np.float32)

        return tensor_input

    def detect(self, tensor_input: np.ndarray, threshold: float = 0.4) -> list:
        detections = []

        raw_detections = self.detect_raw(tensor_input)  # type: ignore[attr-defined]

        for d in raw_detections:
            if int(d[0]) not in self.labels:
                logger.warning(f"Raw Detect returned invalid label: {d}")
                continue
            if d[1] < threshold:
                break
            detections.append(
                (self.labels[int(d[0])], float(d[1]), (d[2], d[3], d[4], d[5]))
            )
        self.fps.update()
        return detections


class LocalObjectDetector(BaseLocalDetector):
    def detect_raw(self, tensor_input: np.ndarray) -> np.ndarray:
        tensor_input = self._transform_input(tensor_input)
        return self.detect_api.detect_raw(tensor_input=tensor_input)  # type: ignore[no-any-return]


class AsyncLocalObjectDetector(BaseLocalDetector):
    def async_send_input(self, tensor_input: np.ndarray, connection_id: str) -> None:
        tensor_input = self._transform_input(tensor_input)
        self.detect_api.send_input(connection_id, tensor_input)

    def async_receive_output(self) -> Any:
        return self.detect_api.receive_output()


def map_input_frame(
    frame_manager: SharedMemoryFrameManager, camera: str, model: ModelConfig
) -> np.ndarray | None:
    """Map a camera's detection input segment as this model's input tensor.

    The segment is sized for the largest configured model, so it can be larger
    than this model's input.
    """
    buf = frame_manager.write(camera)
    shape = (1, model.height, model.width, 3)

    if buf is None or len(buf) < model.height * model.width * 3:
        return None

    return np.ndarray(shape, dtype=np.uint8, buffer=buf)


class DetectorRunner(FrigateProcess):
    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        avg_speed: Any,
        start_time: Any,
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
    ) -> None:
        super().__init__(stop_event, PROCESS_PRIORITY_HIGH, name=name, daemon=True)
        self.detection_queue = detection_queue
        self.cameras = cameras
        self.avg_speed = InferenceSpeed(avg_speed)
        self.start_time = start_time
        self.config = config
        self.detector_config = detector_config
        self.outputs: dict[str, Any] = {}

    def create_output_shm(self, name: str) -> None:
        out_shm = UntrackedSharedMemory(name=f"out-{name}", create=False)
        out_np: np.ndarray = np.ndarray((20, 6), dtype=np.float32, buffer=out_shm.buf)
        self.outputs[name] = {"shm": out_shm, "np": out_np}

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)

        frame_manager = SharedMemoryFrameManager()
        object_detector = LocalObjectDetector(detector_config=self.detector_config)
        detector_publisher = ObjectDetectorPublisher()

        for name in self.cameras:
            self.create_output_shm(name)

        while not self.stop_event.is_set():
            try:
                connection_id = self.detection_queue.get(timeout=1)
            except queue.Empty:
                continue
            assert self.detector_config.model is not None
            input_frame = map_input_frame(
                frame_manager,
                connection_id,
                self.detector_config.model,
            )

            if input_frame is None:
                logger.warning(f"Failed to get frame {connection_id} from SHM")
                continue

            # detect and send the output. start_time is monotonic so the watchdog
            # doesn't mistake a wall clock step for a stuck detector
            mono_start = time.monotonic()
            self.start_time.value = mono_start
            detections = object_detector.detect_raw(input_frame)
            duration = time.monotonic() - mono_start

            if connection_id not in self.outputs:
                self.create_output_shm(connection_id)

            self.outputs[connection_id]["np"][:] = detections[:]
            detector_publisher.publish(connection_id)
            self.start_time.value = 0.0

            self.avg_speed.update(duration)

        detector_publisher.stop()
        logger.info("Exited detection process...")


class AsyncDetectorRunner(FrigateProcess):
    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        avg_speed: Any,
        start_time: Any,
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
    ) -> None:
        super().__init__(stop_event, PROCESS_PRIORITY_HIGH, name=name, daemon=True)
        self.detection_queue = detection_queue
        self.cameras = cameras
        self.avg_speed = InferenceSpeed(avg_speed)
        self.start_time = start_time
        self.config = config
        self.detector_config = detector_config
        self.outputs: dict[str, Any] = {}
        self._frame_manager: SharedMemoryFrameManager | None = None
        self._publisher: ObjectDetectorPublisher | None = None
        self._detector: AsyncLocalObjectDetector | None = None
        self.send_times: deque[float] = deque()

    def create_output_shm(self, name: str) -> None:
        out_shm = UntrackedSharedMemory(name=f"out-{name}", create=False)
        out_np: np.ndarray = np.ndarray((20, 6), dtype=np.float32, buffer=out_shm.buf)
        self.outputs[name] = {"shm": out_shm, "np": out_np}

    def _detect_worker(self) -> None:
        logger.info("Starting Detect Worker Thread")
        while not self.stop_event.is_set():
            try:
                connection_id = self.detection_queue.get(timeout=1)
            except queue.Empty:
                continue

            assert self._frame_manager is not None
            assert self.detector_config.model is not None
            input_frame = map_input_frame(
                self._frame_manager,
                connection_id,
                self.detector_config.model,
            )

            if input_frame is None:
                logger.warning(f"Failed to get frame {connection_id} from SHM")
                continue

            # mark start time and send to accelerator
            self.send_times.append(time.perf_counter())
            assert self._detector is not None
            self._detector.async_send_input(input_frame, connection_id)

    def _result_worker(self) -> None:
        logger.info("Starting Result Worker Thread")
        while not self.stop_event.is_set():
            assert self._detector is not None
            connection_id, detections = self._detector.async_receive_output()

            # Handle timeout case (queue.Empty) - just continue
            if connection_id is None:
                continue

            if not self.send_times:
                # guard; shouldn't happen if send/recv are balanced
                continue
            ts = self.send_times.popleft()
            duration = time.perf_counter() - ts

            if connection_id not in self.outputs:
                self.create_output_shm(connection_id)

            # write results and publish
            if detections is not None:
                self.outputs[connection_id]["np"][:] = detections[:]
            assert self._publisher is not None
            self._publisher.publish(connection_id)

            # update timers
            self.avg_speed.update(duration)
            self.start_time.value = 0.0

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)

        self._frame_manager = SharedMemoryFrameManager()
        self._publisher = ObjectDetectorPublisher()
        self._detector = AsyncLocalObjectDetector(
            detector_config=self.detector_config,
            stop_event=self.stop_event,
        )

        for name in self.cameras:
            self.create_output_shm(name)

        t_detect = threading.Thread(target=self._detect_worker, daemon=False)
        t_result = threading.Thread(target=self._result_worker, daemon=False)
        t_detect.start()
        t_result.start()

        try:
            while not self.stop_event.is_set():
                time.sleep(0.5)

            logger.info(
                "Stop event detected, waiting for detector threads to finish..."
            )

            # Wait for threads to finish processing
            t_detect.join(timeout=5)
            t_result.join(timeout=5)

            # Shutdown the AsyncDetector
            self._detector.detect_api.shutdown()

            self._publisher.stop()
        except Exception as e:
            logger.error(f"Error during async detector shutdown: {e}")
        finally:
            logger.info("Exited Async detection process...")


class PipelinedDetectorRunner(DetectorRunner):
    """Runs a detector that keeps several requests in flight.

    Results are paired with requests by request id (make_request): only the
    result of a slot's latest request is written to its output and published.
    Unanswered requests expire, and the detector is restarted when sent
    requests go unanswered or a worker thread dies or hangs.
    """

    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        avg_speed: Any,
        start_time: Any,
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
        restart_event: MpEvent,
        timeouts_total: Any,
        late_results_total: Any,
    ) -> None:
        super().__init__(
            name,
            detection_queue,
            cameras,
            avg_speed,
            start_time,
            config,
            detector_config,
            stop_event,
        )
        # set by ObjectDetectProcess.stop(): this process then exits by itself,
        # rather than being killed while a thread holds the queue's reader lock
        self.restart_event = restart_event
        # cumulative: requests that expired, or were superseded after being
        # sent, unanswered; and results dropped as not their slot's latest
        self.timeouts_total = timeouts_total
        self.late_results_total = late_results_total
        # Every detector takes requests from the one detection queue, and only
        # its sole consumer may take everything queued (next_request).
        assert detector_config.model is not None
        self.drain = len(config.devices_for_model(detector_config.model)) == 1
        # Each slot's input stays mapped, not closed after every request as in
        # DetectorRunner: a slot's next request can come before the result.
        self._frame_manager: SharedMemoryFrameManager | None = None
        self._publisher: ObjectDetectorPublisher | None = None
        self._detector: AsyncLocalObjectDetector | None = None
        # slot -> (its latest request, monotonic send time)
        self._latest: dict[str, tuple[str, float]] = {}
        # slots whose latest request is unanswered and not yet expired
        self._waiting: set[str] = set()
        # guards the above, start_time and the counters across threads
        self._lock = threading.Lock()
        # sends unanswered since the last delivered result
        self._unanswered = 0
        # when the send in progress began (monotonic), or 0
        self._sending_since = 0.0
        # set when a worker thread dies or hangs: no more requests are taken
        self._halt = threading.Event()

    # processes are started with forkserver, which pickles this object
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["_lock"], state["_halt"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()
        self._halt = threading.Event()

    def _stopping(self) -> bool:
        return self.stop_event.is_set() or self.restart_event.is_set()

    def _detect_worker(self) -> None:
        backlog: dict[str, str] = {}

        while not (self._stopping() or self._halt.is_set()):
            try:
                if self.drain:
                    request = next_request(self.detection_queue, backlog)
                else:
                    request = self.detection_queue.get(timeout=1)
            except queue.Empty:
                continue

            slot = request_slot(request)
            assert self._frame_manager is not None
            assert self.detector_config.model is not None
            input_frame = map_input_frame(
                self._frame_manager, slot, self.detector_config.model
            )

            if input_frame is None:
                logger.warning("Failed to get frame %s from SHM", slot)
                continue

            # recorded before the send: its result can arrive before send returns
            self._sent(slot, request)
            assert self._detector is not None
            self._sending_since = time.monotonic()

            try:
                self._detector.async_send_input(input_frame, request)
            finally:
                self._sending_since = 0.0

    def _result_worker(self) -> None:
        while not self._stopping():
            assert self._detector is not None
            request, detections = self._detector.async_receive_output()

            if request is None:
                continue

            slot = request_slot(request)
            duration = self._completed(slot, request)

            if duration is None:
                continue

            if slot not in self.outputs:
                self.create_output_shm(slot)

            # a failed request is published as no detections, never as the
            # slot's previous ones
            self.outputs[slot]["np"][:] = 0 if detections is None else detections[:]
            assert self._publisher is not None
            self._publisher.publish(request)
            # Unlike DetectorRunner's detect_raw() time, this is send to result,
            # so it includes the device's queue and a burst's wait, and only a
            # slot's latest request is averaged (the MQTT stats docs). If it
            # ever needs to mean device time again: report queue time
            # separately, or time only the device's own inference.
            self.avg_speed.update(duration)

    # The detector watchdog restarts this process once start_time is 10 s old.
    # start_time is set at the first send after the last delivered result, so a
    # restart means nothing usable came back for 10 s with work sent. A dropped
    # result is not progress. One unanswered send is forgiven: if it expires
    # with nothing else waiting, the clock is reset, so a quiet period after one
    # lost result does not restart. From the second unanswered send on, the
    # clock stays armed through expiries.
    def _sent(self, slot: str, request: str) -> None:
        with self._lock:
            if slot in self._waiting:
                self.timeouts_total.value += 1

            self._latest[slot] = (request, time.monotonic())
            self._waiting.add(slot)
            self._unanswered += 1

            if self.start_time.value == 0.0:
                self.start_time.value = time.monotonic()

    def _completed(self, slot: str, request: str) -> float | None:
        """The request's duration if it is its slot's latest, else None."""
        with self._lock:
            entry = self._latest.get(slot)

            if entry is None or entry[0] != request:
                self.late_results_total.value += 1
                return None

            self._waiting.discard(slot)
            self._unanswered = 0
            self._move_clock(time.monotonic() if self._waiting else 0.0)
            return time.monotonic() - entry[1]

    def _expire(self) -> None:
        cutoff = time.monotonic() - PENDING_EXPIRY_S

        with self._lock:
            old = [s for s in self._waiting if self._latest[s][1] < cutoff]

            for slot in old:
                self._waiting.discard(slot)
                self.timeouts_total.value += 1

            if old and not self._waiting and self._unanswered <= 1:
                self._move_clock(0.0)

    def _move_clock(self, value: float) -> None:
        """Restarts or disarms the clock, under _lock. Once halted it stays
        armed, so the watchdog restarts this process."""
        if not self._halt.is_set():
            self.start_time.value = value

    def run(self) -> None:
        self.pre_run_setup(self.config.logger)

        self._frame_manager = SharedMemoryFrameManager()
        self._publisher = ObjectDetectorPublisher()
        self._detector = AsyncLocalObjectDetector(
            detector_config=self.detector_config, stop_event=self.stop_event
        )

        for name in self.cameras:
            self.create_output_shm(name)

        t_detect = threading.Thread(target=self._detect_worker, daemon=False)
        # a plugin's receive may block for good; it must not keep this process
        # from exiting on a restart
        t_result = threading.Thread(target=self._result_worker, daemon=True)
        t_detect.start()
        t_result.start()

        try:
            while not (self.stop_event.wait(0.5) or self.restart_event.is_set()):
                self._expire()
                sending = self._sending_since
                stuck = sending and time.monotonic() - sending > SEND_STUCK_S

                if not self._halt.is_set() and (
                    stuck or not (t_detect.is_alive() and t_result.is_alive())
                ):
                    logger.error("A detector worker thread died or hung, restarting")

                    # Halted, the clock is armed and nothing resets it, so the
                    # watchdog restarts this process within 10-20 s.
                    with self._lock:
                        self._halt.set()

                        if self.start_time.value == 0.0:
                            self.start_time.value = time.monotonic()

            # A send or receive may take up to the plugin's own limit to return,
            # and the device must not be shut down under it. One deadline for
            # both, well inside stop()'s 30 s join.
            deadline = time.monotonic() + 15
            t_detect.join(timeout=12)
            t_result.join(timeout=max(0.0, deadline - time.monotonic()))
            self._detector.detect_api.shutdown()
        except Exception:
            logger.exception("Error during pipelined detector shutdown")
        finally:
            self._publisher.stop()
            logger.info("Exited pipelined detection process")


def _create_or_open(name: str, size: int) -> tuple[UntrackedSharedMemory, bool]:
    """A shared memory segment of this size, created or opened, and whether it
    was created. A segment of another size is left from an earlier run (an
    unclean exit, then a model change) and is recreated."""
    try:
        return UntrackedSharedMemory(name=name, create=True, size=size), True
    except FileExistsError:
        shm = UntrackedSharedMemory(name=name)

    if shm.size == size:
        return shm, False

    shm.close()
    shm.unlink()
    return UntrackedSharedMemory(name=name, create=True, size=size), True


def _unlink(name: str) -> bool:
    """Unlink a shared memory segment, if it exists."""
    try:
        shm = UntrackedSharedMemory(name=name)
    except FileNotFoundError:
        return False

    shm.close()
    shm.unlink()
    return True


def open_detection_shms(
    camera: str, slots: int, input_size: int
) -> list[tuple[UntrackedSharedMemory, bool]]:
    """Each of a camera's request slots' input and output shared memory.

    Returns (segment, created) for each, created or opened as needed. Slots
    past `slots`, left by an earlier run with more, are unlinked, as is a
    segment of the wrong size. Both can only be left by an earlier run: the
    slot count and input size are fixed for the life of the process, so a
    segment a runner has mapped is never recreated under the same name.
    """
    shms = []

    for index in range(slots):
        name = slot_name(camera, index)
        shms.append(_create_or_open(name, input_size))
        shms.append(_create_or_open(f"out-{name}", DETECTION_OUTPUT_SIZE))

    for index in itertools.count(slots):
        name = slot_name(camera, index)
        found = [_unlink(name), _unlink(f"out-{name}")]

        if not any(found):
            break

    return shms


class ObjectDetectProcess:
    def __init__(
        self,
        name: str,
        detection_queue: Queue,
        cameras: list[str],
        config: FrigateConfig,
        detector_config: BaseDetectorConfig,
        stop_event: MpEvent,
    ):
        self.name = name
        self.cameras = cameras
        self.detection_queue = detection_queue
        # stays 0 until the first inference, so stats can tell an idle detector
        self.avg_inference_speed = Value("d", 0.0)
        self.detection_start = Value("d", 0.0)
        # pipelined runners only, cumulative across restarts. Lock-free: one
        # writer at a time, and a killed runner must not leave a lock held.
        self.pipelined = False
        self.timeouts_total = RawValue("L", 0)
        self.late_results_total = RawValue("L", 0)
        self.restart_event: MpEvent | None = None
        self.detect_process: FrigateProcess | None = None
        self.config = config
        self.detector_config = detector_config
        self.stop_event = stop_event
        self.start_or_restart()

    def stop(self) -> None:
        # if the process has already exited on its own, just return
        if self.detect_process and self.detect_process.exitcode:
            return

        if self.detect_process is None:
            return

        if self.restart_event is not None:
            self.restart_event.set()

        logging.info("Waiting for detection process to exit gracefully...")
        self.detect_process.join(timeout=30)
        if self.detect_process.exitcode is None:
            logging.info("Detection process didn't exit. Force killing...")
            self.detect_process.kill()
            self.detect_process.join()
        logging.info("Detection process has exited...")

    def start_or_restart(self) -> None:
        if (self.detect_process is not None) and self.detect_process.is_alive():
            # A pipelined runner owns queue-reader threads. Ask it to stop before
            # joining, so a restart does not kill a thread holding the queue lock.
            if self.restart_event is not None:
                self.restart_event.set()
            logging.info("Waiting for detection process to exit gracefully...")
            self.detect_process.join(timeout=30)
            if self.detect_process.exitcode is None:
                # detection_start is set only after detection_queue.get()
                # returns. If it was reset during the grace period, the process
                # recovered and may be waiting on the shared queue again.
                if self.restart_event is None and self.detection_start.value == 0.0:
                    logging.info("Detection process recovered before restart")
                    return

                logging.info("Detection process didn't exit. Force killing...")
                self.detect_process.kill()
                self.detect_process.join()
            logging.info("Detection process has exited...")

        self.detection_start.value = 0.0

        self.pipelined = is_pipelined(self.detector_config)

        if self.pipelined:
            logger.info("Detector %s runs pipelined", self.name)

            if not all_pipelined(
                model_detectors(self.config, self.detector_config.model)
            ):
                logger.warning(
                    "Detector %s shares the detection queue with detectors that "
                    "are not pipelined, so results are not paired with requests",
                    self.name,
                )
            # after stop(): a stopping runner may still have armed the clock
            self.detection_start.value = 0.0
            self.restart_event = mp.Event()
            self.detect_process = PipelinedDetectorRunner(
                f"frigate.detector:{self.name}",
                self.detection_queue,
                self.cameras,
                self.avg_inference_speed,
                self.detection_start,
                self.config,
                self.detector_config,
                self.stop_event,
                self.restart_event,
                self.timeouts_total,
                self.late_results_total,
            )
            self.detect_process.start()
            return

        # Async send/receive backends
        if self.detector_config.type in ("memryx", "axelera"):
            self.detect_process = AsyncDetectorRunner(
                f"frigate.detector:{self.name}",
                self.detection_queue,
                self.cameras,
                self.avg_inference_speed,
                self.detection_start,
                self.config,
                self.detector_config,
                self.stop_event,
            )
        else:
            self.detect_process = DetectorRunner(
                f"frigate.detector:{self.name}",
                self.detection_queue,
                self.cameras,
                self.avg_inference_speed,
                self.detection_start,
                self.config,
                self.detector_config,
                self.stop_event,
            )
        self.detect_process.start()


@dataclass
class _RequestSlot:
    """One of a camera's request slots: its input and output buffers, and the
    shared memory an extra slot maps them from."""

    name: str
    input: np.ndarray
    output: np.ndarray
    shms: tuple[UntrackedSharedMemory, ...] = ()


def _map_request_slot(name: str, model_config: ModelConfig) -> _RequestSlot:
    """An extra request slot, mapped from the shared memory the app or the
    camera maintainer made for it (open_detection_shms)."""
    shm = UntrackedSharedMemory(name=name, create=False)
    out_shm = UntrackedSharedMemory(name=f"out-{name}", create=False)
    return _RequestSlot(
        name,
        np.ndarray(
            (1, model_config.height, model_config.width, 3),
            dtype=np.uint8,
            buffer=shm.buf,
        ),
        np.ndarray(DETECTION_OUTPUT_SHAPE, dtype=np.float32, buffer=out_shm.buf),
        (shm, out_shm),
    )


class RemoteObjectDetector:
    def __init__(
        self,
        name: str,
        labels: dict[int, str],
        detection_queue: Queue,
        model_config: ModelConfig,
        stop_event: MpEvent,
        *,
        request_ids: bool = False,
        regions_in_flight: int = 1,
        camera_counters: CameraCounters | None = None,
    ):
        if regions_in_flight > 1 and not request_ids:
            raise ValueError("several regions in flight need request ids")

        self.labels = labels
        self.name = name
        self.fps = EventsPerSecond()
        # class ids already warned about, so an incomplete labelmap logs once
        # per id instead of once per frame
        self.unnamed_class_ids: set[int] = set()
        self.detection_queue = detection_queue
        self.stop_event = stop_event
        self.regions_missed = (
            camera_counters.regions_missed_total
            if camera_counters is not None
            else None
        )
        self.shm = UntrackedSharedMemory(name=self.name, create=False)
        self.np_shm: np.ndarray = np.ndarray(
            (1, model_config.height, model_config.width, 3),
            dtype=np.uint8,
            buffer=self.shm.buf,
        )
        self.out_shm = UntrackedSharedMemory(name=f"out-{self.name}", create=False)
        self.out_np_shm: np.ndarray = np.ndarray(
            (20, 6), dtype=np.float32, buffer=self.out_shm.buf
        )
        self.detector_subscriber = ObjectDetectorSubscriber(
            name, slot_replies=regions_in_flight > 1
        )
        # For pipelined detectors: each request gets its own id, so a late reply
        # to an earlier request is never read as this one's. A random start keeps
        # a restarted camera from matching its predecessor's replies.
        self._seq = itertools.count(random.getrandbits(32)) if request_ids else None

        # the camera's own slot, then one per further region in flight (detect_many)
        self.slots = [_RequestSlot(name, self.np_shm, self.out_np_shm)] + [
            _map_request_slot(slot_name(name, index), model_config)
            for index in range(1, regions_in_flight)
        ]

    def detect(self, tensor_input: np.ndarray, threshold: float = 0.4) -> list:
        detections: list = []

        if self.stop_event.is_set():
            return detections

        if self._seq is not None:
            return self._detect_request(tensor_input, threshold)

        # Drain any stale detection results from the ZMQ buffer before making a new request
        # This prevents reading detection results from a previous request
        # NOTE: This should never happen, but can in some rare cases
        while True:
            try:
                self.detector_subscriber.socket.recv_string(flags=zmq.NOBLOCK)
            except zmq.Again:
                break

        # copy input to shared memory
        self.np_shm[:] = tensor_input[:]
        self.detection_queue.put(self.name)
        result = self.detector_subscriber.check_for_update()

        # if it timed out
        if result is None:
            self._count_missed(1)
            return detections

        return self._read(self.out_np_shm, threshold)

    def _detect_request(self, tensor_input: np.ndarray, threshold: float) -> list:
        assert self._seq is not None
        request = make_request(self.name, next(self._seq))
        self.np_shm[:] = tensor_input[:]
        self.detection_queue.put(request)

        if not self.detector_subscriber.wait_for(request):
            self._count_missed(1)
            return []

        return self._read(self.out_np_shm, threshold)

    def detect_many(
        self,
        regions: list,
        prepare: Callable[[Any], np.ndarray],
        threshold: float = 0.4,
    ) -> list[list]:
        """Each region's detections, in region order, for a camera with several
        request slots (with one, process_frames calls detect() per region).

        prepare(region) gives a region's input tensor, made only as a slot
        frees. One request is in flight per slot, a slot is refilled as soon as
        it is answered, and one deadline covers the whole frame: a region not
        answered by then gets no detections, and its late reply is discarded
        (the slot's next request has a new id).
        """
        results: list[list] = [[] for _ in regions]

        if self.stop_event.is_set():
            return results

        assert self._seq is not None
        todo = iter(enumerate(regions))
        free = deque(self.slots)
        # reply topic -> the slot and region it answers
        waiting: dict[str, tuple[_RequestSlot, int]] = {}
        deadline = time.monotonic() + DETECTION_TIMEOUT_S

        while True:
            while free and (item := next(todo, None)) is not None:
                index, region = item
                slot = free.popleft()
                request = make_request(slot.name, next(self._seq))
                slot.input[:] = prepare(region)[:]
                self.detection_queue.put(request)
                waiting[reply_topic(request)] = (slot, index)

            remaining = deadline - time.monotonic()

            if not waiting or remaining <= 0:
                break

            reply = self.detector_subscriber.check_for_update(remaining)

            # None is a timeout or a socket error: either way, stop waiting
            if reply is None:
                break

            answered = waiting.pop(reply, None)

            if answered is not None:
                slot, index = answered
                results[index] = self._read(slot.output, threshold)
                free.append(slot)

        # regions unanswered, or never sent, by the deadline
        missed = len(waiting) + sum(1 for _ in todo)

        if missed:
            self._count_missed(missed)

        return results

    def _count_missed(self, regions: int) -> None:
        if self.regions_missed is not None:
            increment(self.regions_missed, regions)

    def _read(self, output: np.ndarray, threshold: float) -> list:
        """The detections in an out buffer at or above threshold."""
        detections = []

        for d in output:
            if d[1] < threshold:
                break

            class_id = int(d[0])
            label = self.labels.get(class_id)

            if label is None:
                if class_id not in self.unnamed_class_ids:
                    self.unnamed_class_ids.add(class_id)
                    logger.warning(
                        "Detector returned class id %d for %s, which the labelmap does not name. Check that labelmap_path matches the model",
                        class_id,
                        self.name,
                    )
                continue

            detections.append((label, float(d[1]), (d[2], d[3], d[4], d[5])))
        self.fps.update()
        return detections

    def cleanup(self) -> None:
        self.detector_subscriber.stop()
        self.shm.unlink()
        self.out_shm.unlink()

        # The camera's own slot is unlinked above, as upstream does. The extra
        # slots are only closed: the app or the camera maintainer made them and
        # unlinks them.
        for slot in self.slots:
            for shm in slot.shms:
                shm.close()
