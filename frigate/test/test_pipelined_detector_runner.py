"""PipelinedDetectorRunner: results paired with requests, expiry and restarts.

The round trip tests run the real runner (in a thread), shared memory and ZMQ
proxy in one process; only the detector is faked. Each fake result carries the
input frame's pixel value as its score, so a result written for the wrong
request is visible.
"""

import multiprocessing as mp
import os
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import DEFAULT, patch

import numpy as np
from pydantic import parse_obj_as

from frigate.camera import CameraCounters
from frigate.comms.object_detector_signaler import (
    DetectorProxy,
    ObjectDetectorSubscriber,
    make_request,
)
from frigate.config import DetectorConfig
from frigate.const import CACHE_DIR
from frigate.detectors import all_pipelined, api_types
from frigate.object_detection import base
from frigate.stats.util import get_detector_stats
from frigate.test.detection_helpers import CAM, H, W, make_camera, make_camera_shms

ZMQ_SETTLE_S = 0.5  # let sockets connect before the first publish


def pixel_value(frame: np.ndarray) -> float:
    return float(frame.flat[0])


def result_for(value: float) -> np.ndarray:
    out = np.zeros((20, 6), np.float32)
    out[0] = (0, value / 255, 0.1, 0.1, 0.2, 0.2)
    return out


def wait_until(condition, timeout: float = 5) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def armed_for_restart(runner) -> bool:
    """Halted, with a clock the watchdog will find stuck within 20 s."""
    return runner._halt.is_set() and runner.start_time.value > 0.0


def make_runner(
    detection_queue,
    stop_event,
    model=None,
    detectors=1,
    detector_config=None,
):
    return base.PipelinedDetectorRunner(
        "test",
        detection_queue,
        [CAM],
        SimpleNamespace(value=0.0),
        SimpleNamespace(value=0.0),
        SimpleNamespace(
            logger=None, devices_for_model=lambda model: list(range(detectors))
        ),
        detector_config
        or SimpleNamespace(model=model or SimpleNamespace(height=H, width=W)),
        stop_event,
        threading.Event(),
        SimpleNamespace(value=0),
        SimpleNamespace(value=0),
    )


def detector_cfg(det_type: str, **fields):
    return parse_obj_as(DetectorConfig, {"type": det_type, "model": {}, **fields})


def start_process(cfg) -> tuple[str, base.ObjectDetectProcess]:
    """The one runner ObjectDetectProcess starts for cfg, and the process."""
    with patch.multiple(
        base,
        DetectorRunner=DEFAULT,
        AsyncDetectorRunner=DEFAULT,
        PipelinedDetectorRunner=DEFAULT,
    ) as runners:
        process = base.ObjectDetectProcess(
            "d",
            queue.Queue(),
            [],
            SimpleNamespace(
                devices_for_model=lambda model: [
                    __import__(
                        "frigate.detectors.device", fromlist=["parse_device"]
                    ).parse_device(cfg.type)
                ]
            ),
            cfg,
            threading.Event(),
        )
    (started,) = [name for name, r in runners.items() if r.called]
    return started, process


class FastQueue(queue.Queue):
    """Lets the detect thread see a stop within 50 ms rather than 1 s."""

    def get(self, block=True, timeout=None):  # type: ignore[override]
        return super().get(block, 0.05)


class ManualDetector:
    """Inputs are recorded; results are delivered by the test."""

    def __init__(self) -> None:
        self.sent: queue.Queue = queue.Queue()
        self.results: queue.Queue = queue.Queue()
        self.detect_api = SimpleNamespace(shutdown=lambda: None)
        # if set, answer inside async_send_input and return once it is true
        self.handled = None
        self.fail_next_send = False
        self.fail_next_receive = False
        self.hang: threading.Event | None = None

    def async_send_input(self, frame: np.ndarray, request: str) -> None:
        if self.fail_next_send:
            self.fail_next_send = False
            raise RuntimeError("injected: the detect thread dies")
        self.sent.put((request, pixel_value(frame)))
        if self.hang:
            self.hang.wait(10)
        if self.handled:
            self.results.put((request, result_for(pixel_value(frame))))
            if not wait_until(self.handled, 2):
                raise AssertionError("the runner never handled the answer")

    def async_receive_output(self):
        if self.fail_next_receive:
            self.fail_next_receive = False
            raise RuntimeError("injected: the result thread dies")
        try:
            return self.results.get(timeout=0.05)
        except queue.Empty:
            return None, None


class TestNextRequest(unittest.TestCase):
    def test_a_newer_request_supersedes_and_keeps_its_slots_turn(self):
        q: queue.Queue = queue.Queue()
        for request in ("a/1", "b/1", "a/2"):
            q.put(request)
        backlog: dict[str, str] = {}
        self.assertEqual(base.next_request(q, backlog), "a/2")
        self.assertEqual(base.next_request(q, backlog), "b/1")
        with self.assertRaises(queue.Empty):
            base.next_request(FastQueue(), backlog)


class TestSeveralDetectors(unittest.TestCase):
    def test_a_runner_sharing_the_queue_takes_one_request_at_a_time(self):
        q: queue.Queue = queue.Queue()
        for request in ("a/1", "a/2"):
            q.put(request)
        runner = make_runner(q, threading.Event(), detectors=2)
        self.assertFalse(runner.drain)
        runner._frame_manager = SimpleNamespace(  # type: ignore[assignment]
            write=lambda name: bytearray(H * W * 3)
        )
        runner.detector_config.model = SimpleNamespace(
            height=H, width=W, input_dtype="int"
        )
        sent = []

        def send(frame, request):
            sent.append(request)
            if len(sent) == 2:
                runner.stop_event.set()

        runner._detector = SimpleNamespace(async_send_input=send)  # type: ignore[assignment]
        runner._detect_worker()
        self.assertEqual(sent, ["a/1", "a/2"], "nothing superseded")


class RunnerHarness(unittest.TestCase):
    """CAM's shared memory, the ZMQ proxy and a detection queue, for a runner
    run in a thread. Holds no tests, so other modules can build on it."""

    def setUp(self) -> None:
        super().setUp()
        os.makedirs(CACHE_DIR, exist_ok=True)
        self.input, self.out = make_camera_shms(self)
        self.proxy = DetectorProxy()
        self.addCleanup(self.proxy.stop)
        # no expiry from a slow test host, except where a test asks for one
        for p in (
            patch.object(base, "PENDING_EXPIRY_S", 60),
            patch.object(base.FrigateProcess, "pre_run_setup", lambda *a, **k: None),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.stop_event = threading.Event()
        self.queue = FastQueue()

    def run_in_thread(self, runner: base.PipelinedDetectorRunner) -> None:
        thread = threading.Thread(target=runner.run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 20)
        self.addCleanup(self.stop_event.set)

    def camera(self, regions_in_flight: int = 1) -> base.RemoteObjectDetector:
        camera = base.RemoteObjectDetector(
            CAM,
            {0: "thing"},
            self.queue,
            SimpleNamespace(height=H, width=W, input_dtype="int"),
            self.stop_event,
            request_ids=True,
            regions_in_flight=regions_in_flight,
            camera_counters=CameraCounters(),
        )
        self.addCleanup(camera.detector_subscriber.stop)
        for slot in camera.slots:
            for shm in slot.shms:
                self.addCleanup(shm.close)
        time.sleep(ZMQ_SETTLE_S)
        return camera


class TestRoundTrip(RunnerHarness):
    def setUp(self) -> None:
        super().setUp()
        self.detector = ManualDetector()
        p = patch.object(
            base, "AsyncLocalObjectDetector", lambda **kwargs: self.detector
        )
        p.start()
        self.addCleanup(p.stop)
        self.runner = make_runner(
            self.queue,
            self.stop_event,
            SimpleNamespace(height=H, width=W, input_dtype="int"),
        )
        self.run_in_thread(self.runner)
        self.subscriber = ObjectDetectorSubscriber(CAM)
        self.addCleanup(self.subscriber.stop)
        self.seq = 0

    def send(self, value: int, request: str | None = None) -> str:
        """As a camera does: write the input and queue a new request."""
        if self.seq == 0:
            time.sleep(ZMQ_SETTLE_S)  # let sockets connect before the first reply
        self.seq += 1
        request = request or make_request(CAM, self.seq)
        self.input[:] = value
        self.queue.put(request)
        return request

    def score(self) -> int:
        return round(float(self.out[0][1]) * 255)

    def test_a_late_result_is_never_written_over_a_newer_request(self):
        first = self.send(1)
        self.assertEqual(self.detector.sent.get(timeout=5), (first, 1))
        newer = self.send(2)
        self.assertEqual(self.detector.sent.get(timeout=5), (newer, 2))

        self.detector.results.put((first, result_for(1)))
        self.assertTrue(wait_until(lambda: self.runner.late_results_total.value == 1))
        self.assertFalse(self.out.any(), "stale result written to the output")

        self.detector.results.put((newer, result_for(2)))
        self.assertTrue(self.subscriber.wait_for(newer))
        self.assertEqual(self.score(), 2)

    def test_a_missing_result_is_expired_and_forgiven(self):
        with patch.object(base, "PENDING_EXPIRY_S", 0.2):
            self.send(1)
            self.detector.sent.get(timeout=5)
            self.assertTrue(wait_until(lambda: self.runner.timeouts_total.value == 1))
        self.assertEqual(self.runner._waiting, set())
        self.assertEqual(self.runner.start_time.value, 0.0)

        before = time.monotonic()
        request = self.send(4)
        self.detector.sent.get(timeout=5)
        self.assertGreaterEqual(self.runner.start_time.value, before, "armed afresh")
        self.detector.results.put((request, result_for(4)))
        self.assertTrue(self.subscriber.wait_for(request))
        self.assertEqual(self.score(), 4)
        self.assertTrue(wait_until(lambda: self.runner.start_time.value == 0.0))

    def test_an_expired_request_still_gets_its_late_result(self):
        with patch.object(base, "PENDING_EXPIRY_S", 0.2):
            request = self.send(8)
            self.detector.sent.get(timeout=5)
            self.assertTrue(wait_until(lambda: self.runner.timeouts_total.value == 1))
        self.detector.results.put((request, result_for(8)))
        self.assertTrue(self.subscriber.wait_for(request))
        self.assertEqual(self.score(), 8)
        self.assertEqual(self.runner.late_results_total.value, 0)

    def test_a_restart_ends_the_run_loop_and_shuts_the_detector_down(self):
        shutdown = threading.Event()
        self.detector.detect_api = SimpleNamespace(shutdown=shutdown.set)
        self.runner.restart_event.set()
        self.assertTrue(shutdown.wait(10), "the run loop never exited")

    def test_a_send_that_returns_is_not_stuck(self):
        with patch.object(base, "SEND_STUCK_S", 0.3):
            request = self.send(5)
            self.detector.sent.get(timeout=5)
            self.detector.results.put((request, result_for(5)))
            self.assertTrue(self.subscriber.wait_for(request))
            time.sleep(0.8)  # a tick past SEND_STUCK_S
        self.assertEqual(self.runner.start_time.value, 0.0)

    def test_a_dead_detect_thread_arms_a_restart(self):
        self.detector.fail_next_send = True
        self.send(1)
        self.assertTrue(wait_until(lambda: armed_for_restart(self.runner)))

    def test_a_send_that_never_returns_arms_a_restart(self):
        self.detector.hang = threading.Event()
        self.addCleanup(self.detector.hang.set)
        with patch.object(base, "SEND_STUCK_S", 0.3):
            self.send(1)
            self.assertTrue(wait_until(lambda: armed_for_restart(self.runner)))

    def test_a_dead_result_thread_stops_requests_being_taken(self):
        self.detector.fail_next_receive = True
        self.assertTrue(wait_until(lambda: armed_for_restart(self.runner)))
        time.sleep(0.1)  # the detect thread sees the halt within one get
        self.send(1)
        time.sleep(0.5)
        self.assertEqual(self.queue.qsize(), 1, "left for the next process")

    def test_a_halted_runner_keeps_its_clock_armed(self):
        self.detector.fail_next_send = True
        with patch.object(base, "PENDING_EXPIRY_S", 0.2):
            request = self.send(1)
            self.assertTrue(wait_until(lambda: armed_for_restart(self.runner)))
            armed = self.runner.start_time.value
            # its only request expires, then its result arrives: neither disarms
            self.assertTrue(wait_until(lambda: self.runner.timeouts_total.value == 1))
        self.detector.results.put((request, result_for(1)))
        self.assertTrue(self.subscriber.wait_for(request))
        time.sleep(0.6)  # a tick of the run loop
        self.assertEqual(self.runner.start_time.value, armed)

    def test_a_result_before_send_returns_is_accepted(self):
        self.detector.handled = lambda: (
            self.runner.avg_speed.current() != 0.0
            or self.runner.late_results_total.value > 0
        )
        request = self.send(6)
        self.assertTrue(self.subscriber.wait_for(request))
        self.assertEqual(self.score(), 6)
        self.assertEqual(self.runner.late_results_total.value, 0)

    def test_no_result_is_published_as_no_detections(self):
        self.out[:] = result_for(5)  # the previous request's result
        request = self.send(3)
        self.detector.sent.get(timeout=5)
        self.detector.results.put((request, None))
        self.assertTrue(self.subscriber.wait_for(request))
        self.assertFalse(self.out.any())

    def test_a_camera_skips_a_late_reply_published_before_its_request(self):
        camera = self.camera()
        frame = lambda v: np.full((1, H, W, 3), v, np.uint8)  # noqa: E731
        wait_for = camera.detector_subscriber.wait_for

        with patch.object(
            camera.detector_subscriber, "wait_for", lambda r: wait_for(r, timeout=0.3)
        ):
            self.assertEqual(camera.detect(frame(1), threshold=0.001), [])
        first, _ = self.detector.sent.get(timeout=5)

        # its reply is published, and waits in the camera's socket
        self.detector.results.put((first, result_for(1)))
        self.assertTrue(wait_until(lambda: self.runner.avg_speed.current() != 0.0))

        done: queue.Queue = queue.Queue()
        threading.Thread(
            target=lambda: done.put(camera.detect(frame(2), threshold=0.001)),
            daemon=True,
        ).start()
        newer, value = self.detector.sent.get(timeout=5)
        self.assertEqual(value, 2)
        time.sleep(0.2)
        self.assertTrue(done.empty(), "camera took a late reply")

        self.detector.results.put((newer, result_for(2)))
        (detection,) = done.get(timeout=10)
        self.assertEqual(round(detection[1] * 255), 2)

    def test_a_plain_camera_name_still_works(self):
        self.send(9, CAM)
        self.assertEqual(self.detector.sent.get(timeout=5), (CAM, 9))
        self.detector.results.put((CAM, result_for(9)))
        self.assertTrue(self.subscriber.wait_for(CAM))
        self.assertEqual(self.score(), 9)


class TestWatchdogClock(unittest.TestCase):
    """The pending map and the watchdog's start_time, without threads."""

    def setUp(self) -> None:
        self.runner = make_runner(queue.Queue(), threading.Event())

    def clock(self) -> float:
        return self.runner.start_time.value

    def backdate(self, slot: str, seconds: float) -> None:
        request, sent = self.runner._latest[slot]
        self.runner._latest[slot] = (request, sent - seconds)

    def expire_all(self) -> None:
        for slot in self.runner._waiting:
            self.backdate(slot, base.PENDING_EXPIRY_S + 0.1)
        self.runner._expire()

    def test_armed_at_the_first_send_moved_by_results_disarmed_when_idle(self):
        r = self.runner
        r._sent("a", "a/1")
        armed = self.clock()
        self.assertGreater(armed, 0.0)
        time.sleep(0.01)
        r._sent("b", "b/1")
        self.assertEqual(self.clock(), armed, "a later send is not progress")
        time.sleep(0.01)
        self.assertIsNotNone(r._completed("a", "a/1"))
        self.assertGreater(self.clock(), armed, "b still waits: clock moves on")
        self.assertIsNotNone(r._completed("b", "b/1"))
        self.assertEqual(self.clock(), 0.0)

    def test_only_old_requests_expire_and_the_clock_stays_armed_while_any_wait(
        self,
    ):
        r = self.runner
        r._sent("a", "a/1")
        r._sent("b", "b/1")
        armed = self.clock()
        self.backdate("a", base.PENDING_EXPIRY_S + 0.1)
        r._expire()
        self.assertEqual(r._waiting, {"b"})
        self.assertEqual((r.timeouts_total.value, self.clock()), (1, armed))
        time.sleep(0.01)
        # a's result still counts: it is a's latest request
        self.assertIsNotNone(r._completed("a", "a/1"))
        self.assertGreater(self.clock(), armed, "b still waits")

    def test_a_dead_detector_stays_armed_from_its_second_unanswered_send(self):
        r = self.runner
        r._sent("a", "a/1")
        self.expire_all()
        self.assertEqual((r._waiting, self.clock()), (set(), 0.0))
        time.sleep(0.01)
        r._sent("a", "a/2")
        armed = self.clock()
        self.assertGreater(armed, 0.0)
        for retry in ("a/3", "a/4"):
            self.expire_all()
            self.assertEqual((r._waiting, self.clock()), (set(), armed))
            time.sleep(0.01)
            r._sent("a", retry)
            self.assertEqual(self.clock(), armed)
        self.assertEqual(r.timeouts_total.value, 3)

    def test_two_unanswered_sends_both_expired_stay_armed(self):
        r = self.runner
        r._sent("a", "a/1")
        armed = self.clock()
        r._sent("b", "b/1")
        self.expire_all()
        self.assertEqual((r._waiting, self.clock()), (set(), armed))

    def test_a_delivery_after_several_losses_forgives_them(self):
        r = self.runner
        r._sent("a", "a/1")
        r._sent("b", "b/1")
        r._sent("c", "c/1")
        self.assertIsNotNone(r._completed("c", "c/1"))
        self.expire_all()
        self.assertEqual((r._waiting, self.clock()), (set(), 0.0))

    def test_a_superseded_result_is_dropped_and_is_not_progress(self):
        r = self.runner
        r._sent("a", "a/1")
        r._sent("a", "a/2")  # supersedes a/1, counted as expired
        self.assertEqual((r._latest["a"][0], r.timeouts_total.value), ("a/2", 1))
        armed = self.clock()
        time.sleep(0.01)
        self.assertIsNone(r._completed("a", "a/1"))
        self.assertEqual((r.late_results_total.value, self.clock()), (1, armed))
        self.assertEqual(r._waiting, {"a"})

    def test_a_duration_is_its_own_requests(self):
        r = self.runner
        r._sent("a", "a/1")
        self.backdate("a", 1.0)
        r._sent("b", "b/1")
        self.assertLess(r._completed("b", "b/1"), 0.5)


class _Frames:
    def write(self, name):
        return bytearray(4 * 4 * 3)


class _UnansweredSends:
    def async_send_input(self, frame, request):
        pass


class QueueRunner(base.PipelinedDetectorRunner):
    """A real process whose real detect thread waits in detection_queue.get()
    when a restart comes; each request it takes is never answered."""

    def before_start(self) -> None:
        pass  # no log listener in tests

    def run(self) -> None:
        self._frame_manager = _Frames()  # type: ignore[assignment]
        self._detector = _UnansweredSends()  # type: ignore[assignment]
        t = threading.Thread(target=self._detect_worker)
        t.start()
        self.avg_speed.update(1.0)  # running
        while not self._stopping():
            time.sleep(0.05)
        self.start_time.value = 1.0  # armed as it stops, by a late send
        t.join(5)


class DiedArmedRunner(base.PipelinedDetectorRunner):
    """Arms the clock and exits by itself, as a runner that died would."""

    def before_start(self) -> None:
        pass

    def run(self) -> None:
        self.start_time.value = 1.0


class CountingRunner(base.PipelinedDetectorRunner):
    def before_start(self) -> None:
        pass

    def run(self) -> None:
        self._sent("a", "a/1")
        self._sent("a", "a/2")  # supersedes a/1: expired
        self._completed("a", "a/1")  # not the latest: late
        self._halt.set()  # made afresh after unpickling


def single_device(model):
    """A picklable scene resolver for forkserver process tests."""
    return [None]


class TestProcess(unittest.TestCase):
    """As Frigate runs it: started by ObjectDetectProcess under forkserver."""

    def setUp(self) -> None:
        before = mp.get_start_method(allow_none=True)
        mp.set_start_method("forkserver", force=True)
        self.addCleanup(mp.set_start_method, before, force=True)
        self.queue: mp.Queue = mp.Queue()
        self.api = SimpleNamespace(pipelined=lambda c: True)

    def start(self, runner_cls) -> base.ObjectDetectProcess:
        cfg = SimpleNamespace(type="test", model=SimpleNamespace(height=4, width=4))
        config = SimpleNamespace(logger=None, devices_for_model=single_device)
        with (
            patch.dict(api_types, {"test": self.api}),
            patch.object(base, "PipelinedDetectorRunner", runner_cls),
            patch.object(base, "model_detectors", return_value={"d": cfg}),
        ):
            process = base.ObjectDetectProcess(
                "d", self.queue, [], config, cfg, mp.Event()
            )
        self.addCleanup(process.stop)
        return process

    def restart(self, process, runner_cls) -> None:
        with (
            patch.dict(api_types, {"test": self.api}),
            patch.object(base, "PipelinedDetectorRunner", runner_cls),
            patch.object(
                base, "model_detectors", return_value={"d": process.detector_config}
            ),
        ):
            process.start_or_restart()

    def wait_running(self, process) -> None:
        """Until QueueRunner's detect thread waits in detection_queue.get().
        Before the first restart only: the marker outlives a runner."""
        self.assertTrue(
            wait_until(lambda: process.avg_inference_speed.value == 1.0, 30)
        )
        time.sleep(0.2)

    def test_a_restart_lets_the_runner_exit_by_itself(self):
        process = self.start(QueueRunner)
        self.wait_running(process)
        began = time.monotonic()
        process.stop()
        self.assertEqual(process.detect_process.exitcode, 0)  # never killed
        self.assertLess(time.monotonic() - began, 10)

    def test_the_next_runner_still_gets_requests(self):
        process = self.start(QueueRunner)
        self.wait_running(process)
        previous_pid = process.detect_process.pid
        began = time.monotonic()
        self.restart(process, QueueRunner)
        self.assertNotEqual(process.detect_process.pid, previous_pid)
        self.assertLess(time.monotonic() - began, 10)
        # disarmed until the new runner sends: not the old runner's clock
        self.assertEqual(process.detection_start.value, 0.0)
        # the old runner did not leave the queue's reader lock held
        self.queue.put("x/1")
        self.assertTrue(wait_until(self.queue.empty, 10))

    def test_a_runner_that_died_armed_hands_on_no_clock(self):
        process = self.start(DiedArmedRunner)
        process.detect_process.join(30)
        self.assertEqual(process.detection_start.value, 1.0)
        self.restart(process, QueueRunner)  # stop() is skipped: it is not alive
        self.assertEqual(process.detection_start.value, 0.0)

    def test_the_counters_are_shared(self):
        process = self.start(CountingRunner)
        process.detect_process.join(30)
        self.assertEqual(process.detect_process.exitcode, 0)
        self.assertEqual(
            (process.timeouts_total.value, process.late_results_total.value), (1, 1)
        )


class TestAllPipelined(unittest.TestCase):
    def test_cameras_send_request_ids_only_if_every_detector_is_pipelined(self):
        self.assertFalse(all_pipelined({}))
        self.assertFalse(all_pipelined({"a": detector_cfg("cpu")}))
        with patch.object(
            api_types["cpu"], "pipelined", classmethod(lambda c, d: True)
        ):
            self.assertTrue(all_pipelined({"a": detector_cfg("cpu")}))
            self.assertFalse(
                all_pipelined({"a": detector_cfg("cpu"), "b": detector_cfg("memryx")})
            )


class TestCameraRequests(unittest.TestCase):
    """What a camera puts on the detection queue."""

    def setUp(self) -> None:
        make_camera_shms(self)
        self.queue: queue.Queue = queue.Queue()

    def camera(self, request_ids: bool) -> base.RemoteObjectDetector:
        return make_camera(self, request_ids=request_ids)

    def test_by_default_a_camera_sends_its_name(self):
        camera = self.camera(False)
        with patch.object(
            camera.detector_subscriber, "check_for_update", return_value=None
        ):
            camera.detect(np.zeros((1, H, W, 3), np.uint8))
        self.assertEqual(self.queue.get_nowait(), CAM)

    def test_with_request_ids_each_request_is_new(self):
        camera = self.camera(True)
        with patch.object(
            camera.detector_subscriber, "wait_for", return_value=False
        ) as wait_for:
            for _ in range(2):
                self.assertEqual(camera.detect(np.zeros((1, H, W, 3), np.uint8)), [])
        sent = [self.queue.get_nowait(), self.queue.get_nowait()]
        self.assertEqual([c.args[0] for c in wait_for.call_args_list], sent)
        first, second = (int(r.split("/")[1]) for r in sent)
        self.assertEqual(second, first + 1)
        self.assertTrue(all(r.startswith(f"{CAM}/") for r in sent))


class TestSelection(unittest.TestCase):
    def test_every_detector_keeps_its_runner(self):
        self.assertIn("memryx", api_types)
        for det_type in api_types:
            with self.subTest(det_type=det_type):
                expected = (
                    "AsyncDetectorRunner"
                    if det_type in ("memryx", "axelera")
                    else "DetectorRunner"
                )
                started, process = start_process(detector_cfg(det_type))
                self.assertEqual(started, expected)
                self.assertFalse(process.pipelined)

    def test_a_pipelined_detector_sharing_the_queue_is_warned_about(self):
        cfg = detector_cfg("cpu")
        config = SimpleNamespace(devices_for_model=lambda model: [None, None])
        with (
            patch.object(api_types["cpu"], "pipelined", classmethod(lambda c, d: True)),
            patch.object(base, "PipelinedDetectorRunner"),
            patch.object(
                base,
                "model_detectors",
                return_value={"a": cfg, "b": detector_cfg("memryx")},
            ),
            self.assertLogs(base.logger, "WARNING"),
        ):
            base.ObjectDetectProcess(
                "a", queue.Queue(), [], config, cfg, threading.Event()
            )

    def test_a_pipelined_detector_gets_the_pipelined_runner(self):
        with patch.object(
            api_types["cpu"], "pipelined", classmethod(lambda c, d: True)
        ):
            started, process = start_process(detector_cfg("cpu"))
        self.assertEqual(started, "PipelinedDetectorRunner")
        self.assertTrue(process.pipelined)


class TestStats(unittest.TestCase):
    def detector(self, pipelined: bool) -> SimpleNamespace:
        timeouts, late = mp.RawValue("L", 3), mp.RawValue("L", 1)
        return SimpleNamespace(
            detect_process=None,
            detector_config=SimpleNamespace(type="cpu"),
            avg_inference_speed=mp.Value("d", 0.01),
            detection_start=mp.Value("d", 0.0),
            pipelined=pipelined,
            timeouts_total=timeouts,
            late_results_total=late,
        )

    def stats(self, pipelined: bool) -> dict:
        tracking = {"detectors": {"d": self.detector(pipelined)}}
        return get_detector_stats(tracking)["d"]  # type: ignore[arg-type]

    def test_a_pipelined_detector_reports_its_counts(self):
        stats = self.stats(True)
        self.assertEqual((stats["timeouts_total"], stats["late_results_total"]), (3, 1))

    def test_other_detectors_report_as_upstream(self):
        stats = self.stats(False)
        self.assertNotIn("timeouts_total", stats)
        self.assertNotIn("late_results_total", stats)


if __name__ == "__main__":
    unittest.main()
