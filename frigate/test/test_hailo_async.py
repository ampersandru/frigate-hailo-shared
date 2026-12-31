"""The Hailo detector's async mode, on a fake HailoRT (fake_hailo_platform).

Covers the runner choice, the request pipeline (single requests in flight up
to the device's async queue, bursts capped at ASYNC_BURST_MAX), its faults,
the real PipelinedDetectorRunner driving it, and that sync mode is unchanged.
Each fake result carries its request's first input byte
(fake.tag_from_y_min), so a result delivered for the wrong request is visible.
"""

import os
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from frigate.detectors import is_pipelined
from frigate.detectors.plugins import hailo as hailo8l
from frigate.object_detection import base
from frigate.test import fake_hailo_platform as fake
from frigate.test.detection_helpers import H, W
from frigate.test.test_pipelined_detector_runner import (
    RunnerHarness,
    armed_for_restart,
    detector_cfg,
    make_runner,
    start_process,
    wait_until,
)

SIZE = fake.INPUT_SHAPE[0]
PLUGIN = "frigate.detectors.plugins.hailo"
NEVER_S = 0.05  # how long to wait for an answer that is known never to come


def tag_of(detections: np.ndarray) -> int:
    return fake.tag_from_y_min(detections[0][2])


def frame(tag: int) -> np.ndarray:
    return np.full((SIZE, SIZE, 3), tag, np.uint8)


def receive(detector, timeout: float = 5) -> tuple:
    """The next result (receive_output waits only ASYNC_WAIT_S at a time)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        request, detections = detector.receive_output()
        if request is not None:
            return request, detections
    raise AssertionError("no result")


def boxes(*rows) -> np.ndarray:
    """NMS output rows of (y_min, x_min, y_max, x_max, score)."""
    return np.array(rows, np.float32).reshape(-1, 5)


def detections(*rows) -> np.ndarray:
    """Frigate's (20, 6) array: the given rows, then zeros."""
    out = np.zeros((20, 6), np.float32)
    if rows:
        out[: len(rows)] = rows
    return out


class HailoFake:
    """Mixin: the fake in place of hailo_platform, and a HEF for it to open."""

    def setUp(self) -> None:
        for p in (
            patch.dict(sys.modules, {"hailo_platform": fake}),
            patch.object(hailo8l.HailoDetector, "activate_dependencies"),
            patch.object(hailo8l, "detect_hailo_arch", return_value="hailo8"),
            # a stopping result thread notices sooner
            patch.object(hailo8l, "ASYNC_WAIT_S", 0.05),
        ):
            p.start()
            self.addCleanup(p.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.hef = os.path.join(tmp.name, "model.hef")
        open(self.hef, "wb").close()
        fake.reset()
        self.addCleanup(fake.reset)  # stops the models, releases the device
        super().setUp()

    def config(self, size: int = SIZE, **kw):
        kw.setdefault("batch_size", 16)
        kw.setdefault("max_in_flight", 32)
        return hailo8l.HailoDetectorConfig(
            type="hailo",
            model={"path": self.hef, "width": size, "height": size},
            **kw,
        )

    def detector(self, **kw) -> hailo8l.HailoDetector:
        detector = hailo8l.HailoDetector(self.config(**kw))
        self.addCleanup(detector.close)
        if detector.pipeline is None:
            self.addCleanup(self.end_sync_thread, detector)
        return detector

    @staticmethod
    def end_sync_thread(detector: hailo8l.HailoDetector) -> None:
        # the sync inference thread ends when it reads None
        detector.input_store.input_queue.put(None)
        detector.inference_thread.join(5)


class TestMpsPipeline(HailoFake, unittest.TestCase):
    def test_mps_does_not_probe_local_device_and_reports_completion(self):
        with patch.object(
            hailo8l, "detect_hailo_arch", side_effect=AssertionError("direct probe")
        ):
            detector = self.detector(
                async_mode=True,
                multi_process_service=True,
                batch_size=2,
                max_in_flight=3,
            )
        self.assertTrue(fake.OPEN_DEVICES[-1].params.multi_process_service)
        detector.send_input("camera/1", frame(1))
        self.assertEqual(receive(detector)[0], "camera/1")
        self.assertTrue(
            wait_until(lambda: detector.inference_engine.diagnostics.completed == 1)
        )
        self.assertEqual(detector.pipeline.queue_size, 3)


class TestSelection(unittest.TestCase):
    def test_pipelined_follows_async_mode(self):
        self.assertFalse(is_pipelined(detector_cfg("hailo", async_mode=False)))
        self.assertTrue(is_pipelined(detector_cfg("hailo", async_mode=True)))

    def test_async_mode_starts_the_pipelined_runner(self):
        started, process = start_process(detector_cfg("hailo", async_mode=True))
        self.assertEqual(started, "PipelinedDetectorRunner")
        self.assertTrue(process.pipelined)


class TestToDetections(unittest.TestCase):
    """The postprocessing both modes share, on hand-built NMS output."""

    def test_no_boxes(self):
        empty = boxes()
        np.testing.assert_array_equal(
            hailo8l.to_detections([empty, empty, empty]), detections()
        )

    def test_a_box_below_the_threshold_is_dropped(self):
        np.testing.assert_array_equal(
            hailo8l.to_detections([boxes((0.1, 0.2, 0.3, 0.4, 0.35)), boxes()]),
            detections(),
        )

    def test_a_box_is_its_class_score_and_coordinates(self):
        result = hailo8l.to_detections(
            [boxes(), boxes((0.1, 0.2, 0.3, 0.4, 0.45)), boxes()]
        )
        np.testing.assert_array_equal(result, detections((1, 0.45, 0.1, 0.2, 0.3, 0.4)))

    def test_short_rows_and_non_arrays_are_skipped(self):
        result = hailo8l.to_detections(
            [None, np.ones((2, 4), np.float32), boxes((0.1, 0.2, 0.3, 0.4, 0.9))]
        )
        np.testing.assert_array_equal(result, detections((2, 0.9, 0.1, 0.2, 0.3, 0.4)))

    def test_more_than_20_are_cut_to_the_first_20(self):
        rows = [(i / 32, 0.2, 0.3, 0.4, 0.9) for i in range(25)]
        np.testing.assert_array_equal(
            hailo8l.to_detections([boxes(*rows), boxes()]),
            detections(*[(0, 0.9, *row[:4]) for row in rows[:20]]),
        )

    def test_a_list_of_one_output_is_unwrapped(self):
        box = boxes((0.1, 0.2, 0.3, 0.4, 0.9))
        np.testing.assert_array_equal(
            hailo8l.to_detections([[boxes(), box]]),
            detections((1, 0.9, 0.1, 0.2, 0.3, 0.4)),
        )


class TestSyncMode(HailoFake, unittest.TestCase):
    def test_sync_mode_is_unchanged(self):
        with self.assertNoLogs(PLUGIN, "INFO"):
            detector = self.detector()
            detections = detector.detect_raw(frame(7))
        self.assertIsNone(detector.pipeline)
        self.assertTrue(detector.inference_thread.is_alive())
        self.assertEqual(tag_of(detections), 7)
        self.assertEqual(detections[0][0], 0)
        self.assertAlmostEqual(float(detections[0][1]), 0.9, places=5)
        self.assertFalse(detections[1:].any())
        self.assertEqual([c.batch_size for c in fake.CONFIGURED], [1])


class TestPipeline(HailoFake, unittest.TestCase):
    def test_bursts_are_capped_at_16(self):
        fake.reset(queue_size=32)
        pipeline = self.detector(async_mode=True).pipeline
        self.assertEqual((pipeline.burst, pipeline.queue_size), (16, 32))
        self.assertEqual([c.batch_size for c in fake.CONFIGURED], [16])
        self.assertEqual(pipeline._free.qsize(), 32)

    def test_bursts_are_capped_by_a_smaller_queue(self):
        fake.reset(queue_size=4)
        pipeline = self.detector(async_mode=True).pipeline
        self.assertEqual((pipeline.burst, pipeline.queue_size), (4, 4))
        self.assertEqual([c.batch_size for c in fake.CONFIGURED], [16, 4])
        self.assertTrue(fake.CONFIGURED[0].stop, "the first model was not shut down")

    def test_a_refused_batch_size_is_halved(self):
        fake.reset(queue_size=32, fail_batch=[16])
        with self.assertLogs(PLUGIN, "WARNING"):
            pipeline = self.detector(async_mode=True).pipeline
        self.assertEqual(pipeline.burst, 8)
        self.assertEqual([c.batch_size for c in fake.CONFIGURED], [8])

    def test_each_request_gets_its_own_result_with_many_in_flight(self):
        fake.reset(queue_size=8)
        detector = self.detector(async_mode=True)
        tags = range(1, 41)
        for tag in tags:
            detector.send_input(f"cam/{tag}", frame(tag))
        results = dict(receive(detector) for _ in tags)
        self.assertEqual(
            {r: tag_of(d) for r, d in results.items()}, {f"cam/{t}": t for t in tags}
        )
        self.assertGreater(max(fake.CONFIGURED[-1].bursts), 1, "never burst")
        self.assertEqual(detector.pipeline._free.qsize(), 8)

    def test_the_device_never_reads_the_callers_array(self):
        detector = self.detector(async_mode=True)
        sent = []
        with patch.object(
            detector.pipeline, "send", lambda request, tensor: sent.append(tensor)
        ):
            source = frame(3)[np.newaxis]  # as the runner reads it from shm
            detector.send_input("cam/1", source)
        self.assertFalse(np.shares_memory(sent[0], source))

    def test_async_detections_equal_sync(self):
        sync = self.detector()
        expected = sync.detect_raw(frame(9))
        self.end_sync_thread(sync)
        sync.close()
        detector = self.detector(async_mode=True)
        detector.send_input("cam/1", frame(9))
        request, detections = receive(detector)
        self.assertEqual(request, "cam/1")
        np.testing.assert_array_equal(detections, expected)

    def test_a_failed_request_is_not_answered_and_ends_the_pipeline(self):
        fake.reset(fail=True)
        detector = self.detector(async_mode=True)
        with self.assertLogs(PLUGIN, "ERROR"):
            detector.send_input("cam/1", frame(5))
            self.assertTrue(wait_until(lambda: detector.pipeline.error))
        self.assertEqual(detector.receive_output(), (None, None))
        with self.assertRaises(RuntimeError):
            detector.send_input("cam/2", frame(6))
        self.assertEqual(detector.pipeline._free.qsize(), 4, "bindings lost")

    def test_a_result_that_cannot_be_read_is_dropped_and_the_pipeline_lives(self):
        detector = self.detector(async_mode=True)
        real = hailo8l.read_output
        reads = iter([RuntimeError("bad output"), None])

        def flaky(bindings):
            error = next(reads)
            if error:
                raise error
            return real(bindings)

        with patch.object(hailo8l, "read_output", flaky):
            with self.assertLogs(PLUGIN, "ERROR"):
                detector.send_input("cam/1", frame(1))
                self.assertTrue(
                    wait_until(lambda: detector.pipeline._free.qsize() == 4)
                )
            self.assertEqual(detector.receive_output(), (None, None))
            detector.send_input("cam/2", frame(2))
            self.assertEqual(receive(detector)[0], "cam/2")
        self.assertIsNone(detector.pipeline.error)

    def test_a_send_waits_for_the_device_to_free_its_slot(self):
        # the bindings come back before the device's queue slot does
        fake.reset(queue_size=1, slot_free_after_ms=50)
        detector = self.detector(async_mode=True)
        for tag in (1, 2, 3):
            detector.send_input(f"cam/{tag}", frame(tag))
            self.assertEqual(tag_of(receive(detector)[1]), tag)

    def test_a_send_the_device_refuses_raises_and_keeps_its_bindings(self):
        fake.reset(run_async_raises=True)
        detector = self.detector(async_mode=True)
        with self.assertRaises(fake.HailoRTException):
            detector.send_input("cam/1", frame(1))
        self.assertEqual(detector.pipeline._free.qsize(), 4, "bindings lost")

    def test_a_device_that_finishes_nothing_blocks_the_send_then_raises(self):
        fake.reset(queue_size=2, hang=True)
        detector = self.detector(async_mode=True)
        with patch.object(hailo8l, "ASYNC_SEND_LIMIT_S", 0.1):
            detector.send_input("cam/1", frame(1))
            detector.send_input("cam/2", frame(2))
            start = time.monotonic()
            with self.assertRaises(RuntimeError):
                detector.send_input("cam/3", frame(3))  # no free slot
        self.assertGreaterEqual(time.monotonic() - start, 0.1)
        self.assertEqual(detector.receive_output(), (None, None))

    def test_a_send_waiting_for_a_slot_ends_at_close(self):
        fake.reset(queue_size=1, hang=True)
        detector = self.detector(async_mode=True)
        detector.send_input("cam/1", frame(1))  # holds the only slot
        free = detector.pipeline._free
        get, waiting = free.get, threading.Event()
        failed = []

        def waiting_get(*args, **kwargs):
            waiting.set()
            return get(*args, **kwargs)

        def blocked_send():
            try:
                detector.send_input("cam/2", frame(2))
            except RuntimeError as e:
                failed.append(e)

        thread = threading.Thread(target=blocked_send)
        with patch.object(free, "get", waiting_get):
            thread.start()
            self.addCleanup(thread.join, 5)
            self.assertTrue(waiting.wait(5), "the send never waited for a slot")
        start = time.monotonic()
        detector.shutdown()
        thread.join(5)
        self.assertLess(time.monotonic() - start, 2, "close did not wake the send")
        self.assertEqual(len(failed), 1)

    def test_a_failure_with_many_in_flight_is_logged_once(self):
        fake.reset(queue_size=8, switch_ms=50.0, fail=True)
        detector = self.detector(async_mode=True)
        with self.assertLogs(PLUGIN, "ERROR") as logs:
            for tag in range(1, 9):
                detector.send_input(f"cam/{tag}", frame(tag))
            self.assertTrue(wait_until(lambda: detector.pipeline._free.qsize() == 8))
        self.assertEqual(len(logs.output), 1, logs.output)

    def test_shutdown_aborts_queued_requests_quietly_and_releases(self):
        fake.reset(hold_bursts=True)
        detector = self.detector(async_mode=True)
        detector.send_input("cam/1", frame(1))
        # the device holds the first request, so the second stays queued
        self.assertTrue(wait_until(lambda: fake.CONFIGURED[-1].bursts))
        detector.send_input("cam/2", frame(2))
        with self.assertNoLogs(PLUGIN, "ERROR"):
            detector.shutdown()
        self.assertEqual(fake.ABORTED, 1)
        self.assertTrue(fake.CONFIGURED[-1].stop)
        self.assertEqual(fake.OPEN_DEVICES, [])
        self.assertIsNone(detector.pipeline)
        detector.close()  # again, as __del__ does: harmless


class TestHailoUnderThePipelinedRunner(HailoFake, RunnerHarness):
    """The real runner, camera, shared memory and ZMQ path, with the plugin."""

    def start(self, **scenario) -> None:
        fake.reset(**scenario)
        # the camera's regions are H x W; the plugin resizes them to the HEF's
        self.assertEqual(H, W)
        self.runner = make_runner(
            self.queue,
            self.stop_event,
            detector_config=self.config(size=H, async_mode=True),
        )
        self.run_in_thread(self.runner)
        self.assertTrue(wait_until(lambda: fake.CONFIGURED), "never configured")
        self.remote = self.camera()

    def detect(self, value: int, timeout: float = 5) -> list:
        wait_for = self.remote.detector_subscriber.wait_for
        with patch.object(
            self.remote.detector_subscriber,
            "wait_for",
            lambda r: wait_for(r, timeout=timeout),
        ):
            return self.remote.detect(
                np.full((1, H, W, 3), value, np.uint8), threshold=0.001
            )

    def test_each_region_gets_its_own_result(self):
        self.start()
        for value in range(1, 11):
            detections = self.detect(value)
            self.assertEqual(len(detections), 1, detections)
            self.assertEqual(fake.tag_from_y_min(detections[0][2][0]), value)
        self.assertTrue(wait_until(lambda: self.runner.start_time.value == 0.0))
        self.assertEqual(
            (self.runner.timeouts_total.value, self.runner.late_results_total.value),
            (0, 0),
        )

    def test_a_failed_request_restarts_the_detector(self):
        self.start(fail=True)
        self.assertEqual(self.detect(7, timeout=NEVER_S), [])
        pipeline = self.runner._detector.detect_api.pipeline
        self.assertTrue(wait_until(lambda: pipeline.error), "the request never failed")
        # the next send finds the pipeline down, and that is what arms a restart
        self.assertEqual(self.detect(8, timeout=NEVER_S), [])
        self.assertTrue(
            wait_until(lambda: armed_for_restart(self.runner)),
            "the watchdog was never told",
        )

    def test_a_device_that_finishes_nothing_restarts_the_detector(self):
        self.start(hang=True)
        with (
            patch.object(base, "SEND_STUCK_S", 0.5),
            patch.object(hailo8l, "ASYNC_SEND_LIMIT_S", 1.0),
        ):
            for value in range(1, 6):  # four fill the queue, the fifth blocks
                self.assertEqual(self.detect(value, timeout=NEVER_S), [])
                # taken, so the next request cannot supersede it
                self.assertTrue(wait_until(self.queue.empty))
            self.assertTrue(
                wait_until(lambda: armed_for_restart(self.runner)),
                "a hung device was never restarted",
            )


if __name__ == "__main__":
    unittest.main()
