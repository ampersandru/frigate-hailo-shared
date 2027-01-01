"""Per camera cumulative counters: where each is counted, and how they reach
the stats."""

import importlib
import inspect
import multiprocessing as mp
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from prometheus_client import CollectorRegistry, generate_latest

from frigate.camera import CameraCounters, increment
from frigate.camera.maintainer import CameraMaintainer
from frigate.config import FrigateConfig
from frigate.const import SLOW_FRAME_SECONDS
from frigate.object_detection import base
from frigate.stats import util as stats_util
from frigate.stats.prometheus import CAMERA_COUNTER_METRICS, CustomCollector
from frigate.test.detection_helpers import (
    CAM,
    H,
    W,
    make_camera,
    make_camera_shms,
    stub_maintainer,
)
from frigate.video import ffmpeg

# the module: frigate.video re-exports its detect() function under this name
video_detect = importlib.import_module("frigate.video.detect")


def _increment_in_child(counters: CameraCounters, count: int) -> None:
    for _ in range(count):
        increment(counters.frames_total)
    increment(counters.regions_missed_total, 3)


def _die_holding_the_lock(counters: CameraCounters, holding) -> None:
    counters.frames_total.get_lock().acquire()
    increment(counters.skipped_total)  # what the parent must still read
    holding.set()
    time.sleep(60)  # until killed


def bound(target, call) -> dict:
    """The arguments of a mocked call to target, by parameter name."""
    return inspect.signature(target).bind(*call.args, **call.kwargs).arguments


def forkserver(test: unittest.TestCase) -> None:
    """As Frigate runs: shared values made under forkserver, passed as Process
    args."""
    before = mp.get_start_method(allow_none=True)
    mp.set_start_method("forkserver", force=True)
    test.addCleanup(mp.set_start_method, before, force=True)


class TestCameraCounters(unittest.TestCase):
    def test_counters_start_at_zero(self):
        self.assertEqual(
            CameraCounters().values(), dict.fromkeys(CameraCounters.NAMES, 0)
        )

    def test_a_process_shares_the_counters_it_is_given(self):
        forkserver(self)
        counters = CameraCounters()
        process = mp.Process(target=_increment_in_child, args=(counters, 50))
        process.start()
        process.join(30)
        self.assertEqual(process.exitcode, 0)
        self.assertEqual(counters.frames_total.value, 50)
        self.assertEqual(counters.regions_missed_total.value, 3)

    def test_reading_survives_a_writer_killed_holding_a_lock(self):
        forkserver(self)
        counters = CameraCounters()
        holding = mp.Event()
        process = mp.Process(target=_die_holding_the_lock, args=(counters, holding))
        process.start()
        self.addCleanup(process.join, 5)
        self.assertTrue(holding.wait(30), "the child never took the lock")
        os.kill(process.pid, signal.SIGKILL)
        process.join(30)
        self.assertFalse(
            counters.frames_total.get_lock().acquire(timeout=0.1), "lock released"
        )

        read: list[dict[str, int]] = []
        reader = threading.Thread(target=lambda: read.append(counters.values()))
        reader.daemon = True  # left hanging if values() takes the lock
        reader.start()
        reader.join(5)
        self.assertFalse(reader.is_alive(), "values() blocked on the lock")
        self.assertEqual(read[0]["skipped_total"], 1)

    def test_threads_of_one_process_never_lose_an_increment(self):
        counters = CameraCounters()

        def add() -> None:
            for _ in range(10_000):
                increment(counters.frames_total)

        threads = [threading.Thread(target=add) for _ in range(4)]
        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            sys.setswitchinterval(interval)
        self.assertEqual(counters.frames_total.value, 40_000)


class TestCapture(unittest.TestCase):
    def capture(self, reads: list, queue_size: int, counters: CameraCounters) -> None:
        """Runs capture_frames over reads (bytes, or an exception to raise);
        the read after them sets the stop event and is the last frame."""
        stop = threading.Event()

        def read(size):
            if not reads:
                stop.set()
                return b"\0" * size
            item = reads.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        def readinto(buffer):
            data = read(len(buffer))
            buffer[: len(data)] = data
            return len(data)

        process = SimpleNamespace(
            stdout=SimpleNamespace(readinto=readinto), poll=lambda: None
        )
        frame_manager = Mock()
        frame_manager.write.side_effect = lambda name: bytearray(4)
        frame_manager.frame_times.return_value = [0.0] * 10
        with patch.object(ffmpeg, "CameraConfigUpdateSubscriber"):
            ffmpeg.capture_frames(
                process,
                SimpleNamespace(name="c", enabled=True),
                10,
                0,
                (2, 2),
                frame_manager,
                queue.Queue(maxsize=queue_size),
                SimpleNamespace(value=0),
                SimpleNamespace(value=0),
                SimpleNamespace(value=0),
                counters,
                stop,
            )

    def test_frames_read_and_skipped_are_counted(self):
        counters = CameraCounters()
        self.capture([b"\1" * 4] * 5, 2, counters)  # nothing reads the queue
        self.assertEqual(
            (counters.frames_total.value, counters.skipped_total.value), (6, 4)
        )

    def test_a_failed_read_is_not_a_frame(self):
        counters = CameraCounters()
        self.capture([b"\1" * 4, OSError("pipe"), b"\1" * 4], 10, counters)
        self.assertEqual(
            (counters.frames_total.value, counters.skipped_total.value), (3, 0)
        )

    def test_a_restarted_capture_continues_the_totals(self):
        counters = CameraCounters()
        self.capture([b"\1" * 4] * 2, 1, counters)
        self.capture([b"\1" * 4] * 2, 1, counters)
        self.assertEqual(
            (counters.frames_total.value, counters.skipped_total.value), (6, 4)
        )

    def test_the_capture_process_hands_its_counters_down(self):
        counters = CameraCounters()
        # each hop run on a stand-in self, with the next hop mocked
        for hop, next_hop in (
            (ffmpeg.CameraCapture.run, "CameraWatchdog"),
            (ffmpeg.CameraWatchdog.start_ffmpeg_detect, "CameraCaptureRunner"),
            (ffmpeg.CameraCaptureRunner.run, "capture_frames"),
        ):
            with self.subTest(next_hop=next_hop):
                stand_in = MagicMock(camera_counters=counters)
                stand_in.config.ffmpeg_cmds = [{"cmd": [], "roles": ["detect"]}]
                target = getattr(ffmpeg, next_hop)
                with (
                    patch.object(ffmpeg, next_hop) as called,
                    patch.object(ffmpeg, "start_or_restart_ffmpeg"),
                ):
                    hop(stand_in)
                self.assertIs(
                    bound(target, called.call_args)["camera_counters"], counters
                )


class TestCameraLoop(unittest.TestCase):
    """process_frames on a real camera config with stub collaborators."""

    def run_frames(
        self,
        count: int,
        room: int,
        regions_in_flight: int = 1,
        detect_seconds: float = 0.0,
    ) -> CameraCounters:
        config = FrigateConfig(
            mqtt={"enabled": False},
            cameras={
                "c": {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"enabled": True, "height": 180, "width": 320, "fps": 5},
                }
            },
        )
        camera = config.cameras["c"]
        frames: queue.Queue = queue.Queue()
        for i in range(count):
            frames.put((f"f{i}", float(i)))
        counters = CameraCounters()
        frame_manager = Mock()
        frame_manager.get.return_value = np.zeros((270, 320), np.uint8)

        def detect(tensor_input):
            time.sleep(detect_seconds)
            return []

        def detect_many(regions, prepare):
            time.sleep(detect_seconds)
            return [[] for _ in regions]

        with patch.object(video_detect, "CameraConfigUpdateSubscriber") as sub:
            sub.return_value.check_for_updates.return_value = {}
            video_detect.process_frames(
                Mock(),
                frames,
                camera.frame_shape,
                config.model_for_camera("c"),
                camera,
                frame_manager,
                Mock(detect=Mock(return_value=[])),  # no motion
                SimpleNamespace(detect=detect, detect_many=detect_many, fps=Mock()),
                Mock(tracked_objects={}, untracked_object_boxes=[]),
                queue.Queue(maxsize=room),
                MagicMock(),
                counters,
                threading.Event(),
                SimpleNamespace(
                    frame_time=SimpleNamespace(value=0),
                    autotracker_enabled=SimpleNamespace(value=False),
                    start_time=SimpleNamespace(value=0.0),
                    stop_time=SimpleNamespace(value=0.0),
                ),
                # one popular cell: the first frame's startup scan has a region
                [[{"sizes": [0.3], "x": 0, "y": 0, "mean": 0.3}]],
                exit_on_empty=True,
                regions_in_flight=regions_in_flight,
            )
        return counters

    # part of what slow_frames_total means to its consumers: change it deliberately
    def test_the_slow_frame_threshold_is_200_ms(self):
        self.assertEqual(SLOW_FRAME_SECONDS, 0.2)

    def test_only_frames_with_regions_count_as_sent_to_the_detector(self):
        for slots in (1, 2):
            with self.subTest(regions_in_flight=slots):
                with patch.object(video_detect, "SLOW_FRAME_SECONDS", 60):
                    counters = self.run_frames(3, room=10, regions_in_flight=slots)
                self.assertEqual(
                    counters.values(),
                    {
                        **dict.fromkeys(CameraCounters.NAMES, 0),
                        "frames_with_regions_total": 1,  # the startup scan
                    },
                )

    def test_no_frame_is_slow_with_the_threshold_off(self):
        # as with SLOW_FRAME_SECONDS = None at import: no slow_frames_total
        names = tuple(n for n in CameraCounters.NAMES if n != "slow_frames_total")
        with (
            patch.object(video_detect, "SLOW_FRAME_SECONDS", None),
            patch.object(CameraCounters, "NAMES", names),
        ):
            # touching slow_frames_total would raise AttributeError here
            counters = self.run_frames(2, room=10, detect_seconds=0.25)
        self.assertEqual(counters.frames_with_regions_total.value, 1)

    def test_a_frame_answered_after_the_threshold_is_slow(self):
        for slots in (1, 2):
            with self.subTest(regions_in_flight=slots):
                counters = self.run_frames(
                    2, room=10, regions_in_flight=slots, detect_seconds=0.25
                )
                self.assertEqual(counters.frames_with_regions_total.value, 1)
                self.assertEqual(counters.slow_frames_total.value, 1)

    def test_frames_the_tracked_objects_queue_cannot_take_are_dropped(self):
        counters = self.run_frames(3, room=1)
        self.assertEqual(counters.frames_dropped_total.value, 2)


class TestMissedRegions(unittest.TestCase):
    """A detect() timeout; detect_many's deadline is in test_regions_in_flight."""

    def setUp(self) -> None:
        make_camera_shms(self)
        self.queue: queue.Queue = queue.Queue()

    def camera(self, request_ids: bool) -> base.RemoteObjectDetector:
        return make_camera(
            self, request_ids=request_ids, camera_counters=CameraCounters()
        )

    def test_a_detect_timeout_is_a_missed_region(self):
        frame = np.zeros((1, H, W, 3), np.uint8)
        for request_ids in (False, True):
            with self.subTest(request_ids=request_ids):
                camera = self.camera(request_ids)
                with (
                    patch.object(
                        camera.detector_subscriber,
                        "check_for_update",
                        return_value=None,
                    ),
                    patch.object(
                        camera.detector_subscriber, "wait_for", return_value=False
                    ),
                ):
                    self.assertEqual(camera.detect(frame), [])
                    self.assertEqual(camera.detect(frame), [])
                self.assertEqual(camera.regions_missed.value, 2)

    def test_an_answered_region_is_not_missed(self):
        camera = self.camera(False)
        with patch.object(
            camera.detector_subscriber, "check_for_update", return_value=CAM
        ):
            camera.detect(np.zeros((1, H, W, 3), np.uint8))
        self.assertEqual(camera.regions_missed.value, 0)


class TestStats(unittest.TestCase):
    def snapshot(self, counters: dict[str, CameraCounters]) -> dict:
        config = SimpleNamespace(
            telemetry=SimpleNamespace(stats=SimpleNamespace(network_bandwidth=False)),
            face_recognition=SimpleNamespace(enabled=False),
            classification=SimpleNamespace(bird=SimpleNamespace(enabled=False)),
            cameras={
                "c": SimpleNamespace(
                    enabled=True, detect=SimpleNamespace(fps=5, enabled=True)
                )
            },
        )
        metrics = MagicMock()
        for name in (
            "camera_fps",
            "process_fps",
            "skipped_fps",
            "dropped_fps",
            "detection_fps",
            "reconnects_last_hour",
            "stalls_last_hour",
            "audio_rms",
            "audio_dBFS",
        ):
            getattr(metrics, name).value = 0
        tracking = {
            "camera_metrics": {"c": metrics},
            "camera_counters": counters,
            "detectors": {},
            "started": 0,
            "latest_frigate_version": None,
            "processes": {},
        }
        with (
            patch.object(stats_util, "calculate_shm_requirements"),
            patch.object(stats_util, "get_fs_type"),
        ):
            return stats_util.stats_snapshot(config, tracking, MagicMock())["cameras"][
                "c"
            ]

    def test_camera_stats_carry_the_counters(self):
        counters = CameraCounters()
        for amount, name in enumerate(CameraCounters.NAMES, start=1):
            increment(getattr(counters, name), amount)
        stats = self.snapshot({"c": counters})
        self.assertEqual(
            [stats[name] for name in CameraCounters.NAMES],
            list(range(1, len(CameraCounters.NAMES) + 1)),
        )
        self.assertEqual(stats["counters_since"], counters.since)

    def test_a_camera_whose_counters_are_gone_has_none_of_the_keys(self):
        stats = self.snapshot({})
        self.assertFalse({*CameraCounters.NAMES, "counters_since"} & set(stats))


class TestCountersSince(unittest.TestCase):
    def test_each_counter_set_is_stamped_when_made(self):
        before = time.time()
        first = CameraCounters()
        time.sleep(0.01)
        second = CameraCounters()
        self.assertLessEqual(before, first.since)
        self.assertLess(first.since, second.since)
        self.assertLessEqual(second.since, time.time())


class TestSlowFramesOff(unittest.TestCase):
    """SLOW_FRAME_SECONDS = None, set before anything reads it at import."""

    SCRIPT = """
import frigate.const
frigate.const.SLOW_FRAME_SECONDS = None
from prometheus_client import CollectorRegistry, generate_latest
from frigate.camera import CameraCounters
from frigate.stats.prometheus import CAMERA_COUNTER_METRICS, CustomCollector
assert "slow_frames_total" not in CameraCounters.NAMES, CameraCounters.NAMES
assert not hasattr(CameraCounters(), "slow_frames_total")
assert tuple(CAMERA_COUNTER_METRICS) == CameraCounters.NAMES
collector = CustomCollector(None)
collector.complete_stats = {
    "cameras": {"c": dict.fromkeys(CameraCounters.NAMES, 1)}
}
registry = CollectorRegistry()
registry.register(collector)
text = generate_latest(registry).decode()
assert "slow" not in text and "None" not in text, text
assert 'frigate_camera_frames_total{camera_name="c"} 1.0' in text, text
print("ok")
"""

    def test_the_counter_is_gone_from_the_counters_and_the_metrics(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        done = subprocess.run(
            [sys.executable, "-c", self.SCRIPT],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "ok"), done.stderr)


class TestMaintainer(unittest.TestCase):
    CAMERA = "c"

    def maintainer(self) -> CameraMaintainer:
        maintainer = stub_maintainer({"cpu": SimpleNamespace(type="cpu", model=None)})
        maintainer.frame_manager = MagicMock()
        return maintainer

    def add(self, maintainer: CameraMaintainer) -> tuple[MagicMock, MagicMock]:
        """Adds the camera at runtime; the tracker and capture classes."""
        camera = MagicMock(enabled_in_config=True, frame_shape_yuv=(3, 2))
        with (
            patch("frigate.camera.maintainer.CameraTracker") as tracker,
            patch("frigate.camera.maintainer.CameraCapture") as capture,
            patch("frigate.camera.maintainer.CameraMetrics"),
            patch("frigate.camera.maintainer.PTZMetrics"),
            patch("frigate.camera.maintainer.get_camera_regions_grid"),
            patch("frigate.camera.maintainer.UntrackedSharedMemory"),
        ):
            maintainer._CameraMaintainer__start_camera_processor(
                self.CAMERA, camera, runtime=True
            )
            maintainer._CameraMaintainer__start_camera_capture(
                self.CAMERA, camera, runtime=True
            )
        return tracker, capture

    def test_a_camera_added_at_runtime_gets_its_own_counters(self):
        maintainer = self.maintainer()
        tracker, capture = self.add(maintainer)
        counters = maintainer.camera_counters[self.CAMERA]
        self.assertIsInstance(counters, CameraCounters)
        self.assertIn(counters, tracker.call_args.args)
        self.assertIn(counters, capture.call_args.args)

        # added again, it starts again from zero, with a new stamp
        increment(counters.frames_total)
        maintainer.camera_processes.clear()
        time.sleep(0.01)
        self.add(maintainer)
        again = maintainer.camera_counters[self.CAMERA]
        self.assertIsNot(again, counters)
        self.assertEqual(again.frames_total.value, 0)
        self.assertGreater(again.since, counters.since)

    def test_a_removed_camera_loses_its_counters(self):
        maintainer = self.maintainer()
        self.add(maintainer)
        maintainer.camera_processes.clear()
        maintainer.capture_processes.clear()
        maintainer.stop_event = MagicMock()
        maintainer.stop_event.wait.side_effect = [False, True]
        maintainer.update_subscriber = MagicMock()
        maintainer.update_subscriber.check_for_updates.return_value = {
            "remove": [self.CAMERA]
        }
        with patch.object(
            CameraMaintainer, "_CameraMaintainer__init_historical_regions"
        ):
            maintainer.run()
        self.assertNotIn(self.CAMERA, maintainer.camera_counters)


class TestPrometheus(unittest.TestCase):
    def metrics(self, cameras: dict) -> str:
        collector = CustomCollector(None)
        collector.complete_stats = {"cameras": cameras}
        registry = CollectorRegistry()
        registry.register(collector)
        return generate_latest(registry).decode()

    def test_the_counters_are_exported_per_camera(self):
        counters = dict(zip(CameraCounters.NAMES, range(1, 7)))
        text = self.metrics({"c": counters})
        for value, name in enumerate(
            (
                "frigate_camera_frames",
                "frigate_camera_skipped_frames",
                "frigate_camera_frames_with_regions",
                "frigate_camera_slow_frames",
                "frigate_camera_dropped_frames",
                "frigate_camera_missed_regions",
            ),
            start=1,
        ):
            with self.subTest(name=name):
                self.assertIn(f"# TYPE {name}_total counter", text)
                self.assertIn(f'{name}_total{{camera_name="c"}} {value}.0', text)

    def test_counters_since_is_not_a_metric(self):
        counters = dict.fromkeys(CameraCounters.NAMES, 1)
        self.assertEqual(
            self.metrics({"c": {**counters, "counters_since": 1764000000.5}}),
            self.metrics({"c": counters}),
        )

    # The exported text in export order, spelled out on purpose: changing a
    # name, a help text, the order or the 0.2 second slow frame threshold
    # changes the public metrics.
    PINNED_HELP = {
        "frames_total": "# HELP frigate_camera_frames_total Frames read from the camera's detect stream.",
        "skipped_total": "# HELP frigate_camera_skipped_frames_total Frames read but skipped for processing.",
        "frames_with_regions_total": "# HELP frigate_camera_frames_with_regions_total Frames with regions sent to the object detector.",
        "slow_frames_total": "# HELP frigate_camera_slow_frames_total Frames whose regions were not all answered within 0.2 seconds.",
        "frames_dropped_total": "# HELP frigate_camera_dropped_frames_total Processed frames dropped because the tracked object queue was full.",
        "regions_missed_total": "# HELP frigate_camera_missed_regions_total Regions that received no detections because the detector did not answer in time.",
    }

    def test_the_counter_help_lines_and_order_are_pinned(self):
        # every counter is pinned, in export order
        self.assertEqual(tuple(self.PINNED_HELP), CameraCounters.NAMES)
        expected = list(self.PINNED_HELP.values())

        text = self.metrics({"c": dict.fromkeys(CameraCounters.NAMES, 0)})
        help_lines = [line for line in text.splitlines() if line.startswith("# HELP")]
        start = help_lines.index(expected[0])
        # right after the camera metrics upstream exports
        self.assertEqual(
            help_lines[start - 1],
            "# HELP frigate_skipped_fps Frames per second skip for processing by frigate.",
        )
        self.assertEqual(help_lines[start : start + len(expected)], expected)

    def test_every_counter_has_a_metric(self):
        self.assertEqual(tuple(CAMERA_COUNTER_METRICS), CameraCounters.NAMES)

    def test_a_camera_without_the_counters_exports_none(self):
        text = self.metrics({"c": {"camera_fps": 5.0}})
        self.assertIn('frigate_camera_fps{camera_name="c"} 5.0', text)
        self.assertNotIn('frigate_camera_frames_total{camera_name="c"}', text)


class TestApp(unittest.TestCase):
    def test_the_maintainer_and_the_stats_share_one_dict(self):
        from frigate import app as frigate_app

        app = MagicMock(camera_counters={})
        with (
            patch.object(frigate_app, "CameraMaintainer") as maintainer,
            patch.object(frigate_app, "StatsEmitter"),
            patch.object(frigate_app, "stats_init") as init,
        ):
            frigate_app.FrigateApp.start_camera_processor(app)
            frigate_app.FrigateApp.start_stats_emitter(app)
        self.assertIs(
            bound(CameraMaintainer, maintainer.call_args)["camera_counters"],
            app.camera_counters,
        )
        self.assertIs(
            bound(stats_util.stats_init, init.call_args)["camera_counters"],
            app.camera_counters,
        )


if __name__ == "__main__":
    unittest.main()
