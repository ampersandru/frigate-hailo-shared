"""Several regions of a camera's frame in flight at once (request slots).

detect_many runs against the real PipelinedDetectorRunner, shared memory and
ZMQ proxy, with a hand-driven fake detector whose result score is the input's
pixel value. Also the resolver, the shared memory sites, the shm sizing and the
camera's wiring.
"""

import importlib
import os
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import DEFAULT, MagicMock, patch

import numpy as np
from pydantic import ValidationError

from frigate.camera import CameraCounters
from frigate.camera.maintainer import CameraMaintainer
from frigate.comms.object_detector_signaler import (
    DetectorProxy,
    ObjectDetectorPublisher,
    ObjectDetectorSubscriber,
    request_slot,
    slot_name,
)
from frigate.const import CACHE_DIR, DETECTION_OUTPUT_SIZE
from frigate.detectors import regions_in_flight
from frigate.object_detection import base
from frigate.test.detection_helpers import CAM, H, W, stub_maintainer
from frigate.test.test_pipelined_detector_runner import (
    ZMQ_SETTLE_S,
    ManualDetector,
    RunnerHarness,
    detector_cfg,
    make_runner,
    result_for,
    wait_until,
)
from frigate.util.image import UntrackedSharedMemory
from frigate.util.services import calculate_shm_requirements

# the module: frigate.video re-exports its detect() function under this name
video_detect = importlib.import_module("frigate.video.detect")

MODEL_SIZE = 320 * 320 * 3  # detector_cfg's default model


def hailo(**fields):
    return detector_cfg("hailo", **fields)


def pipelined(slots: int) -> dict:
    return {"a": hailo(async_mode=True, parallel_regions=slots)}


def exists(name: str) -> bool:
    try:
        UntrackedSharedMemory(name=name).close()
    except FileNotFoundError:
        return False
    return True


class TestResolver(unittest.TestCase):
    def test_slots_only_for_one_pipelined_detector(self):
        cases = [
            ({}, 1),
            (pipelined(4), 4),
            ({"a": hailo(async_mode=True)}, 1),
            ({"a": hailo(parallel_regions=4)}, 1),  # not pipelined
            (
                {
                    "a": hailo(async_mode=True, parallel_regions=2),
                    "b": hailo(async_mode=True, parallel_regions=3),
                },
                1,
            ),
            (
                {
                    "a": hailo(async_mode=True, parallel_regions=4),
                    "b": detector_cfg("cpu"),
                },
                1,
            ),
            # another plugin's extra key is ignored
            ({"a": detector_cfg("cpu", parallel_regions=4)}, 1),
        ]
        for detectors, slots in cases:
            with self.subTest(detectors=detectors):
                self.assertEqual(regions_in_flight(detectors), slots)

    def test_parallel_regions_is_bounded(self):
        for bad in (0, 5):
            with self.subTest(parallel_regions=bad):
                with self.assertRaises(ValidationError):
                    hailo(async_mode=True, parallel_regions=bad)


class ShmTestCase(unittest.TestCase):
    CAMERA = "slots_test_cam"
    SLOTS = 3

    def segments(self, slots: int | None = None) -> list[str]:
        names = []
        for i in range(slots or self.SLOTS):
            names += [slot_name(self.CAMERA, i), f"out-{slot_name(self.CAMERA, i)}"]
        return names

    def tearDown(self) -> None:
        for name in self.segments(4):
            base._unlink(name)


class TestOpenDetectionShms(ShmTestCase):
    def test_every_slot_gets_an_input_and_an_output(self):
        made = base.open_detection_shms(self.CAMERA, 3, 1000)
        self.assertEqual([s.name for s, _ in made], self.segments())
        self.assertTrue(all(created for _, created in made))
        self.assertEqual(
            [s.size for s, _ in made], [1000, DETECTION_OUTPUT_SIZE] * self.SLOTS
        )
        again = base.open_detection_shms(self.CAMERA, 3, 1000)
        self.assertFalse(any(created for _, created in again), "not reused")
        for shm, _ in made + again:
            shm.close()

    def test_a_leftover_of_the_wrong_size_is_replaced(self):
        UntrackedSharedMemory(name=self.CAMERA, create=True, size=100).close()
        made = base.open_detection_shms(self.CAMERA, 1, 5000)
        self.assertEqual((made[0][0].size, made[0][1]), (5000, True))
        for shm, _ in made:
            shm.close()

    def test_leftover_slots_past_k_are_unlinked(self):
        for shm, _ in base.open_detection_shms(self.CAMERA, 4, 1000):
            shm.close()  # an earlier run, at K=4
        for shm, _ in base.open_detection_shms(self.CAMERA, 2, 1000):
            shm.close()
        self.assertEqual(
            [exists(n) for n in self.segments(4)], [True] * 4 + [False] * 4
        )


class TestApp(ShmTestCase):
    def start(self, detectors: dict) -> SimpleNamespace:
        from frigate.app import FrigateApp

        app = SimpleNamespace(
            config=stub_maintainer(detectors).config,
            detection_shms=[],
            detectors={},
            detection_queues={"default": None},
            stop_event=None,
        )
        app.config.cameras = {self.CAMERA: None}
        with patch("frigate.app.ObjectDetectProcess"):
            FrigateApp.start_detectors(app)
        self.addCleanup(lambda: [s.close() for s in app.detection_shms])
        return app

    def test_the_app_makes_every_slot_at_startup(self):
        app = self.start(pipelined(self.SLOTS))
        self.assertEqual([s.name for s in app.detection_shms], self.segments())

    def test_the_app_replaces_a_leftover_of_the_wrong_size(self):
        UntrackedSharedMemory(name=self.CAMERA, create=True, size=100).close()
        app = self.start(pipelined(2))
        self.assertEqual(app.detection_shms[0].size, MODEL_SIZE)

    def test_one_slot_keeps_upstreams_segments(self):
        for detectors in (pipelined(1), {"a": hailo(parallel_regions=3)}):
            with self.subTest(detectors=detectors):
                with patch("frigate.app.open_detection_shms") as opened:
                    app = self.start(detectors)
                opened.assert_not_called()
                self.assertEqual(
                    [(s.name, s.size) for s in app.detection_shms],
                    [(self.CAMERA, MODEL_SIZE), (f"out-{self.CAMERA}", 480)],
                )
                for shm in app.detection_shms:
                    shm.close()
                    shm.unlink()


class TestConfigWarning(unittest.TestCase):
    """A detector asking for regions in flight that cannot apply is warned about
    where the config is validated."""

    def validate(self, detectors: dict) -> None:
        from frigate.config import FrigateConfig

        first = next(iter(detectors.values()))
        options = {
            key: first[key]
            for key in ("async_mode", "parallel_regions", "batch_size", "max_in_flight")
            if key in first
        }
        model = {
            "devices": [detector.get("type", "cpu") for detector in detectors.values()]
        }
        if first.get("type") == "hailo":
            model["hailo"] = options
        FrigateConfig(
            mqtt={"host": "mqtt"},
            models=[model],
            cameras={
                "cam": {
                    "ffmpeg": {
                        "inputs": [
                            {"path": "rtsp://10.0.0.1:554/video", "roles": ["detect"]}
                        ]
                    },
                    "detect": {"height": 1080, "width": 1920, "fps": 5},
                }
            },
        )

    def test_regions_that_cannot_apply_are_warned_about(self):
        cases = {
            "not pipelined": {"a": {"type": "hailo", "parallel_regions": 3}},
        }
        for case, detectors in cases.items():
            with self.subTest(case=case):
                with self.assertLogs("frigate.config.config", "WARNING") as logs:
                    self.validate(detectors)
                self.assertTrue(
                    any("regions in flight" in line for line in logs.output)
                )

    def test_multiple_pipelined_object_detectors_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.validate(
                {
                    "a": {"type": "hailo", "async_mode": True, "parallel_regions": 2},
                    "b": {"type": "hailo", "async_mode": True, "parallel_regions": 3},
                }
            )

    def test_configs_that_apply_or_do_not_ask_warn_about_nothing(self):
        cases = {
            "cpu": {"a": {"type": "cpu"}},
            "hailo defaults": {"a": {"type": "hailo"}},
            "pipelined alone": {
                "a": {"type": "hailo", "async_mode": True, "parallel_regions": 4}
            },
        }
        for case, detectors in cases.items():
            with self.subTest(case=case):
                with patch("frigate.config.config.logger.warning") as warning:
                    self.validate(detectors)
                self.assertFalse(
                    any(
                        "regions in flight" in c.args[0] for c in warning.call_args_list
                    )
                )


class TestMaintainer(ShmTestCase):
    def add(self, maintainer: CameraMaintainer) -> MagicMock:
        """Starts the camera's processor as a runtime add; the tracker class."""
        camera = SimpleNamespace(
            enabled_in_config=True,
            onvif=SimpleNamespace(autotracking=SimpleNamespace(enabled=False)),
            detect=None,
        )
        with (
            patch("frigate.camera.maintainer.CameraTracker") as tracker,
            patch("frigate.camera.maintainer.CameraMetrics"),
            patch("frigate.camera.maintainer.PTZMetrics"),
            patch("frigate.camera.maintainer.get_camera_regions_grid"),
        ):
            maintainer._CameraMaintainer__start_camera_processor(
                self.CAMERA, camera, runtime=True
            )
        return tracker

    def stop(self, maintainer: CameraMaintainer) -> None:
        """Runs the maintainer to its exit."""
        maintainer.camera_processes = {}  # mocked: nothing to stop
        maintainer.stop_event = threading.Event()
        maintainer.stop_event.set()
        maintainer.update_subscriber = MagicMock()
        maintainer.frame_manager = MagicMock()
        with patch.object(
            CameraMaintainer, "_CameraMaintainer__init_historical_regions"
        ):
            maintainer.run()

    def test_a_runtime_camera_gets_every_slot_until_the_maintainer_exits(self):
        maintainer = stub_maintainer(pipelined(self.SLOTS))
        tracker = self.add(maintainer)
        self.assertEqual(tracker.call_args.kwargs["regions_in_flight"], self.SLOTS)
        self.assertEqual(
            sorted(s.name for s in maintainer.detection_shms), sorted(self.segments())
        )
        self.add(maintainer)  # a re-add keeps the same segments
        self.assertEqual(len(maintainer.detection_shms), 2 * self.SLOTS)
        self.stop(maintainer)
        self.assertEqual(maintainer.detection_shms, [])
        self.assertFalse(any(exists(n) for n in self.segments()))

    def test_the_maintainer_never_unlinks_the_apps_segments(self):
        made = base.open_detection_shms(self.CAMERA, self.SLOTS, MODEL_SIZE)
        maintainer = stub_maintainer(pipelined(self.SLOTS))
        self.add(maintainer)  # a startup camera, re-added
        self.assertEqual(maintainer.detection_shms, [])
        self.stop(maintainer)
        self.assertTrue(all(exists(n) for n in self.segments()))
        for shm, _ in made:
            shm.close()

    def test_one_slot_keeps_upstreams_runtime_segments(self):
        maintainer = stub_maintainer(pipelined(1))
        with patch("frigate.camera.maintainer.open_detection_shms") as opened:
            tracker = self.add(maintainer)
        opened.assert_not_called()
        self.assertEqual(tracker.call_args.kwargs["regions_in_flight"], 1)
        self.assertEqual(maintainer.detection_shms, [])
        self.assertEqual(
            [exists(n) for n in self.segments(2)], [True, True, False, False]
        )

    def shm_log(self, slots: int, frames: int) -> str:
        maintainer = stub_maintainer(pipelined(slots))
        stats = {
            "total": 64,
            "available": 10,
            "camera_frame_size": 5,
            "shm_frame_count": frames,
            "min_shm": 200,
        }
        with (
            patch(
                "frigate.camera.maintainer.calculate_shm_requirements",
                return_value=stats,
            ),
            self.assertLogs("frigate.camera.maintainer", "WARNING") as logs,
        ):
            maintainer._CameraMaintainer__calculate_shm_frame_count()
        return logs.records[0].levelname

    def test_too_few_frames_is_an_error_only_with_several_slots(self):
        self.assertEqual(self.shm_log(4, 2), "ERROR")
        self.assertEqual(self.shm_log(4, 3), "WARNING")
        self.assertEqual(self.shm_log(1, 2), "WARNING")


class TestShmSizing(unittest.TestCase):
    def sizing(self, detectors: dict, total_mb: int = 1024, cameras: int = 1):
        from frigate.config import FrigateConfig

        first = next(iter(detectors.values()))
        model = {"devices": [first.type], "width": 320, "height": 320}
        if first.type == "hailo":
            model["hailo"] = {
                key: getattr(first, key)
                for key in (
                    "multi_process_service",
                    "async_mode",
                    "parallel_regions",
                    "batch_size",
                    "max_in_flight",
                )
            }
        camera = {
            "ffmpeg": {"inputs": [{"path": "rtsp://test/stream", "roles": ["detect"]}]},
            "detect": {"width": 1280, "height": 720},
        }
        config = FrigateConfig(
            mqtt={"enabled": False},
            models=[model],
            cameras={f"c{i}": camera for i in range(cameras)}
            | {"off": {**camera, "enabled": False}},
        )
        size = total_mb * 2**20
        usage = SimpleNamespace(total=size, used=0, free=size)
        with (
            patch("frigate.util.services.shutil.disk_usage", return_value=usage),
            patch("frigate.util.services.get_fs_type", return_value="tmpfs"),
        ):
            return calculate_shm_requirements(config)

    def test_one_slot_is_sized_as_upstream(self):
        # upstream's figures: 1.6 MB a frame, the camera and 2 spare
        expected = {
            "total": 1024.0,
            "used": 0.0,
            "free": 1024.0,
            "mount_type": "tmpfs",
            "available": 974.0,
            "camera_frame_size": 1.6 + 2 * 1.6,
            "shm_frame_count": 50,
            "min_shm": 146,
        }
        for detectors in (pipelined(1), {"a": detector_cfg("cpu")}):
            with self.subTest(detectors=detectors):
                self.assertEqual(self.sizing(detectors), expected)
        # no floor: a /dev/shm too small for 1 frame gives 0, as upstream
        self.assertEqual(self.sizing(pipelined(1), 52)["shm_frame_count"], 0)

    def test_each_cameras_extra_slots_are_counted_once(self):
        one, four = self.sizing(pipelined(1)), self.sizing(pipelined(4))
        self.assertEqual(four["camera_frame_size"], one["camera_frame_size"])
        # 3 extra slots for both configured cameras and the 2 spare
        extra = round(4 * 3 * (MODEL_SIZE + DETECTION_OUTPUT_SIZE) / 2**20, 1)
        self.assertAlmostEqual(one["available"] - four["available"], extra, places=1)
        self.assertEqual(
            four["min_shm"], round(50 + extra + one["camera_frame_size"] * 20)
        )

    def test_several_slots_never_leave_a_ring_that_cannot_wrap(self):
        tiny = self.sizing(pipelined(4), total_mb=60, cameras=15)
        self.assertEqual(tiny["shm_frame_count"], 2)


class Canned:
    """Answers each input (a region's index) with that region's detections."""

    def __init__(self, found: list[list]) -> None:
        self.found = found

    def detect_many(self, regions, prepare, threshold=0.4):
        return [self.found[prepare(region)] for region in regions]


class TestCameraWiring(unittest.TestCase):
    REGIONS = [(10, 20, 110, 120), (100, 100, 200, 200)]
    FOUND = [
        [
            ("person", 0.9, (0.1, 0.2, 0.5, 0.6)),
            ("car", 0.8, (0.1, 0.2, 0.5, 0.6)),  # not tracked
        ],
        [("person", 0.7, (0.99, 0.99, 1.0, 1.0))],  # outside the frame
    ]

    def camera(self) -> SimpleNamespace:
        return SimpleNamespace(
            detect=SimpleNamespace(width=200, height=200),
            objects=SimpleNamespace(track=["person"], filters={}),
        )

    def test_regions_give_upstreams_detections(self):
        prepare = lambda frame, model, region: self.REGIONS.index(region)  # noqa: E731
        with patch.object(video_detect, "create_tensor_input", prepare):
            detections = video_detect.detect_regions(
                Canned(self.FOUND), None, None, self.camera(), self.REGIONS
            )
        # tracked, in the frame, in frame coordinates: what detect() gives
        self.assertEqual(
            detections,
            [("person", 0.9, (30, 30, 70, 70), 1600, 1.0, self.REGIONS[0])],
        )

    def test_the_camera_process_passes_its_slots_on(self):
        config = SimpleNamespace(
            name="c",
            frame_shape=(1, 1),
            motion=None,
            detect=SimpleNamespace(fps=5),
            onvif=SimpleNamespace(autotracking=SimpleNamespace(enabled=False)),
        )
        tracker = video_detect.CameraTracker(
            config,
            None,
            {},
            None,
            None,
            SimpleNamespace(frame_queue=queue.Queue()),
            CameraCounters(),
            None,
            None,
            threading.Event(),
            request_ids=True,
            regions_in_flight=3,
        )
        with patch.multiple(
            video_detect,
            RemoteObjectDetector=DEFAULT,
            ImprovedMotionDetector=DEFAULT,
            NorfairTracker=DEFAULT,
            SharedMemoryFrameManager=DEFAULT,
            InterProcessRequestor=DEFAULT,
            process_frames=DEFAULT,
        ) as mocks:
            with patch.object(video_detect.CameraTracker, "pre_run_setup"):
                tracker.run()
        detector = mocks["RemoteObjectDetector"].call_args.kwargs
        self.assertEqual(
            (detector["regions_in_flight"], detector["request_ids"]), (3, True)
        )
        self.assertEqual(
            mocks["process_frames"].call_args.kwargs["regions_in_flight"], 3
        )


class StopLoop(Exception):
    pass


class TestProcessFrames(unittest.TestCase):
    """Which detection path the camera loop takes."""

    REGIONS = [(0, 0, 320, 320), (320, 0, 640, 320)]

    def one_frame(self, regions_in_flight: int) -> dict:
        frames: queue.Queue = queue.Queue()
        frames.put(("f", 1.0))
        camera_config = MagicMock()
        camera_config.detect.enabled = True
        motion = MagicMock()
        motion.is_calibrating.return_value = True
        tracker = MagicMock(tracked_objects={}, untracked_object_boxes=[])
        ptz = MagicMock()
        ptz.autotracker_enabled.value = False
        ptz.start_time.value = 0.0
        ptz.stop_time.value = 0.0
        frame_manager = MagicMock()
        frame_manager.get.return_value = np.zeros((6, 4), np.uint8)
        with patch.multiple(
            video_detect,
            CameraConfigUpdateSubscriber=DEFAULT,
            get_min_region_size=DEFAULT,
            get_startup_regions=DEFAULT,
            detect=DEFAULT,
            detect_regions=DEFAULT,
            reduce_detections=DEFAULT,
        ) as mocks:
            subscriber = mocks["CameraConfigUpdateSubscriber"].return_value
            subscriber.check_for_updates.return_value = {}
            mocks["get_min_region_size"].return_value = 320
            mocks["get_startup_regions"].return_value = self.REGIONS
            mocks["detect"].return_value = []
            mocks["detect_regions"].return_value = []
            # the detections are made by now
            mocks["reduce_detections"].side_effect = StopLoop
            with self.assertRaises(StopLoop):
                video_detect.process_frames(
                    MagicMock(),
                    frames,
                    (4, 4),
                    MagicMock(),
                    camera_config,
                    frame_manager,
                    motion,
                    MagicMock(),
                    tracker,
                    MagicMock(),
                    MagicMock(),
                    CameraCounters(),
                    threading.Event(),
                    ptz,
                    [],
                    exit_on_empty=True,
                    regions_in_flight=regions_in_flight,
                )
        return mocks

    def test_one_slot_detects_region_by_region_as_upstream(self):
        mocks = self.one_frame(1)
        self.assertEqual(
            [c.args[4] for c in mocks["detect"].call_args_list], self.REGIONS
        )
        mocks["detect_regions"].assert_not_called()

    def test_several_slots_detect_the_frames_regions_together(self):
        mocks = self.one_frame(3)
        mocks["detect"].assert_not_called()
        mocks["detect_regions"].assert_called_once()
        self.assertEqual(mocks["detect_regions"].call_args.args[4], self.REGIONS)


class TestReplyPrefixes(unittest.TestCase):
    def setUp(self) -> None:
        os.makedirs(CACHE_DIR, exist_ok=True)
        proxy = DetectorProxy()
        self.addCleanup(proxy.stop)
        self.publisher = ObjectDetectorPublisher()
        self.addCleanup(self.publisher.stop)

    def heard(self, slot_replies: bool, count: int) -> list[str | None]:
        """The first count replies heard. The camera's own is published last,
        so a reply heard that should not be comes before it."""
        subscriber = ObjectDetectorSubscriber("cam", slot_replies=slot_replies)
        self.addCleanup(subscriber.stop)
        time.sleep(ZMQ_SETTLE_S)
        for request in ("cam2/1", "cam2~1/2", "cam_2~1/3", "cam~1/4", "cam/5"):
            self.publisher.publish(request)
        return [subscriber.check_for_update(5) for _ in range(count)]

    def test_a_camera_with_slots_hears_only_its_own_slots(self):
        self.assertEqual(
            self.heard(True, 2),
            ["object_detector/cam~1/4/", "object_detector/cam/5/"],
        )

    def test_a_camera_without_slots_keeps_its_one_subscription(self):
        self.assertEqual(self.heard(False, 1), ["object_detector/cam/5/"])


class TestRequestIdsRequired(unittest.TestCase):
    def test_several_slots_without_request_ids_are_refused(self):
        with self.assertRaises(ValueError):
            base.RemoteObjectDetector(
                CAM, {}, queue.Queue(), None, threading.Event(), regions_in_flight=2
            )


class SlotHarness(RunnerHarness):
    """CAM with several request slots, the real pipelined runner and a manual
    fake detector."""

    slots = 4

    def setUp(self) -> None:
        super().setUp()  # makes CAM's own slot
        for shm, created in base.open_detection_shms(CAM, self.slots, H * W * 3):
            if created:
                self.addCleanup(shm.unlink)
            self.addCleanup(shm.close)
        self.fake = ManualDetector()
        p = patch.object(base, "AsyncLocalObjectDetector", lambda **kw: self.fake)
        p.start()
        self.addCleanup(p.stop)
        self.runner = make_runner(
            self.queue, self.stop_event, SimpleNamespace(height=H, width=W)
        )
        self.run_in_thread(self.runner)
        self.remote = self.camera(self.slots)

    @staticmethod
    def frame(value: int) -> np.ndarray:
        return np.full((1, H, W, 3), value, np.uint8)

    def answer(self, request: str, value: float) -> None:
        self.fake.results.put((request, result_for(value)))

    def sent(self) -> tuple[str, float]:
        return self.fake.sent.get(timeout=5)

    def responder(self, skip=(), delay: float = 0.0) -> list[int]:
        """Answers everything sent (except values in skip): with no delay,
        each batch in reverse order; with one, each request alone after it.
        Returns the batch sizes."""
        batches: list[int] = []

        def run() -> None:
            while not self.stop_event.is_set():
                try:
                    batch = [self.fake.sent.get(timeout=0.05)]
                except queue.Empty:
                    continue
                if delay:
                    time.sleep(delay)
                else:
                    time.sleep(0.02)  # let the camera fill its slots
                    while True:
                        try:
                            batch.append(self.fake.sent.get_nowait())
                        except queue.Empty:
                            break
                batches.append(len(batch))
                for request, value in reversed(batch):
                    if value not in skip:
                        self.answer(request, value)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.stop_event.set)  # before the join
        return batches

    def many(self, *values: int) -> list[list[int]]:
        results = self.remote.detect_many(list(values), self.frame, threshold=0.001)
        return [[round(d[1] * 255) for d in region] for region in results]

    def many_in_background(self, *values: int) -> list:
        done: list = []
        thread = threading.Thread(target=lambda: done.append(self.many(*values)))
        thread.start()
        self.addCleanup(thread.join, 5)
        return done


class TestDetectMany(SlotHarness):
    def test_results_come_back_in_region_order(self):
        batches = self.responder()
        self.assertEqual(self.many(1, 2, 3, 4, 5, 6), [[1], [2], [3], [4], [5], [6]])
        self.assertLessEqual(max(batches), self.slots, "more than one per slot")
        self.assertGreater(max(batches), 1, "never more than one in flight")
        self.assertEqual(self.remote.regions_missed.value, 0)

    def test_several_slots_match_one_slot_element_for_element(self):
        self.responder()
        values = (5, 5, 3, 5, 9, 3)
        one = [self.remote.detect(self.frame(v), threshold=0.001) for v in values]
        many = self.remote.detect_many(list(values), self.frame, threshold=0.001)
        self.assertEqual(many, one)

    def test_a_slot_is_refilled_as_soon_as_it_answers(self):
        self.remote.slots = self.remote.slots[:2]
        done = self.many_in_background(1, 2, 3, 4)
        first, second = self.sent(), self.sent()
        self.assertEqual({first[1], second[1]}, {1, 2})
        self.answer(*second)
        third = self.sent()
        self.assertEqual(third[1], 3)
        self.assertEqual(request_slot(third[0]), request_slot(second[0]))
        self.answer(*first)
        fourth = self.sent()
        self.answer(*third)
        self.answer(*fourth)
        self.assertTrue(wait_until(lambda: done))
        self.assertEqual(done[0], [[1], [2], [3], [4]])

    def test_one_deadline_for_the_whole_frame(self):
        self.responder(skip={2, 4})  # two regions never answered
        with patch.object(base, "DETECTION_TIMEOUT_S", 0.5):
            start = time.monotonic()
            self.assertEqual(self.many(1, 2, 3, 4), [[1], [], [3], []])
            self.assertLess(time.monotonic() - start, 0.9)
        self.assertEqual(self.remote.regions_missed.value, 2)

    def test_answers_do_not_move_the_frames_deadline(self):
        self.remote.slots = self.remote.slots[:2]
        self.responder(delay=0.3)  # one answer every 0.3 s
        with patch.object(base, "DETECTION_TIMEOUT_S", 0.5):
            start = time.monotonic()
            self.assertEqual(self.many(1, 2, 3), [[1], [], []])
            self.assertLess(time.monotonic() - start, 0.7)
        self.assertEqual(self.remote.regions_missed.value, 2)

    def test_regions_never_sent_by_the_deadline_get_none(self):
        self.remote.slots = self.remote.slots[:2]  # nothing is answered
        with patch.object(base, "DETECTION_TIMEOUT_S", 0.3):
            self.assertEqual(self.many(1, 2, 3, 4), [[], [], [], []])
        self.assertEqual(self.remote.regions_missed.value, 4, "two sent, two not")
        self.assertEqual(sorted(v for _, v in (self.sent(), self.sent())), [1, 2])
        self.assertTrue(self.fake.sent.empty(), "an unsent region was sent")

    def test_a_late_reply_is_never_taken_for_the_next_frame(self):
        with patch.object(base, "DETECTION_TIMEOUT_S", 0.3):
            self.assertEqual(self.many(2), [[]])
        late = self.sent()
        done = self.many_in_background(7)
        newer = self.sent()
        self.assertEqual(request_slot(newer[0]), request_slot(late[0]))
        self.answer(*late)  # the old request's answer arrives first
        self.assertTrue(wait_until(lambda: self.runner.late_results_total.value == 1))
        self.answer(*newer)
        self.assertTrue(wait_until(lambda: done))
        self.assertEqual(done[0], [[7]])

    def test_replies_published_after_a_frame_gave_up_are_not_the_next_frames(self):
        with patch.object(base, "DETECTION_TIMEOUT_S", 0.3):
            self.assertEqual(self.many(2, 3), [[], []])
        for request, value in (self.sent(), self.sent()):
            self.answer(request, value)  # still each slot's latest: published
        self.assertTrue(wait_until(lambda: not self.runner._waiting))
        # the replies wait in the camera's socket
        self.assertTrue(self.remote.detector_subscriber.socket.poll(5000))
        self.responder(delay=0.1)
        self.assertEqual(self.many(7, 8), [[7], [8]])

    def test_cleanup_leaves_the_extra_slots_to_their_owner(self):
        with patch.object(self.remote, "shm"), patch.object(self.remote, "out_shm"):
            self.remote.cleanup()
        self.remote.detector_subscriber = MagicMock()
        for i in range(1, self.slots):
            self.assertTrue(exists(slot_name(CAM, i)))
            self.assertTrue(exists(f"out-{slot_name(CAM, i)}"))

    def test_detection_fps_counts_every_region(self):
        self.responder()
        self.many(1, 2, 3, 4, 5)
        self.assertEqual(len(self.remote.fps._timestamps), 5)


if __name__ == "__main__":
    unittest.main()
