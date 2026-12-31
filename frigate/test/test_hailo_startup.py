"""Real beta camera-startup and shared-memory sizing, without starting workers."""

import queue
import sys
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(sys.platform == "linux", "Frigate startup requires Linux")
class TestHailoStartup(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        directory = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "object.hef"
        self.path.write_bytes(b"test fixture, never loaded on a device")
        usage = SimpleNamespace(total=1024 * 2**20, used=0, free=1024 * 2**20)
        self.stack.enter_context(
            patch("frigate.util.services.shutil.disk_usage", return_value=usage)
        )
        self.stack.enter_context(
            patch("frigate.util.services.get_fs_type", return_value="tmpfs")
        )
        self.stack.enter_context(
            patch("frigate.camera.maintainer.CameraConfigUpdateSubscriber")
        )
        self.device_probe = self.stack.enter_context(
            patch("frigate.detectors.plugins.hailo.detect_hailo_arch")
        )

    def tearDown(self):
        self.device_probe.assert_not_called()

    def camera(self, scene="default", enabled=True):
        return {
            "enabled": enabled,
            "ffmpeg": {"inputs": [{"path": "rtsp://test/stream", "roles": ["detect"]}]},
            "detect": {"width": 1280, "height": 720, "scene": scene},
        }

    def config(self, slots=1, cameras=None):
        from frigate.config import FrigateConfig

        return FrigateConfig.parse_object(
            {
                "mqtt": {"enabled": False},
                "models": [
                    {
                        "devices": ["hailo:PCIe"],
                        "path": str(self.path),
                        "hailo": {
                            "multi_process_service": True,
                            "async_mode": True,
                            "parallel_regions": slots,
                        },
                    }
                ],
                "cameras": cameras if cameras is not None else {"front": self.camera()},
            }
        )

    def maintainer(self, config):
        from frigate.camera.maintainer import CameraMaintainer

        return CameraMaintainer(
            config,
            {model.scene: queue.Queue() for model in config.models},
            queue.Queue(),
            {},
            {},
            {},
            threading.Event(),
            None,
        )

    def test_migrated_configs_construct_the_real_camera_maintainer(self):
        from frigate.config import FrigateConfig
        from frigate.util.config import migrate_models
        from frigate.util.services import calculate_shm_requirements, detection_slots_mb

        cases = (
            {"type": "cpu"},
            {"type": "hailo8l", "multi_process_service": True},
            {
                "type": "hailo8l",
                "multi_process_service": True,
                "async_mode": True,
                "parallel_regions": 1,
            },
            {
                "type": "hailo8l",
                "multi_process_service": True,
                "async_mode": True,
                "parallel_regions": 4,
            },
        )
        for detector in cases:
            with self.subTest(detector=detector):
                config = FrigateConfig.parse_object(
                    migrate_models(
                        {
                            "mqtt": {"enabled": False},
                            "detectors": {"test": detector},
                            "model": {"path": str(self.path)},
                            "cameras": {"front": self.camera()},
                        }
                    )
                )
                self.assertFalse(hasattr(config, "detectors"))
                self.assertFalse(hasattr(config, "model"))
                stats = calculate_shm_requirements(config)
                maintainer = self.maintainer(config)
                self.assertEqual(maintainer.shm_count, stats["shm_frame_count"])
                self.assertGreater(maintainer.shm_count, 0)
                expected_slots = detector.get("parallel_regions", 1)
                self.assertEqual(maintainer.regions_in_flight, expected_slots)
                self.assertEqual(detection_slots_mb(config) > 0, expected_slots > 1)

    def test_app_camera_startup_reaches_thread_start(self):
        from frigate.app import FrigateApp
        from frigate.camera.maintainer import CameraMaintainer

        for slots in (1, 4):
            with self.subTest(slots=slots):
                config = self.config(slots)
                app = SimpleNamespace(
                    config=config,
                    detection_queues={"default": queue.Queue()},
                    detected_frames_queue=queue.Queue(),
                    camera_metrics={},
                    camera_counters={},
                    ptz_metrics={},
                    stop_event=threading.Event(),
                    metrics_manager=None,
                )
                # Keep the real constructor and sizing path. Only prevent workers
                # from starting; no device, database, stream or media is opened.
                with patch.object(CameraMaintainer, "start", autospec=True) as start:
                    FrigateApp.start_camera_processor(app)
                start.assert_called_once_with(app.camera_maintainer)
                self.assertIs(app.camera_maintainer.config, config)
                self.assertGreater(app.camera_maintainer.shm_count, 0)

    def test_mixed_scenes_use_each_camera_and_the_largest_model_input(self):
        from frigate.config import FrigateConfig
        from frigate.const import DETECTION_OUTPUT_SIZE
        from frigate.util.services import calculate_shm_requirements, detection_slots_mb

        config = FrigateConfig.parse_object(
            {
                "mqtt": {"enabled": False},
                "models": [
                    {
                        "devices": ["hailo"],
                        "path": str(self.path),
                        "hailo": {"async_mode": True, "parallel_regions": 4},
                    },
                    {
                        "scene": "thermal",
                        "devices": ["hailo"],
                        "path": str(self.path),
                        "hailo": {"async_mode": True, "parallel_regions": 2},
                    },
                    {
                        "scene": "native",
                        "devices": ["cpu"],
                        "path": str(self.path),
                        "width": 640,
                        "height": 640,
                    },
                ],
                "cameras": {
                    "front": self.camera(),
                    "off": self.camera(enabled=False),
                    "thermal_cam": self.camera("thermal"),
                    "native_cam": self.camera("native"),
                },
            }
        )
        # Both default cameras need 3 extra slots, thermal needs 1, native 0.
        # Reserve 2 runtime cameras at the largest region count (3 each).
        expected = round(13 * (640 * 640 * 3 + DETECTION_OUTPUT_SIZE) / 2**20, 1)
        self.assertEqual(detection_slots_mb(config), expected)
        stats = calculate_shm_requirements(config)
        self.assertAlmostEqual(stats["available"], 1024 - 50 - expected, places=1)
        self.assertEqual(self.maintainer(config).shm_count, stats["shm_frame_count"])

    def test_runtime_cameras_get_a_reserve_even_with_no_configured_cameras(self):
        from frigate.const import DETECTION_OUTPUT_SIZE
        from frigate.util.services import detection_slots_mb

        config = self.config(4, cameras={})
        self.assertEqual(
            detection_slots_mb(config),
            round(6 * (320 * 320 * 3 + DETECTION_OUTPUT_SIZE) / 2**20, 1),
        )
        self.assertEqual(detection_slots_mb(self.config(1, cameras={})), 0.0)


if __name__ == "__main__":
    unittest.main()
