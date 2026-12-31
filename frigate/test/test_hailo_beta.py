"""Beta migration contracts, including legacy options and independent model scenes."""

import ast
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ROOT = Path(__file__).resolve().parents[2]


def migration():
    """Run the real migration independently of Linux runtime imports."""
    tree = ast.parse((ROOT / "frigate/util/config.py").read_text())
    function = next(
        node for node in tree.body if getattr(node, "name", None) == "migrate_models"
    )
    function.body = [
        node for node in function.body if not isinstance(node, ast.ImportFrom)
    ]
    namespace = {
        "Any": Any,
        "logger": Mock(),
        "config_types": {},
        "DETECTOR_DEVICE_FIELDS": {},
        "DROPPED_DETECTOR_OPTIONS": {},
    }
    exec(
        compile(ast.Module(body=[function], type_ignores=[]), "config.py", "exec"),
        namespace,
    )  # noqa: S102
    return namespace["migrate_models"]


class TestBetaMigration(unittest.TestCase):
    def test_legacy_hailo_options_are_not_silently_lost(self):
        options = {
            "async_mode": True,
            "batch_size": 4,
            "max_in_flight": 16,
            "parallel_regions": 2,
            "multi_process_service": True,
        }
        result = migration()(
            {
                "detectors": {
                    "hailo": {"type": "hailo8l", "device": "PCIe", **options}
                },
                "model": {"path": "/config/test.hef"},
            }
        )
        self.assertEqual(result["models"][0]["devices"], ["hailo:PCIe"])
        self.assertEqual(result["models"][0]["hailo"], options)
        self.assertEqual(result["models"][0]["path"], "/config/test.hef")
        self.assertNotIn("detectors", result)

    def test_ambiguous_legacy_pipeline_settings_fail_instead_of_selecting_one(self):
        with self.assertRaisesRegex(ValueError, "different async/MPS"):
            migration()(
                {
                    "detectors": {
                        "one": {"type": "hailo8l", "batch_size": 4},
                        "two": {"type": "hailo8l", "batch_size": 8},
                    }
                }
            )

    def test_omitted_and_explicit_legacy_defaults_can_share_a_model(self):
        result = migration()(
            {
                "detectors": {
                    "one": {"type": "hailo8l"},
                    "two": {"type": "hailo8l", "batch_size": 4, "async_mode": False},
                }
            }
        )
        self.assertEqual(result["models"][0]["hailo"]["batch_size"], 4)
        self.assertFalse(result["models"][0]["hailo"]["async_mode"])

    def test_pipeline_option_bounds(self):
        tree = ast.parse((ROOT / "frigate/detectors/detector_config.py").read_text())
        cls = next(
            node
            for node in tree.body
            if getattr(node, "name", None) == "HailoModelOptions"
        )
        namespace = {"BaseModel": BaseModel, "ConfigDict": ConfigDict, "Field": Field}
        exec(
            compile(
                ast.Module(body=[cls], type_ignores=[]), "detector_config.py", "exec"
            ),
            namespace,
        )  # noqa: S102
        model = namespace["HailoModelOptions"]
        self.assertFalse(model().async_mode)
        for field, value in (
            ("batch_size", 17),
            ("max_in_flight", 65),
            ("parallel_regions", 5),
        ):
            with self.assertRaises(ValidationError):
                model(**{field: value})

    def test_hailo_runtime_placement_is_published_without_loading_another_sdk(self):
        from frigate.util.hailo_diagnostics import report_hailo_device

        registry = types.SimpleNamespace(record_loaded_device=Mock())
        with patch.dict(sys.modules, {"frigate.detectors.detection_runners": registry}):
            report_hailo_device("plate.hef", "lpr_ppocr")
        registry.record_loaded_device.assert_called_once_with(
            "plate.hef", "hailo_ppocr", "Hailo MPS"
        )

    @unittest.skipUnless(
        sys.platform == "linux", "Full config and model routing require Linux"
    )
    def test_independent_scenes_preserve_async_and_direct_detector_queues(self):
        from frigate.config.config import FrigateConfig
        from frigate.detectors import all_pipelined, model_detectors, regions_in_flight

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {"HAILO_MPS_MODE": "bundled"}),
        ):
            path = Path(directory) / "object.hef"
            path.write_bytes(b"fake model, no SDK execution")
            config = FrigateConfig.parse_object(
                {
                    "mqtt": {"enabled": False},
                    "cameras": {
                        name: {
                            "ffmpeg": {
                                "inputs": [
                                    {"path": "rtsp://test/stream", "roles": ["detect"]}
                                ]
                            },
                            "detect": {"width": 320, "height": 180, "scene": scene},
                        }
                        for name, scene in (
                            ("front", "default"),
                            ("thermal_cam", "thermal"),
                        )
                    },
                    "models": [
                        {
                            "devices": ["hailo:PCIe"],
                            "path": str(path),
                            "hailo": {"async_mode": True, "parallel_regions": 2},
                        },
                        {"scene": "thermal", "devices": ["cpu"]},
                    ],
                }
            )
            hailo, cpu = config.models
            self.assertIs(config.model_for_camera("front"), hailo)
            self.assertIs(config.model_for_camera("thermal_cam"), cpu)
            self.assertTrue(all_pipelined(model_detectors(config, hailo)))
            self.assertEqual(regions_in_flight(model_detectors(config, hailo)), 2)
            self.assertFalse(all_pipelined(model_detectors(config, cpu)))
            self.assertEqual(regions_in_flight(model_detectors(config, cpu)), 1)

    @unittest.skipUnless(sys.platform == "linux", "Full config requires Linux")
    def test_identical_async_hefs_keep_separate_scene_queues(self):
        from frigate.config.config import FrigateConfig

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "object.hef"
            path.write_bytes(b"fake model, no SDK execution")
            config = FrigateConfig.parse_object(
                {
                    "mqtt": {"enabled": False},
                    "cameras": {},
                    "models": [
                        {
                            "scene": scene,
                            "devices": ["hailo:PCIe"],
                            "path": str(path),
                            "hailo": {
                                "multi_process_service": True,
                                "async_mode": True,
                            },
                        }
                        for scene in ("default", "thermal")
                    ],
                }
            )
            self.assertEqual(
                [model.scene for model in config.models], ["default", "thermal"]
            )
            self.assertTrue(
                all(
                    len(config.devices_for_model(model)) == 1 for model in config.models
                )
            )

    @unittest.skipUnless(sys.platform == "linux", "Watchdog imports require Linux")
    def test_dead_mps_client_restarts_only_its_detector(self):
        from frigate.watchdog import FrigateWatchdog

        detector = Mock()
        detector.detection_start.value = 0.0
        detector.detect_process.is_alive.return_value = False
        detector.detector_config = types.SimpleNamespace(
            type="hailo", multi_process_service=True
        )
        watchdog = FrigateWatchdog({"hailo:PCIe": detector}, Mock())
        with (
            patch("frigate.watchdog.restart_frigate") as restart,
            patch("frigate.watchdog.raise_notice") as notice,
        ):
            watchdog._check_detectors()
        detector.start_or_restart.assert_called_once_with()
        restart.assert_not_called()
        notice.assert_called_once()

    @unittest.skipUnless(sys.platform == "linux", "Full config requires Linux")
    def test_async_rejects_duplicate_runners_for_one_scene(self):
        from frigate.config.config import FrigateConfig

        with self.assertRaisesRegex(ValueError, "exactly one device per model scene"):
            FrigateConfig.parse_object(
                {
                    "mqtt": {"enabled": False},
                    "cameras": {},
                    "models": [
                        {
                            "devices": ["hailo", "hailo"],
                            "path": "/config/model.hef",
                            "hailo": {"async_mode": True},
                        },
                    ],
                }
            )


if __name__ == "__main__":
    unittest.main()
