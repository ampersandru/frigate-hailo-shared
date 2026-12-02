"""Shared Hailo Frigate+ selection, identity, and restart regression tests."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from pydantic import BaseModel

from frigate.hailo_shared_worker import Engine
from frigate.util.hailo_model import cached_plus_model, file_sha256, plus_detector_type


class TestSharedHailoPlus(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name)
        self.hef = self.cache / "hailo-model-id"
        self.hef.write_bytes(b"test HEF")
        self.metadata = self.cache / "hailo-model-id.json"
        self.info = {
            "width": 640,
            "height": 640,
            "inputShape": "nhwc",
            "pixelFormat": "rgb",
            "inputDataType": "int",
            "supportedDetectors": ["hailo8l"],
            "type": "yolo-generic",
            "labelMap": {"0": "person", "1": "face", "2": "package"},
        }
        self.selection = {"plus_id": "hailo-model-id"}
        self.save_metadata()

    def save_metadata(self):
        self.metadata.write_text(json.dumps(self.info))
        self.selection.update(
            sha256=file_sha256(self.hef), metadata_sha256=file_sha256(self.metadata)
        )

    def engine(self):
        engine = Engine.__new__(Engine)
        engine.base_manifest = {
            "object": {"path": "/models/coco.hef", "sha256": "coco"}
        }
        engine.manifest = {"object": cached_plus_model(self.cache, self.selection)}
        engine.cache_dir = self.cache
        engine.object_selection = None
        engine.state_path = self.cache / "models-state.json"
        engine.face_models_enabled = True
        engine.restart_requested = threading.Event()
        engine.control_lock = threading.Lock()
        return engine

    def test_hailo_compatibility_alias_is_scoped(self):
        self.assertEqual(plus_detector_type("hailo_shared"), "hailo8l")
        self.assertEqual(plus_detector_type("openvino"), "openvino")
        self.assertIsNone(plus_detector_type(None))

    def test_resolves_320_and_640_with_non_coco_labels(self):
        for size in (320, 640):
            self.info.update(width=size, height=size)
            self.save_metadata()
            spec = cached_plus_model(self.cache, self.selection)
            self.assertEqual(spec["input_shape"], [size, size, 3])
            self.assertEqual(spec["label_count"], 3)

    def test_rejects_onnx_metadata_wrong_contract_and_tampering(self):
        for key, value in (
            ("supportedDetectors", ["openvino"]),
            ("inputShape", "nchw"),
            ("pixelFormat", "bgr"),
            ("inputDataType", "float"),
            ("width", 1280),
            ("labelMap", {}),
        ):
            original = self.info[key]
            self.info[key] = value
            self.save_metadata()
            with self.subTest(key=key), self.assertRaises(ValueError):
                cached_plus_model(self.cache, self.selection)
            self.info[key] = original
        self.save_metadata()
        self.hef.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            cached_plus_model(self.cache, self.selection)
        self.save_metadata()
        self.metadata.write_text(self.metadata.read_text() + " ")
        with self.assertRaises(ValueError):
            cached_plus_model(self.cache, self.selection)

    def test_rejects_paths_and_missing_cache_before_restart(self):
        engine = self.engine()
        for model_id in ("../secret", "/tmp/test", "", None):
            with self.subTest(model_id=model_id), self.assertRaises(ValueError):
                cached_plus_model(self.cache, {**self.selection, "plus_id": model_id})
        self.metadata.unlink()
        with self.assertRaises(ValueError):
            engine.configure_object(self.selection)
        self.assertFalse(engine.restart_requested.is_set())
        self.assertFalse(engine.state_path.exists())

    def test_selection_is_atomic_preserves_faces_and_can_revert(self):
        engine = self.engine()
        self.assertTrue(engine.configure_object(self.selection)["restart_required"])
        state = json.loads(engine.state_path.read_text())
        self.assertEqual(state, {"face_models_enabled": True, "object": self.selection})
        self.assertIsNone(engine.object_selection)  # No live stream mutation.
        engine.restart_requested.clear()
        engine.object_selection = self.selection
        self.assertFalse(engine.configure_object(self.selection)["restart_required"])
        engine.configure_face(False)
        self.assertEqual(
            json.loads(engine.state_path.read_text())["object"], self.selection
        )
        engine.restart_requested.clear()
        engine.configure_object({"plus_id": None, "sha256": "coco"})
        self.assertNotIn("object", json.loads(engine.state_path.read_text()))

    def test_stale_model_requests_never_reach_hardware(self):
        engine = self.engine()
        engine.infer = Mock(return_value=np.zeros((20, 6), np.float32))
        image = np.zeros((640, 640, 3), np.uint8)
        for options in (
            {},
            {"model_sha256": "wrong"},
            {"model_sha256": self.selection["sha256"]},
        ):
            with self.assertRaises(ValueError):
                engine.dispatch("object", image, options)
        engine.infer.assert_not_called()
        result = engine.dispatch(
            "object",
            image,
            {
                "model_sha256": self.selection["sha256"],
                "metadata_sha256": self.selection["metadata_sha256"],
            },
        )
        self.assertEqual(result.shape, (20, 6))
        engine.infer.assert_called_once()

    def load_plugin(self):
        path = Path(__file__).parents[1] / "detectors/plugins/hailo_shared.py"
        spec = importlib.util.spec_from_file_location("_shared_hailo_plugin_test", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(
            sys.modules,
            {
                "frigate.detectors.detection_api": SimpleNamespace(DetectionApi=object),
                "frigate.detectors.detector_config": SimpleNamespace(
                    BaseDetectorConfig=BaseModel
                ),
            },
        ):
            spec.loader.exec_module(module)
        return module

    def test_detector_requests_selection_waits_and_binds_each_tensor(self):
        module = self.load_plugin()
        client = Mock()
        loaded = {
            "sha256": self.selection["sha256"],
            "metadata_sha256": self.selection["metadata_sha256"],
            "plus_id": self.selection["plus_id"],
            "input_shape": [640, 640, 3],
            "loaded": True,
        }
        status = {"online": True, "models": {"object": {**loaded, "sha256": "old"}}}

        def control(operation, **kwargs):
            if operation == "status":
                return status
            self.assertEqual(kwargs["selection"], self.selection)
            status["models"]["object"] = loaded
            return {"restart_required": True}

        client.control.side_effect = control
        client.request.return_value = np.zeros((20, 6), np.float32)
        config = SimpleNamespace(
            endpoint="/run/test.sock",
            model=SimpleNamespace(
                path=str(self.hef),
                plus_model_id="hailo-model-id",
                width=640,
                height=640,
                input_tensor="nhwc",
                input_dtype="int",
                input_pixel_format="rgb",
            ),
        )
        with (
            patch.object(module, "HailoClient", return_value=client),
            patch.object(module.time, "sleep"),
        ):
            detector = module.SharedHailoDetector(config)
            detector.detect_raw(np.zeros((1, 640, 640, 3), np.uint8))
            self.assertEqual(
                client.request.call_args.kwargs,
                {
                    "model_sha256": self.selection["sha256"],
                    "metadata_sha256": self.selection["metadata_sha256"],
                },
            )
            with self.assertRaises(ValueError):
                detector.detect_raw(np.zeros((1, 320, 320, 3), np.uint8))


@unittest.skipUnless(os.name == "posix", "Frigate detector discovery requires Linux")
class TestFrigatePlusConfig(unittest.TestCase):
    def test_standard_downloader_accepts_shared_hailo_and_preserves_metadata(self):
        from frigate.detectors.detector_config import ModelConfig

        with tempfile.TemporaryDirectory() as directory:
            info = {
                "supportedDetectors": ["hailo8l"],
                "width": 640,
                "height": 640,
                "inputShape": "nhwc",
                "pixelFormat": "rgb",
                "inputDataType": "int",
                "type": "yolo-generic",
                "labelMap": {"0": "person", "1": "package", "2": "face"},
            }
            api = Mock()
            api.get_model_download_url.return_value = "https://example.invalid/model"
            api.get_model_info.return_value = info
            with (
                patch("frigate.detectors.detector_config.MODEL_CACHE_DIR", directory),
                patch(
                    "frigate.detectors.detector_config.requests.get",
                    return_value=SimpleNamespace(content=b"HEF"),
                ),
                patch("frigate.detectors.detector_config.load_labels", return_value={}),
            ):
                model = ModelConfig(path="plus://test-hailo")
                model.check_and_load_plus_model(api, "hailo_shared")
                self.assertEqual(model.plus_model_id, "test-hailo")
                self.assertEqual((model.width, model.height), (640, 640))
                self.assertEqual(
                    model.merged_labelmap, {0: "person", 1: "package", 2: "face"}
                )
                self.assertEqual(Path(model.path).read_bytes(), b"HEF")
                second = ModelConfig(path="plus://test-hailo")
                second.check_and_load_plus_model(api, "hailo_shared")
                api.get_model_download_url.assert_called_once()
                api.get_model_info.assert_called_once()
                info["supportedDetectors"] = ["openvino"]
                Path(model.path + ".json").write_text(json.dumps(info))
                with self.assertRaises(ValueError):
                    ModelConfig(path="plus://test-hailo").check_and_load_plus_model(
                        api, "hailo_shared"
                    )


if __name__ == "__main__":
    unittest.main()
