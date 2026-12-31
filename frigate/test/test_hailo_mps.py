"""Hardware-free contracts for service-backed Hailo model ownership and recovery."""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from frigate.util.hailo_mps import MPSModel, validate_outputs, vdevice_params


class FakeStream:
    def __init__(self, shape):
        self.shape = shape
        self.format = None

    def set_format_type(self, value):
        self.format = value


class FakeSDK:
    HailoSchedulingAlgorithm = types.SimpleNamespace(ROUND_ROBIN="round-robin")
    FormatType = types.SimpleNamespace(
        UINT8="uint8", UINT16="uint16", FLOAT32="float32"
    )
    HailoRTException = RuntimeError

    def __init__(self):
        self.events = []
        self.parameters = []
        self.configurations = 0
        self.submissions = 0
        self.fail = False
        self.nan = False
        self.completion_error = None
        self.shape = (112, 112, 3)
        self.input_format = "uint8"
        self.output_shapes = {"embedding": (1, 1, 512)}
        self.output_type = "float32"
        self.scale, self.zero = 0.25, 3.0
        sdk = self

        class Device:
            @staticmethod
            def create_params():
                return types.SimpleNamespace(multi_process_service=False, group_id=None)

            def __init__(self, params):
                sdk.parameters.append(params)

            def __enter__(self):
                sdk.events.append("device-open")
                return self

            def __exit__(self, *args):
                sdk.events.append("device-close")

            def create_infer_model(self, path):
                return InferModel()

        class InferModel:
            def __init__(self):
                self.inputs = FakeStream(sdk.shape)
                self.outputs = {
                    name: FakeStream(shape) for name, shape in sdk.output_shapes.items()
                }

            def input(self):
                return self.inputs

            def output(self, name):
                return self.outputs[name]

            def set_batch_size(self, size):
                assert size == 1

            def configure(self):
                sdk.configurations += 1
                assert self.inputs.format == sdk.input_format
                assert all(
                    output.format in ("float32", sdk.output_type)
                    for output in self.outputs.values()
                )
                return Configured()

        class Configured:
            def __enter__(self):
                sdk.events.append("configured-open")
                return self

            def __exit__(self, *args):
                sdk.events.append("configured-close")

            def create_bindings(self, output_buffers):
                self.buffers = output_buffers
                self.input_buffer = None
                return types.SimpleNamespace(
                    input=lambda: types.SimpleNamespace(
                        set_buffer=lambda value: setattr(self, "input_buffer", value)
                    ),
                    output=lambda name: types.SimpleNamespace(
                        get_buffer=lambda: self.buffers[name]
                    ),
                )

            def run(self, bindings, timeout):
                sdk.submissions += 1
                if sdk.fail:
                    sdk.fail = False
                    raise RuntimeError("service disconnected")
                for buffer in self.buffers.values():
                    buffer.fill(np.nan if sdk.nan else sdk.submissions)

            def run_async(self, bindings, callback):
                self.run(bindings, 5000)
                callback(
                    completion_info=types.SimpleNamespace(
                        exception=sdk.completion_error
                    )
                )
                return types.SimpleNamespace(wait=lambda timeout: None)

        self.VDevice = Device
        self.HEF = lambda path: types.SimpleNamespace(
            get_output_vstream_infos=lambda: [
                types.SimpleNamespace(
                    name=name,
                    shape=shape,
                    format=types.SimpleNamespace(type=sdk.output_type),
                    quant_info=types.SimpleNamespace(
                        qp_scale=sdk.scale, qp_zp=sdk.zero
                    ),
                )
                for name, shape in sdk.output_shapes.items()
            ]
        )


class TestHailoMPS(unittest.TestCase):
    def test_float_text_inputs_are_not_reinterpreted_as_pixel_bytes(self):
        self.sdk.shape = (1, 77, 512)
        self.sdk.input_format = "float32"
        self.sdk.output_shapes = {"text": (1, 77, 512)}
        model = MPSModel(
            str(self.path), self.sdk.shape, "semantic_text", input_dtype="float32"
        )
        try:
            model.run(np.zeros(self.sdk.shape, np.float32))
            before = self.sdk.submissions
            with self.assertRaises(ValueError):
                model.run(np.zeros(self.sdk.shape, np.uint8))
            with self.assertRaises(ValueError):
                model.run(np.full(self.sdk.shape, np.nan, np.float32))
            self.assertEqual(self.sdk.submissions, before)
        finally:
            model.close()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.metrics = patch(
            "frigate.util.hailo_diagnostics.METRICS_DIR",
            Path(self.directory.name) / "metrics",
        )
        self.metrics.start()
        self.path = Path(self.directory.name) / "model.hef"
        self.path.write_bytes(b"test fixture, not an actual model")
        self.sdk = FakeSDK()
        self.modules = patch.dict(sys.modules, {"hailo_platform": self.sdk})
        self.modules.start()

    def tearDown(self):
        self.metrics.stop()
        self.modules.stop()
        self.directory.cleanup()

    def model(self):
        return MPSModel(str(self.path), self.sdk.shape, "embedding")

    def test_failed_completion_is_never_read_as_valid_output(self):
        model = self.model()
        # Finite, shape-correct buffers are not sufficient evidence of success.
        self.sdk.completion_error = RuntimeError("stream aborted")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            model.run(np.zeros(self.sdk.shape, np.uint8))
        self.assertEqual(model.diagnostics.completed, 0)
        self.assertEqual(model.diagnostics.errors, 1)
        self.assertIsNone(model.stack)
        model.close()

    def test_missing_completion_is_rejected_even_when_wait_returns(self):
        model = self.model()
        model.configured.run_async = lambda bindings, callback: types.SimpleNamespace(
            wait=lambda timeout: None
        )
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            model.run(np.zeros(self.sdk.shape, np.uint8))
        self.assertEqual(model.diagnostics.completed, 0)
        self.assertEqual(model.diagnostics.errors, 1)
        model.close()

    def test_native_uint16_is_dequantized_once(self):
        self.sdk.output_type = "uint16"
        model = MPSModel(
            str(self.path), self.sdk.shape, "embedding", native_outputs=True
        )
        result = model.run(np.zeros(self.sdk.shape, np.uint8))["embedding"]
        np.testing.assert_array_equal(result, np.full((1, 1, 512), -0.5, np.float32))
        model.close()

    def test_invalid_quantization_rejected_before_configuration(self):
        self.sdk.output_type = "uint8"
        self.sdk.scale = float("nan")
        with self.assertRaises(ValueError):
            MPSModel(str(self.path), self.sdk.shape, "embedding", native_outputs=True)
        self.assertEqual(self.sdk.configurations, 0)
        self.assertEqual(self.sdk.events[-1], "device-close")

    def test_queue_deadline_does_not_submit_or_poison_model(self):
        model = self.model()
        model.queue_timeout = 0.01
        model.lock.acquire()
        try:
            with self.assertRaises(TimeoutError):
                model.run(np.zeros(self.sdk.shape, np.uint8))
        finally:
            model.lock.release()
        self.assertEqual(self.sdk.submissions, 0)
        model.run(np.zeros(self.sdk.shape, np.uint8))
        model.close()

    def test_admission_queue_is_bounded(self):
        model = self.model()
        model.admission.acquire()
        model.admission.acquire()
        with self.assertRaises(TimeoutError):
            model.run(np.zeros(self.sdk.shape, np.uint8))
        model.admission.release()
        model.admission.release()
        model.close()

    def test_worker_failure_skips_stale_native_cleanup(self):
        model = MPSModel(str(self.path), self.sdk.shape, "embedding", _worker=True)
        self.sdk.fail = True
        with self.assertRaises(RuntimeError):
            model.run(np.zeros(self.sdk.shape, np.uint8))
        self.assertNotIn("configured-close", self.sdk.events)
        # The actual SDK child calls os._exit; only the fake SDK is closed here.
        model.close()

    def test_service_parameters_and_native_opt_out(self):
        enabled = vdevice_params(self.sdk, True)
        self.assertTrue(enabled.multi_process_service)
        self.assertEqual(enabled.group_id, "SHARED")
        disabled = vdevice_params(self.sdk, False)
        self.assertFalse(disabled.multi_process_service)
        self.assertIsNone(disabled.group_id)

    def test_configuration_is_persistent_and_buffers_are_copied(self):
        model = self.model()
        pixels = np.zeros(self.sdk.shape, np.uint8)
        first = model.run(pixels)["embedding"]
        second = model.run(pixels)["embedding"]
        self.assertEqual(self.sdk.configurations, 1)
        self.assertTrue((first == 1).all())
        self.assertTrue((second == 2).all())
        model.close()
        model.close()
        self.assertEqual(self.sdk.events[-2:], ["configured-close", "device-close"])
        self.assertEqual(self.sdk.events.count("device-close"), 1)

    def test_bad_inputs_never_reach_native_streams(self):
        model = self.model()
        with self.assertRaises(ValueError):
            model.run(np.zeros((3, 112, 112), np.uint8))
        with self.assertRaises(ValueError):
            model.run(np.zeros(self.sdk.shape, np.float32))
        self.assertEqual(self.sdk.submissions, 0)
        model.run(np.zeros(self.sdk.shape, np.uint8))
        self.assertEqual(self.sdk.submissions, 1)
        model.close()

    def test_partial_initialization_releases_device(self):
        self.sdk.output_shapes = {"wrong": (12,)}
        with self.assertRaises(ValueError):
            self.model()
        self.assertEqual(self.sdk.events, ["device-open", "device-close"])
        self.assertEqual(self.sdk.configurations, 0)

    def test_service_failure_reconnects_without_replaying_failed_request(self):
        model = self.model()
        self.sdk.fail = True
        with patch("frigate.util.hailo_mps.time.monotonic", return_value=10):
            with self.assertRaises(RuntimeError):
                model.run(np.zeros(self.sdk.shape, np.uint8))
            with self.assertRaises(RuntimeError):
                model.run(np.zeros(self.sdk.shape, np.uint8))
        self.assertEqual(self.sdk.submissions, 1)
        with patch("frigate.util.hailo_mps.time.monotonic", return_value=16):
            model.run(np.zeros(self.sdk.shape, np.uint8))
        self.assertEqual(self.sdk.configurations, 2)
        self.assertEqual(self.sdk.submissions, 2)
        model.close()

    def test_output_validation_does_not_poison_stream(self):
        model = self.model()
        self.sdk.nan = True
        with self.assertRaises(ValueError):
            model.run(np.zeros(self.sdk.shape, np.uint8))
        self.sdk.nan = False
        model.run(np.zeros(self.sdk.shape, np.uint8))
        self.assertEqual(self.sdk.configurations, 1)
        model.close()

    def test_inherited_native_handles_are_not_used_or_released(self):
        model = self.model()
        with patch("frigate.util.hailo_mps.os.getpid", return_value=os.getpid() + 1):
            with self.assertRaises(RuntimeError):
                model.run(np.zeros(self.sdk.shape, np.uint8))
            model.close()
        self.assertNotIn("device-close", self.sdk.events)
        model.close()

    def test_scrfd_and_bird_require_matching_output_contracts(self):
        maps = {
            f"{size}-{channels}": (size, size, channels)
            for size in (80, 40, 20)
            for channels in (8, 2, 20)
        }
        validate_outputs("scrfd", maps, None)
        with self.assertRaises(ValueError):
            validate_outputs("scrfd", {"nms": (40080,)}, None)
        with self.assertRaises(ValueError):
            validate_outputs("bird", {"classes": (965,)}, 1000)


def isolated_config_module():
    """Load the portable config models without importing Linux video dependencies."""
    directory = Path(__file__).resolve().parents[1] / "config"
    package = types.ModuleType("hailo_config_fixture")
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        "hailo_config_fixture.classification", directory / "classification.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestHailoMPSConfig(unittest.TestCase):
    def test_experimental_models_are_optional_builtin_choices(self):
        config = isolated_config_module()
        self.assertEqual(
            config.LicensePlateRecognitionConfig().recognition_backend, "paddleocr"
        )
        self.assertEqual(
            config.LicensePlateRecognitionConfig(
                recognition_backend="hailo_lprnet"
            ).recognition_backend,
            "hailo_lprnet",
        )
        semantic = config.SemanticSearchConfig(model="hailo_clip_vit_b32")
        self.assertEqual(
            semantic.model, config.SemanticSearchModelEnum.hailo_clip_vit_b32
        )

    def test_encoder_presets_keep_legacy_paths_and_custom_overrides(self):
        config = isolated_config_module()
        legacy = config.HailoFaceConfig()
        self.assertEqual(legacy.recognition_model_type, "arcface_r100")
        self.assertTrue(legacy.recognition_model.endswith("arcface-dfc331.hef"))
        r50 = config.HailoFaceConfig(recognition_model_type="arcface_r50")
        self.assertTrue(r50.recognition_model.endswith("arcface_r50.hef"))
        mobile = config.HailoFaceConfig(recognition_model_type="arcface_mobilefacenet")
        self.assertTrue(mobile.recognition_model.endswith("arcface_mobilefacenet.hef"))
        custom = config.HailoFaceConfig(
            recognition_model_type="arcface_r50", recognition_model="/custom/r50.hef"
        )
        self.assertEqual(custom.recognition_model, "/custom/r50.hef")
        with self.assertRaises(ValueError):
            config.HailoFaceConfig(recognition_model_type="unrecognized")
        with self.assertRaises(ValueError):
            config.HailoFaceConfig(recognition_model="")

    def test_native_defaults_and_explicit_hailo_selection(self):
        config = isolated_config_module()
        native = config.FaceRecognitionConfig()
        self.assertEqual(native.model_size, "small")
        self.assertIsNone(native.hailo)
        hailo = config.FaceRecognitionConfig(model_size="hailo")
        self.assertTrue(hailo.hailo.detection_model.endswith(".hef"))
        with self.assertRaises(ValueError):
            config.FaceRecognitionConfig(model_size="large", hailo={})
        self.assertIsNone(config.BirdClassificationConfig(enabled=True).hailo)
        for size in ("small", "large", "hailo"):
            face = config.FaceRecognitionConfig(model_size=size)
            self.assertEqual(face.detection_threshold, 0.7)
            self.assertEqual(face.min_area, 750)

    @unittest.skipUnless(sys.platform == "linux", "Full Frigate config requires Linux")
    def test_full_config_enables_service_only_for_enabled_hailo_models(self):
        from frigate.config.config import FrigateConfig

        for face, bird, expected in (
            ({"enabled": False, "model_size": "hailo"}, {}, False),
            ({"enabled": True, "model_size": "hailo"}, {}, True),
            ({}, {"enabled": True, "hailo": {}}, True),
            ({"enabled": True, "model_size": "small"}, {"enabled": True}, False),
        ):
            with self.subTest(face=face, bird=bird):
                config = FrigateConfig.parse_object(
                    {
                        "mqtt": {"enabled": False},
                        "cameras": {},
                        "models": [
                            {
                                "devices": ["hailo"],
                                "path": "/config/model_cache/test.hef",
                            }
                        ],
                        "face_recognition": face,
                        "classification": {"bird": bird},
                    }
                )
                self.assertEqual(config.models[0].hailo.multi_process_service, expected)


class TestUnifiedServiceConfig(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Full Frigate config requires Linux")
    def test_unified_bundled_image_enables_mps_for_object_only(self):
        from frigate.config.config import FrigateConfig

        with patch.dict(
            os.environ, {"HAILO_MPS_MODE": "bundled", "HAILO_MPS_EXTERNAL": "0"}
        ):
            config = FrigateConfig.parse_object(
                {
                    "mqtt": {"enabled": False},
                    "cameras": {},
                    "models": [
                        {"devices": ["hailo"], "path": "/config/model_cache/test.hef"}
                    ],
                }
            )
        self.assertTrue(config.models[0].hailo.multi_process_service)


class TestHailoBirdAdapter(unittest.TestCase):
    def test_output_semantics_and_no_stale_results(self):
        from frigate.util.hailo_models import HailoBirdInterpreter

        with tempfile.TemporaryDirectory() as directory:
            labels = Path(directory) / "labels.txt"
            labels.write_text("Species (Robin)\nbackground\n", encoding="utf-8")
            config = types.SimpleNamespace(
                labelmap=str(labels), model="bird.hef", output_kind="logits"
            )
            with patch("frigate.util.hailo_models.MPSModel") as model:
                model.return_value.run.return_value = {
                    "scores": np.array([2.0, 0.0], np.float32)
                }
                interpreter = HailoBirdInterpreter(config)
                self.assertEqual(interpreter.labels, ["Robin", "background"])
                pixels = np.zeros((1, 224, 224, 3), np.uint8)
                interpreter.set_tensor(0, pixels)
                interpreter.invoke()
                self.assertAlmostEqual(
                    float(interpreter.get_tensor(0)[0, 0]), 0.880797, places=5
                )
                interpreter.output_kind = "probabilities"
                model.return_value.run.return_value = {
                    "scores": np.array([0.8, 0.2], np.float32)
                }
                interpreter.invoke()
                self.assertAlmostEqual(float(interpreter.get_tensor(0)[0, 0]), 0.8)
                interpreter.set_tensor(0, pixels)
                with self.assertRaises(ValueError):
                    interpreter.get_tensor(0)
                model.return_value.run.return_value = {
                    "scores": np.array([-0.1, 1.1], np.float32)
                }
                with self.assertRaises(ValueError):
                    interpreter.invoke()
                interpreter.close()
                model.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
