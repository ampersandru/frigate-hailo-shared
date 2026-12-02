"""Hardware-independent tests for shared Hailo transport and face geometry."""

import contextlib
import hashlib
import importlib.util
import json
import socket
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from frigate.hailo_shared_worker import DeviceInferenceError, Engine, Handler, Model
from frigate.util.hailo_face import (
    ARCFACE_TEMPLATE,
    align_scrfd,
    decode_scrfd,
    nms_to_frigate,
    prepare_scrfd,
    restore_scrfd,
    validate_image,
)
from frigate.util.hailo_model import file_sha256
from frigate.util.hailo_shared import (
    MAX_MESSAGE,
    decode_array,
    encode_array,
    receive_message,
    send_message,
)
from frigate.util.hailo_telemetry import read_device_telemetry


def feature_maps():
    """Create empty pinned-model SCRFD outputs."""
    return [
        np.zeros((size, size, channels), np.float32)
        for size in (80, 40, 20)
        for channels in (8, 2, 20)
    ]


@contextlib.contextmanager
def sockets():
    """Close both ends of a local socket pair."""
    left, right = socket.socketpair()
    with left, right:
        yield left, right


class TestFaceGeometry(unittest.TestCase):
    def test_scrfd_preserves_aspect_color_and_constant_padding(self):
        image = np.zeros((100, 80, 3), np.uint8)
        image[..., 0] = 255
        tensor, shape = prepare_scrfd(image, 320)
        self.assertEqual(shape, (320, 256))
        self.assertEqual(tensor.shape, (640, 640, 3))
        np.testing.assert_array_equal(tensor[0, 0], [0, 0, 255])
        self.assertFalse(tensor[320:].any())
        self.assertFalse(tensor[:, 256:].any())

    def test_restore_scrfd_coordinates_and_padding_rejection(self):
        face = np.array(
            [[32, 64, 160, 256, 0.9, 64, 96, 128, 96, 96, 160, 64, 224, 128, 224]],
            np.float32,
        )
        result = restore_scrfd(face, (100, 80, 3), (320, 256))
        np.testing.assert_allclose(result[0, :4], [10, 20, 50, 80])
        np.testing.assert_allclose(result[0, 5:7], [20, 30])
        face[:, :4] = [400, 400, 500, 500]
        self.assertEqual(restore_scrfd(face, (100, 80, 3), (320, 256)).shape, (0, 15))

    def test_second_anchor_is_not_a_second_class(self):
        maps = feature_maps()
        maps[1][10, 12, 1] = 0.95
        maps[0][10, 12, 4:] = [1, 2, 3, 4]
        maps[2][10, 12, 10:] = np.arange(10)
        faces = decode_scrfd(maps[::-1], 0.7)
        self.assertEqual(faces.shape, (1, 15))
        np.testing.assert_allclose(faces[0, :4], [88, 64, 120, 112])
        np.testing.assert_allclose(faces[0, 5:7], [96, 88])

    def test_empty_maps_and_invalid_contract(self):
        self.assertEqual(decode_scrfd(feature_maps(), 0.7).shape, (0, 15))
        with self.assertRaises(ValueError):
            decode_scrfd(feature_maps()[:-1], 0.7)

    def test_alignment_identity_and_scaled_translation(self):
        image = np.random.default_rng(7).integers(0, 255, (112, 112, 3), dtype=np.uint8)
        np.testing.assert_array_equal(align_scrfd(image, ARCFACE_TEMPLATE), image)
        larger = np.zeros((240, 240, 3), np.uint8)
        larger[20:132, 30:142] = image
        np.testing.assert_array_equal(
            align_scrfd(larger, ARCFACE_TEMPLATE + [30, 20]), image
        )
        with self.assertRaises(ValueError):
            align_scrfd(image, np.zeros((5, 2)))

    def test_nms_conversion_is_sorted_and_padded(self):
        result = nms_to_frigate(
            [
                np.array([[0.1, 0.2, 0.3, 0.4, 0.5]]),
                np.array([[0.2, 0.3, 0.4, 0.5, 0.9]]),
            ]
        )
        self.assertEqual(result.shape, (20, 6))
        self.assertEqual(result[0, 0], 1)
        np.testing.assert_allclose(result[0, 2:], [0.2, 0.3, 0.4, 0.5])
        self.assertFalse(result[2:].any())

    def test_reject_invalid_image_before_runtime(self):
        for image in (
            np.zeros((0, 10, 3), np.uint8),
            np.zeros((10, 10, 3), np.float32),
        ):
            with self.assertRaises(ValueError):
                validate_image(image)


class TestTransport(unittest.TestCase):
    def test_numeric_roundtrip_and_reject_pickle(self):
        array = np.arange(30, dtype=np.float32).reshape(5, 6)
        np.testing.assert_array_equal(decode_array(encode_array(array)), array)
        with self.assertRaises(ValueError):
            encode_array(np.array([object()]))
        with self.assertRaises(ValueError):
            decode_array(b"not a numpy file")

    def test_framing_and_oversize(self):
        with sockets() as (left, right):
            send_message(left, b"test")
            self.assertEqual(receive_message(right), b"test")
            left.sendall(struct.pack("!I", MAX_MESSAGE + 1))
            with self.assertRaises(ValueError):
                receive_message(right)

    def test_handler_success_and_failure(self):
        engine = Mock()
        engine.failed = threading.Event()
        engine.restart_requested = threading.Event()
        engine.dispatch.return_value = np.ones((512,), np.float32)
        server = Mock(engine=engine)
        for malformed in (False, True):
            with sockets() as (client, worker):
                thread = threading.Thread(target=Handler, args=(worker, None, server))
                thread.start()
                send_message(client, json.dumps({"operation": "embedding"}).encode())
                send_message(
                    client,
                    b"bad array"
                    if malformed
                    else encode_array(np.zeros((112, 112, 3), np.uint8)),
                )
                status = json.loads(receive_message(client))
                self.assertEqual(status["ok"], not malformed)
                if not malformed:
                    self.assertEqual(
                        decode_array(receive_message(client)).shape, (512,)
                    )
                thread.join(2)
                self.assertFalse(thread.is_alive())

    def test_status_control_does_not_require_array_payload(self):
        engine = Mock()
        engine.failed = threading.Event()
        engine.restart_requested = threading.Event()
        engine.status.return_value = {
            "online": True,
            "devices": [{"temperature": 62.5}],
        }
        with sockets() as (client, worker):
            client.settimeout(2)
            thread = threading.Thread(
                target=Handler, args=(worker, None, Mock(engine=engine))
            )
            thread.start()
            send_message(client, b'{"operation":"status"}')
            result = json.loads(receive_message(client))
            self.assertTrue(result["ok"])
            self.assertEqual(result["result"]["devices"][0]["temperature"], 62.5)
            engine.dispatch.assert_not_called()
            thread.join(2)
            self.assertFalse(thread.is_alive())


class TestHailoControls(unittest.TestCase):
    def test_model_setting_persists_without_unloading_live_models(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = Engine.__new__(Engine)
            engine.face_models_enabled = True
            engine.state_path = Path(directory) / "models-state.json"
            engine.control_lock = threading.Lock()
            engine.restart_requested = threading.Event()
            self.assertFalse(engine.configure_face(True)["restart_required"])
            self.assertFalse(engine.state_path.exists())
            self.assertTrue(engine.configure_face(False)["restart_required"])
            self.assertTrue(engine.face_models_enabled)
            self.assertEqual(
                json.loads(engine.state_path.read_text()),
                {"face_models_enabled": False},
            )
            self.assertTrue(engine.restart_requested.is_set())
            with self.assertRaises(RuntimeError):
                engine.configure_face(True)

    def test_model_setting_rejects_non_booleans(self):
        engine = Engine.__new__(Engine)
        for enabled in (0, 1, "false", None):
            with self.assertRaises(ValueError):
                engine.configure_face(enabled)

    def test_chip_telemetry_and_unsupported_sensor_are_separate(self):
        device = Mock()
        device.device_id = "03:00.0"
        device.control.identify.return_value = SimpleNamespace(
            board_name="Hailo-8",
            firmware_version="4.21.0",
            device_architecture="HAILO8",
        )
        device.control.get_chip_temperature.return_value = SimpleNamespace(
            ts0_temperature=62.4, ts1_temperature=63.1
        )
        device.control.power_measurement.return_value = 2.1
        package = SimpleNamespace(
            DvmTypes=SimpleNamespace(VDD_CORE=1),
            PowerMeasurementTypes=SimpleNamespace(POWER=2),
        )
        with patch.dict(sys.modules, {"hailo_platform": package}):
            row = read_device_telemetry([device])[0]
            self.assertEqual(row["temperature"], 62.4)
            self.assertEqual(row["temperature_ts1"], 63.1)
            self.assertEqual(row["core_power_w"], 2.1)
            device.control.power_measurement.assert_called_with(1, 2)
            device.control.power_measurement.side_effect = RuntimeError("unsupported")
            row = read_device_telemetry([device])[0]
            self.assertEqual(row["temperature"], 62.4)
            self.assertNotIn("core_power_w", row)
            self.assertIn("core_power", row["errors"])


class TestFaceConfiguration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Load the real lightweight schema without Linux detector discovery."""
        package = ModuleType("_hailo_face_config_test")
        package.__path__ = [str(Path(__file__).parents[1] / "config")]
        spec = importlib.util.spec_from_file_location(
            package.__name__ + ".classification",
            Path(package.__path__[0]) / "classification.py",
        )
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {package.__name__: package, spec.name: module}):
            spec.loader.exec_module(module)
        cls.config_type = module.FaceRecognitionConfig
        cls.schema_module = module

    def test_existing_configuration_does_not_enable_hailo(self):
        self.assertIsNone(self.config_type(enabled=True, model_size="small").hailo)

    def test_hailo_requires_explicit_opt_in_and_forbids_unknown_options(self):
        from pydantic import ValidationError

        config = self.config_type(hailo={"endpoint": "/run/test.sock"})
        self.assertEqual(config.hailo.endpoint, "/run/test.sock")
        with self.assertRaises(ValidationError):
            self.config_type(hailo={"unexpected": True})

    def test_face_model_choice_and_v5_migration(self):
        self.assertEqual(
            self.config_type(model_size="hailo").hailo.endpoint,
            "/run/hailo-shared/worker.sock",
        )
        self.assertEqual(
            self.config_type(
                model_size="small", hailo={"endpoint": "/run/v5.sock"}
            ).model_size,
            "hailo",
        )
        self.assertIsNone(self.config_type(model_size="large", hailo=None).hailo)

    def test_native_lpr_and_custom_classification_reject_hailo_options(self):
        from pydantic import ValidationError

        for schema in (
            self.schema_module.LicensePlateRecognitionConfig,
            self.schema_module.CustomClassificationConfig,
        ):
            with (
                self.subTest(schema=schema.__name__),
                self.assertRaises(ValidationError),
            ):
                schema(hailo={"model": "removed"})

    def test_bird_hailo_is_opt_in_and_only_accepts_nhwc(self):
        from pydantic import ValidationError

        schema = self.schema_module.BirdClassificationConfig
        self.assertIsNone(schema(enabled=True).hailo)
        config = schema(hailo={"sha256": "a" * 64})
        self.assertEqual(config.hailo.model, "bird_species")
        with self.assertRaises(ValidationError):
            schema(hailo={"sha256": "a" * 64, "input_layout": "nchw"})


class TestRuntimeBoundaries(unittest.TestCase):
    def test_three_models_share_device_and_close_before_release(self):
        events = []
        object_size, class_count = 320, 80
        object_nms = True

        class Stream:
            def __init__(self, shape):
                self.shape = shape
                self.quant_infos = [SimpleNamespace(qp_zp=128, qp_scale=0.1)]
                self.is_nms = object_nms
                self.format = SimpleNamespace(order=3)

            def set_format_type(self, value):
                self.format_type = value

        class BindingStream:
            def set_buffer(self, value):
                self.buffer = value

            def get_buffer(self):
                # Match HailoRT 4.21's scalar indexing of packed NMS output.
                # A synthetic pre-decoded result hid the original batch-axis bug.
                result = []
                offset = 0
                for _ in range(class_count):
                    count = int(self.buffer[offset])
                    offset += 1
                    result.append(
                        self.buffer[offset : offset + count * 5].reshape(count, 5)
                    )
                    offset += count * 5
                return result

        class Bindings:
            def __init__(self, names):
                self.inp = BindingStream()
                self.out = {name: BindingStream() for name in names}

            def input(self):
                return self.inp

            def output(self, name):
                return self.out[name]

        class Configured:
            def __init__(self, infer):
                self.infer = infer

            def __enter__(self):
                return self

            def __exit__(self, *_):
                events.append("close-" + self.infer.kind)

            def create_bindings(self):
                return Bindings(self.infer.output_names)

            def run(self, bindings, timeout):
                self.last_timeout = timeout
                for output in bindings[0].out.values():
                    if self.infer.kind == "object":
                        output.buffer.fill(0)
                        output.buffer.reshape(-1)[:6] = [1, 0.1, 0.2, 0.3, 0.4, 0.9]
                    else:
                        output.buffer.fill(130)

        class Infer:
            def __init__(self, kind):
                self.kind = kind
                sizes = {
                    "object": object_size,
                    "scrfd": 640,
                    "embedding": 112,
                    "bird": 224,
                }
                self.inp = Stream((sizes[kind], sizes[kind], 3))
                self.input_names = ["input"]
                if kind == "scrfd":
                    self.out = {
                        str(i): Stream(value.shape)
                        for i, value in enumerate(feature_maps())
                    }
                else:
                    self.out = {
                        "output": Stream(
                            (class_count * 501,)
                            if kind == "object"
                            else (3,)
                            if kind in ("bird",)
                            else (512,)
                        )
                    }
                    if kind in ("bird",):
                        self.out["output"].is_nms = False
                self.output_names = list(self.out)

            def input(self):
                return self.inp

            def output(self, name):
                return self.out[name]

            def set_batch_size(self, batch):
                self.batch = batch

            def configure(self):
                return Configured(self)

        device = Mock()
        device.create_infer_model.side_effect = lambda path: Infer(
            Path(path).stem
            if Path(path).stem
            in (
                "object",
                "scrfd",
                "embedding",
                "bird",
            )
            else "object"
        )
        device.release.side_effect = lambda: events.append("release")
        factory = Mock(return_value=device)
        factory.create_params.return_value = SimpleNamespace()
        package = SimpleNamespace(
            VDevice=factory,
            HailoSchedulingAlgorithm=SimpleNamespace(ROUND_ROBIN=1),
            FormatType=SimpleNamespace(UINT8=1, FLOAT32=2),
            FormatOrder=SimpleNamespace(HAILO_NMS=3, HAILO_NMS_BY_CLASS=4),
        )
        with tempfile.TemporaryDirectory() as directory:
            manifest = {}
            for kind in ("object", "scrfd", "embedding"):
                path = Path(directory, kind + ".hef")
                path.write_bytes(kind.encode())
                manifest[kind] = {
                    "path": str(path),
                    "sha256": hashlib.sha256(kind.encode()).hexdigest(),
                }
            with patch.dict(sys.modules, {"hailo_platform": package}):
                engine = Engine(manifest)
                self.assertEqual(factory.call_count, 1)
                self.assertEqual(device.create_infer_model.call_count, 3)
                embedding = engine.dispatch(
                    "embedding", np.zeros((112, 112, 3), np.uint8), {}
                )
                self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1, places=5)
                result = engine.dispatch(
                    "object", np.zeros((320, 320, 3), np.uint8), {}
                )
                self.assertEqual(result.shape, (20, 6))
                self.assertEqual(
                    engine.models["object"].outputs["output"].shape, (40080,)
                )
                np.testing.assert_allclose(result[0], [0, 0.9, 0.1, 0.2, 0.3, 0.4])
                self.assertFalse(result[1:].any())
                model = engine.models["embedding"]
                with (
                    patch.object(
                        model.configured,
                        "run",
                        side_effect=RuntimeError("stream aborted"),
                    ),
                    self.assertRaises(DeviceInferenceError),
                    patch("frigate.hailo_shared_worker.logger"),
                ):
                    engine.infer("embedding", np.zeros((112, 112, 3), np.uint8))
                self.assertTrue(engine.failed.is_set())
                engine.close()
                engine.close()
                self.assertEqual(
                    events,
                    ["close-embedding", "close-scrfd", "close-object", "release"],
                )
                object_only = Engine(manifest, face_models_enabled=False)
                self.assertEqual(set(object_only.models), {"object"})
                status = object_only.status()
                self.assertTrue(status["models"]["object"]["loaded"])
                self.assertFalse(status["models"]["embedding"]["loaded"])
                with self.assertRaises(RuntimeError):
                    object_only.infer("embedding", np.zeros((112, 112, 3), np.uint8))
                object_only.close()
                # An official-style Plus artifact uses its own input size and
                # class count, while the other models share the same VDevice.
                object_size, class_count = 640, 3
                plus_path = Path(directory, "plus-test")
                plus_path.write_bytes(b"plus HEF")
                info_path = Path(directory, "plus-test.json")
                info_path.write_text(
                    json.dumps(
                        {
                            "supportedDetectors": ["hailo8l"],
                            "width": 640,
                            "height": 640,
                            "inputShape": "nhwc",
                            "pixelFormat": "rgb",
                            "inputDataType": "int",
                            "labelMap": {"0": "person", "1": "face", "2": "package"},
                        }
                    )
                )
                selection = {
                    "plus_id": "plus-test",
                    "sha256": file_sha256(plus_path),
                    "metadata_sha256": file_sha256(info_path),
                }
                plus_engine = Engine(
                    manifest, object_selection=selection, cache_dir=Path(directory)
                )
                self.assertEqual(
                    set(plus_engine.models), {"object", "scrfd", "embedding"}
                )
                self.assertEqual(
                    plus_engine.status()["models"]["object"]["plus_id"], "plus-test"
                )
                self.assertEqual(
                    plus_engine.models["object"].outputs["output"].shape, (1503,)
                )
                result = plus_engine.dispatch(
                    "object",
                    np.zeros((640, 640, 3), np.uint8),
                    {
                        "model_sha256": selection["sha256"],
                        "metadata_sha256": selection["metadata_sha256"],
                    },
                )
                np.testing.assert_allclose(result[0], [0, 0.9, 0.1, 0.2, 0.3, 0.4])
                plus_engine.close()
                for name, shape, dtype in (("bird", [224, 224, 3], "uint8"),):
                    path = Path(directory, name + ".hef")
                    path.write_bytes(name.encode())
                    manifest[name] = {
                        "path": str(path),
                        "sha256": file_sha256(path),
                        "kind": "tensor",
                        "input_shape": shape,
                        "input_dtype": dtype,
                        "labels": ["bird-a", "bird-b", "background"],
                        "output_kind": "logits",
                    }
                extra_engine = Engine(manifest)
                for name, dtype in (("bird", np.uint8),):
                    spec = manifest[name]
                    row = extra_engine.status()["models"][name]
                    self.assertTrue(row["loaded"])
                    output = extra_engine.dispatch(
                        "tensor",
                        np.zeros(spec["input_shape"], dtype),
                        {
                            "model": name,
                            "model_sha256": spec["sha256"],
                            "contract_sha256": row["contract_sha256"],
                        },
                    )
                    self.assertEqual(output.dtype, np.float32)
                    self.assertEqual(output.shape, (3,))
                self.assertEqual(len(extra_engine.models), 4)
                extra_engine.close()
                object_nms = False
                with self.assertRaisesRegex(ValueError, "NMS-by-class"):
                    Engine(manifest)

    def test_invalid_model_input_does_not_touch_buffers_or_device(self):
        model = Model.__new__(Model)
        model.shape = (112, 112, 3)
        model.configured = Mock()
        with self.assertRaises(ValueError):
            model.run(np.zeros((10, 10, 3), np.uint8))
        model.configured.run.assert_not_called()

    def test_runtime_failure_poisoning_and_admission_errors(self):
        engine = Engine.__new__(Engine)
        engine.failed = threading.Event()
        engine.models = {"embedding": Mock()}
        engine.models["embedding"].run.side_effect = RuntimeError("queue full")
        with self.assertRaises(RuntimeError):
            engine.infer("embedding", np.zeros(1))
        self.assertFalse(engine.failed.is_set())

        engine.models["embedding"].run.side_effect = DeviceInferenceError()
        with (
            self.assertRaises(DeviceInferenceError),
            patch("frigate.hailo_shared_worker.logger"),
        ):
            engine.infer("embedding", np.zeros(1))
        self.assertTrue(engine.failed.is_set())

    def test_output_decode_error_does_not_poison_inference_streams(self):
        engine = Engine.__new__(Engine)
        engine.failed = threading.Event()
        engine.models = {"object": Mock()}
        engine.models["object"].run.side_effect = TypeError("bad NMS buffer layout")
        with self.assertRaises(TypeError), patch("frigate.hailo_shared_worker.logger"):
            engine.infer("object", np.zeros((320, 320, 3), np.uint8))
        self.assertFalse(engine.failed.is_set())

    def test_face_coordinates_restore_to_original_image(self):
        engine = Engine.__new__(Engine)
        engine.infer = Mock(return_value=feature_maps())
        maps = engine.infer.return_value
        maps[1][10, 20, 0] = 0.9
        maps[0][10, 20, :4] = 2
        image = np.zeros((320, 1280, 3), np.uint8)
        image[..., 0] = 255
        face = engine.dispatch("face", image, {"threshold": 0.7})
        np.testing.assert_allclose(face[0, :4], [288, 128, 352, 192])
        tensor = engine.infer.call_args.args[1]
        self.assertEqual(tensor.shape, (640, 640, 3))
        np.testing.assert_array_equal(tensor[0, 0], [0, 0, 255])
        self.assertFalse(tensor[160:].any())

    def test_face_retry_is_bounded_and_restores_its_own_scale(self):
        engine = Engine.__new__(Engine)
        second = feature_maps()
        second[1][10, 10, 0] = 0.9
        second[0][10, 10, :4] = 2
        engine.infer = Mock(side_effect=[feature_maps(), second])
        face = engine.dispatch(
            "face", np.zeros((100, 80, 3), np.uint8), {"threshold": 0.5}
        )
        np.testing.assert_allclose(face[0, :4], [20, 20, 30, 30])
        self.assertEqual(engine.infer.call_count, 2)
        engine.infer = Mock(side_effect=[feature_maps(), feature_maps()])
        self.assertEqual(
            engine.dispatch("face", np.zeros((100, 80, 3), np.uint8), {}).shape, (0, 15)
        )
        self.assertEqual(engine.infer.call_count, 2)


if __name__ == "__main__":
    unittest.main()
