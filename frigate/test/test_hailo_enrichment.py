"""Tensor and classifier adapters do not silently use native inference."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from frigate.hailo_shared_worker import Engine
from frigate.util.hailo_enrichment import (
    HailoClassifierInterpreter,
    HailoTensorRunner,
)
from frigate.util.hailo_model import tensor_contract, validate_tensor_spec


class TestHailoEnrichment(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            endpoint="/run/test.sock",
            model="bird_species",
            sha256="a" * 64,
            input_layout="nhwc",
            output_axes=None,
            output_shape=None,
        )
        self.row = {
            "loaded": True,
            "kind": "tensor",
            "sha256": self.config.sha256,
            "input_shape": [224, 224, 3],
            "input_dtype": "uint8",
            "labels": ["American Robin", "background"],
            "output_kind": "probabilities",
            "contract_sha256": "b" * 64,
        }
        self.client = Mock()
        self.client.control.return_value = {
            "online": True,
            "models": {"bird_species": self.row},
        }
        self.client.request.return_value = np.array([0.9, 0.1], np.float32)
        self.patcher = patch(
            "frigate.util.hailo_enrichment.HailoClient", return_value=self.client
        )
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_classifier_retains_rgb_and_uses_pinned_device_contract(self):
        classifier = HailoClassifierInterpreter(self.config)
        pixels = np.zeros((1, 224, 224, 3), np.uint8)
        pixels[..., 0] = 255
        classifier.set_tensor(0, pixels)
        classifier.invoke()
        np.testing.assert_allclose(classifier.get_tensor(0), [[0.9, 0.1]])
        sent = self.client.request.call_args
        self.assertEqual(sent.args[0], "tensor")
        np.testing.assert_array_equal(sent.args[1][0, 0], [255, 0, 0])
        self.assertEqual(sent.kwargs["model_sha256"], self.config.sha256)
        self.assertEqual(sent.kwargs["contract_sha256"], self.row["contract_sha256"])

    def test_logits_softmax_is_stable(self):
        self.row["output_kind"] = "logits"
        self.client.request.return_value = np.array([10000, 9999], np.float32)
        classifier = HailoClassifierInterpreter(self.config)
        classifier.set_tensor(0, np.zeros((1, 224, 224, 3), np.uint8))
        classifier.invoke()
        np.testing.assert_allclose(classifier.get_tensor(0).sum(), 1)
        self.assertGreater(classifier.get_tensor(0)[0, 0], 0.7)

    def test_invalid_probabilities_and_wrong_class_count_are_not_published(self):
        classifier = HailoClassifierInterpreter(self.config)
        classifier.set_tensor(0, np.zeros((1, 224, 224, 3), np.uint8))
        for scores in ([0, 0], [-1, 2], [float("nan"), 1], [1, 2, 3]):
            self.client.request.return_value = np.asarray(scores, np.float32)
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                classifier.invoke()

    def test_shape_dtype_and_model_hash_fail_explicitly(self):
        runner = HailoTensorRunner(self.config)
        for batch in (
            np.zeros((1, 112, 112, 3), np.uint8),
            np.zeros((1, 224, 224, 3), np.float32),
        ):
            with self.assertRaises(ValueError):
                runner.run({"x": batch})
        self.client.request.assert_not_called()
        self.row["sha256"] = "wrong"
        with self.assertRaises(ValueError):
            HailoTensorRunner(self.config)

    def test_worker_checks_model_and_contract_before_submission(self):
        spec = {
            "kind": "tensor",
            "sha256": "a" * 64,
            "path": "/models/bird.hef",
            "input_shape": [224, 224, 3],
            "input_dtype": "uint8",
            "labels": ["American Robin", "background"],
            "output_kind": "logits",
        }
        validate_tensor_spec("dogs", spec)
        engine = Engine.__new__(Engine)
        engine.manifest = {"dogs": spec}
        engine.infer = Mock(return_value=np.array([1, 2], np.float32))
        options = {
            "model": "dogs",
            "model_sha256": spec["sha256"],
            "contract_sha256": tensor_contract(spec),
        }
        image = np.zeros((224, 224, 3), np.uint8)
        engine.dispatch("tensor", image, options)
        spec["labels"].reverse()
        with self.assertRaises(ValueError):
            engine.dispatch("tensor", image, options)
        self.assertEqual(engine.infer.call_count, 1)
        with self.assertRaises(ValueError):
            validate_tensor_spec("../bad", spec)
        spec["input_dtype"] = "float16"
        with self.assertRaises(ValueError):
            validate_tensor_spec("dogs", spec)


@unittest.skipUnless(os.name == "posix", "Full Frigate processors require Linux")
class TestHailoEnrichmentWiring(unittest.TestCase):
    def test_bird_opt_in_does_not_initialize_native_interpreter(self):
        from frigate.data_processing.real_time import bird

        config = SimpleNamespace(
            classification=SimpleNamespace(
                bird=SimpleNamespace(hailo=object(), background_index=None)
            )
        )
        interpreter = Mock(labels=["crow", "sparrow"])
        with (
            patch.object(bird, "HailoClassifierInterpreter", return_value=interpreter),
            patch.object(bird, "Interpreter") as native,
        ):
            processor = bird.BirdRealTimeProcessor(config, Mock(), Mock())
            self.assertIs(processor.interpreter, interpreter)
            self.assertEqual(processor.labelmap, {0: "crow", 1: "sparrow"})
            native.assert_not_called()


if __name__ == "__main__":
    unittest.main()
