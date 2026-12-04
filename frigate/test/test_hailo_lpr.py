"""Hardware-free LPR contracts, geometry, CTC confidence and MPS dispatch."""

import itertools
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from frigate.test.test_hailo_mps import isolated_config_module
from frigate.util.hailo_lpr import (
    HailoLPRModels,
    decode_ctc,
    decode_plate,
    letterbox,
    load_characters,
    recognition_input,
    rectify,
    save_text_debug,
)
from frigate.util.hailo_mps import validate_outputs


def logits(tokens, classes=5):
    scores = np.full((1, 40, classes), -8, np.float32)
    scores[:, :, 0] = 8
    for step, token in enumerate(tokens):
        scores[0, step] = -8
        scores[0, step, token] = 8
    return scores


class TestHailoLPR(unittest.TestCase):
    def test_debug_saves_input_even_without_text_and_preserves_raw_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "attempt"
            image = np.full((50, 200, 3), [10, 20, 30], np.uint8)
            save_text_debug(prefix, image, details={"stage": "before_inference"})
            self.assertTrue(Path(str(prefix) + "_input.png").is_file())
            np.testing.assert_array_equal(
                np.load(str(prefix) + "_input.npy"), letterbox(image, 640)[0]
            )
            output = np.zeros((160, 640), np.float32)
            save_text_debug(
                prefix, image, output, {"valid_boxes": [], "mask_threshold": 0.6}
            )
            saved = json.loads(Path(str(prefix) + "_summary.json").read_text())
            self.assertEqual(saved["valid_boxes"], [])
            self.assertEqual(saved["probability_max"], 0)
            np.testing.assert_array_equal(
                np.load(str(prefix) + "_probability.npy"), output
            )

    def test_debug_write_failure_does_not_escape_into_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "file"
            parent.write_text("not a directory")
            with self.assertLogs("frigate.util.hailo_lpr", level="WARNING"):
                save_text_debug(parent / "attempt", np.zeros((10, 20, 3), np.uint8))

    @unittest.skipUnless(sys.platform == "linux", "Frigate imports require Linux")
    def test_import_entrypoints_in_fresh_processes(self):
        for module in (
            "frigate.config",
            "frigate.embeddings.onnx.lpr_embedding",
            "frigate.data_processing.common.license_plate.mixin",
            "frigate.data_processing.common.license_plate.model",
        ):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-c", f"import {module}"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_ctc_raw_previous_token_and_bounded_confidence(self):
        text, confidence = decode_ctc(
            logits([2, 2, 0, 2, 1, 2, 3, 4]), ["9", "A"], "logits"
        )
        self.assertEqual(text, "999A")
        self.assertEqual(len(confidence), 4)
        self.assertTrue(all(0.99 < value <= 1 for value in confidence))
        text, confidence = decode_ctc(logits([]), ["9", "A"], "logits")
        self.assertEqual((text, confidence), ("", []))

    def test_probabilities_not_softmaxed_twice_and_contract_rejected(self):
        scores = np.zeros((40, 5), np.float32)
        scores[:, 0] = 1
        scores[0] = [0.05, 0.05, 0.8, 0.05, 0.05]
        text, confidence = decode_ctc(scores, ["9", "A"], "probabilities")
        self.assertEqual(text, "9")
        self.assertAlmostEqual(confidence[0], 0.8)
        for invalid in (
            np.zeros((40, 9)),
            np.full((40, 5), np.nan),
            np.full((40, 5), -1),
        ):
            with self.assertRaises(ValueError):
                decode_ctc(invalid, ["9", "A"], "probabilities")

    def test_pixel_contracts_no_double_normalization(self):
        image = np.full((100, 400, 3), [11, 22, 33], np.uint8)
        canvas, resized = letterbox(image, 640)
        self.assertEqual(resized, (160, 640))
        np.testing.assert_array_equal(canvas[0, 0], [11, 22, 33])
        self.assertFalse(canvas[160:].any())
        recognition = recognition_input(image)
        self.assertEqual(recognition.shape, (48, 320, 3))
        np.testing.assert_array_equal(recognition[0, 192], [11, 22, 33])
        self.assertTrue((recognition[:, 193:] == 128).all())
        with self.assertRaises(ValueError):
            recognition_input(image.astype(np.float32))

    def test_dictionary_order_bytes_unicode_and_no_pickle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dict.npz"
            np.savez(path, dictionary=np.array([b"A", b"9"]))
            self.assertEqual(load_characters(str(path)), ["A", "9"])
            path = Path(directory) / "dict.txt"
            path.write_text("A\n9\n", encoding="utf-8")
            self.assertEqual(load_characters(str(path)), ["A", "9"])
            path.write_text("A\n\n9", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_characters(str(path))

    def test_rectification_shuffled_quads_and_non_square_content(self):
        image = np.zeros((140, 340, 3), np.uint8)
        image[30:100, 30:310] = [20, 100, 240]
        quad = np.array([[30, 30], [310, 30], [310, 100], [30, 100]], np.float32)
        for order in itertools.permutations(range(4)):
            crop = rectify(image, quad[list(order)])
            self.assertEqual(crop.shape[:2], (70, 280))
            self.assertGreater(float(crop[:, :, 2].mean()), 230)
        points = cv2.boxPoints(((170, 70), (200, 40), 18))
        self.assertGreater(rectify(image, points).shape[1], 190)
        with self.assertRaises(ValueError):
            rectify(image, np.array([[0, 0], [0, 0], [20, 20], [20, 20]]))

    def test_plate_dfl_decode_and_inverse_map(self):
        maps = {}
        for size in (32, 16, 8):
            maps[f"box{size}"] = np.zeros((size, size, 64), np.float32)
            maps[f"class{size}"] = np.full((size, size, 1), -20, np.float32)
        self.assertIsNone(decode_plate(maps, (128, 256), (100, 200, 3), 0.7))
        maps["class32"][8, 16, 0] = 20
        bins = np.full((4, 16), -20, np.float32)
        bins[:, 2] = 20
        maps["box32"][8, 16] = bins.reshape(-1)
        box = decode_plate(maps, (128, 256), (100, 200, 3), 0.7)
        self.assertTrue(85 < box[0] < box[2] < 120)
        self.assertTrue(35 < box[1] < box[3] < 70)

    def test_adapter_removes_padding_and_keeps_models_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            dictionary = Path(directory) / "dict.txt"
            dictionary.write_text("9\nA\n", encoding="utf-8")
            config = types.SimpleNamespace(
                character_dict=str(dictionary),
                recognition_output="logits",
                detection_model="text.hef",
                recognition_model="rec.hef",
                plate_model=None,
            )
            text, rec = Mock(), Mock()
            text.run.return_value = {"map": np.ones((640, 640, 1), np.float32)}
            rec.run.return_value = {"ctc": logits([2, 0, 2, 3])}
            with patch(
                "frigate.util.hailo_lpr.MPSModel", side_effect=[text, rec]
            ) as factory:
                models = HailoLPRModels(config)
                image = np.zeros((100, 400, 3), np.uint8)
                self.assertEqual(models.detect_text(image).shape, (160, 640))
                self.assertEqual(models.recognize([image, image])[0], ["99A", "99A"])
                self.assertEqual(factory.call_count, 2)
                models.close()
                models.close()
                rec.close.assert_called_once()
                text.close.assert_called_once()

    def test_partial_initialization_releases_text_model(self):
        with tempfile.TemporaryDirectory() as directory:
            dictionary = Path(directory) / "dict.txt"
            dictionary.write_text("A\n", encoding="utf-8")
            config = types.SimpleNamespace(
                character_dict=str(dictionary),
                recognition_output="logits",
                detection_model="text.hef",
                recognition_model="rec.hef",
                plate_model=None,
            )
            text = Mock()
            with (
                patch(
                    "frigate.util.hailo_lpr.MPSModel",
                    side_effect=[text, RuntimeError("allocation")],
                ),
                self.assertRaises(RuntimeError),
            ):
                HailoLPRModels(config)
            text.close.assert_called_once()

    def test_configuration_defaults_native_and_validates_hailo(self):
        config = isolated_config_module()
        self.assertIsNone(config.LicensePlateRecognitionConfig().hailo)
        self.assertEqual(
            config.LicensePlateRecognitionConfig(
                model_size="hailo"
            ).hailo.recognition_output,
            "logits",
        )
        with self.assertRaises(ValueError):
            config.LicensePlateRecognitionConfig(model_size="small", hailo={})
        with self.assertRaises(ValueError):
            config.HailoLPRConfig(character_dict="")
        validate_outputs("lpr_recognition", {"ctc": (1, 40, 18710)}, 18707)
        with self.assertRaises(ValueError):
            validate_outputs("lpr_recognition", {"ctc": (1, 18710, 40)}, 18707)
        with self.assertRaises(ValueError):
            validate_outputs("lpr_text", {"map": (1, 640, 640)}, None)

    @unittest.skipUnless(sys.platform == "linux", "Frigate integration requires Linux")
    def test_native_mixin_dispatches_to_hailo_and_auto_enables_service(self):
        from frigate.config.config import FrigateConfig
        from frigate.data_processing.common.license_plate.mixin import (
            LicensePlateProcessingMixin,
        )

        config = FrigateConfig.parse_object(
            {
                "mqtt": {"enabled": False},
                "cameras": {},
                "detectors": {"hailo": {"type": "hailo8l"}},
                "model": {"path": "/config/model_cache/test.hef"},
                "lpr": {"enabled": True, "model_size": "hailo"},
            }
        )
        self.assertTrue(config.detectors["hailo"].multi_process_service)
        processor = object.__new__(LicensePlateProcessingMixin)
        processor.model_runner = types.SimpleNamespace(hailo=Mock())
        processor.config = types.SimpleNamespace(
            cameras={
                "test": types.SimpleNamespace(lpr=types.SimpleNamespace(enhancement=0))
            }
        )
        processor.model_runner.hailo.recognize.return_value = (["AB99"], [[0.99] * 4])
        self.assertEqual(
            processor._recognize("test", [np.zeros((40, 160, 3), np.uint8)])[0],
            ["AB99"],
        )
        # Exercise native DB postprocessing, grouping, Hailo rectification,
        # recognition filtering, and result/area construction together.
        processor.config.lpr = config.lpr
        processor.lpr_config = config.lpr
        processor.min_size, processor.box_thresh, processor.mask_thresh = 8, 0.6, 0.6
        probability = np.zeros((160, 640), np.float32)
        probability[50:100, 150:500] = 0.99
        processor.model_runner.hailo.detect_text.return_value = probability
        texts, scores, areas = processor._process_license_plate(
            "test", "fixture", np.full((100, 400, 3), 128, np.uint8), 0
        )
        self.assertEqual(texts, ["AB99"])
        self.assertEqual(scores, [[0.99] * 4])
        self.assertGreater(areas[0], 0)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "frigate.data_processing.common.license_plate.mixin.CLIPS_DIR",
                directory,
            ),
        ):
            config.lpr.debug_save_plates = True
            processor.model_runner.hailo.detect_text.return_value = np.zeros(
                (160, 640), np.float32
            )
            for attempt in range(22):
                self.assertEqual(
                    processor._process_license_plate(
                        "test",
                        "fixture",
                        np.full((100, 400, 3), 128, np.uint8),
                        attempt,
                    ),
                    ([], [], []),
                )
            summaries = list(Path(directory).rglob("*_summary.json"))
            self.assertEqual(len(summaries), 20)
            result = json.loads(summaries[0].read_text())
            self.assertEqual(result["rejection_counts"]["contours"], 0)
            self.assertEqual(result["valid_boxes"], [])


if __name__ == "__main__":
    unittest.main()
