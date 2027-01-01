"""Reject implausible SCRFD candidates before live or gallery alignment."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from frigate.data_processing.common.face.hailo import HailoFaceRecognizer
from frigate.util.hailo_face import (
    ARCFACE_TEMPLATE,
    scrfd_landmark_error,
    select_scrfd_face,
)

BROKEN = np.array(
    [(7.07, 8.98), (16.98, 9.59), (10.79, 15.78), (6.76, 6.50), (15.43, 21.05)],
    np.float32,
)


def row(points, size=112):
    return np.array([0, 0, size, size, 0.99, *points.flatten()], np.float32)


class TestHailoLandmarks(unittest.TestCase):
    def test_probe_writes_serializable_results_and_closes_client(self):
        from tools.hailo import test_face_landmarks as probe

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image, hef, output = (
                root / "face.png",
                root / "scrfd.hef",
                root / "out.json",
            )
            cv2.imwrite(str(image), np.zeros((112, 112, 3), np.uint8))
            hef.write_bytes(b"test-only mocked HEF")
            args = [
                "probe",
                "--hef",
                str(hef),
                "--service-address",
                "service:50051",
                "--images",
                str(image),
                "--output",
                str(output),
            ]
            with (
                patch.dict(os.environ),
                patch("sys.argv", args),
                patch.object(probe, "MPSModel") as model,
                patch.object(
                    probe.HailoFaceModels,
                    "detect",
                    return_value=np.array([row(ARCFACE_TEMPLATE)]),
                ),
            ):
                probe.main()
            result = json.loads(output.read_text())
            self.assertTrue(result["complete"])
            self.assertTrue(all(result["host_controls"].values()))
            self.assertTrue(result["fixtures"][0]["new_would_align"])
            model.return_value.close.assert_called_once()

    def test_template_survives_translation_scale_and_rotation(self):
        rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
        points = ARCFACE_TEMPLATE @ rotation.T * 0.4 + [20, 30]
        self.assertLess(scrfd_landmark_error(points), 0.01)

    def test_bad_candidates_are_rejected(self):
        for points in (BROKEN, np.zeros((5, 2)), np.full((5, 2), np.nan)):
            with self.subTest(points=points):
                self.assertIsNone(select_scrfd_face(np.array([row(points)])))
        self.assertIsNone(select_scrfd_face(np.empty((0, 15))))

    def test_smaller_valid_face_is_selected_before_larger_invalid_one(self):
        good = row(ARCFACE_TEMPLATE)
        faces = np.array([row(BROKEN, 300), good])
        np.testing.assert_array_equal(select_scrfd_face(faces), good)

    def test_production_detect_rejects_before_alignment(self):
        recognizer = HailoFaceRecognizer.__new__(HailoFaceRecognizer)
        recognizer.models = Mock()
        recognizer.diagnostics = Mock()
        recognizer.models.detect.return_value = np.array([row(BROKEN)])
        for source in ("live", "gallery"):
            self.assertIsNone(
                recognizer.detect(np.zeros((112, 112, 3), np.uint8), 0.5, source)
            )
        recognizer.models.embedding.assert_not_called()


if __name__ == "__main__":
    unittest.main()
