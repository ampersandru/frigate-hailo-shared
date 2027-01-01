"""Reject implausible SCRFD candidates before live or gallery alignment."""

import unittest
from unittest.mock import Mock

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
