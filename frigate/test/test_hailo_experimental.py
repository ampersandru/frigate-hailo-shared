"""CPU-only math and index-boundary tests, not hardware acceptance evidence."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from frigate.util.hailo_experimental import (
    clip_image_pixels,
    decode_lprnet,
    lpr_pixels,
    normalize_embedding,
)
from frigate.util.hailo_mps import validate_outputs
from frigate.util.hailo_search_index import HAILO_MODEL, ensure_search_space


class TestExperimentalMath(unittest.TestCase):
    def test_lpr_ctc_repeat_and_blank_rules(self):
        output = np.full((5, 19, 11), -20, np.float32)
        tokens = [1, 1, 10, 1, 2] + [10] * 14
        for step, token in enumerate(tokens):
            output[:, step, token] = 20
        text, scores = decode_lprnet(output)
        self.assertEqual(text, "112")
        self.assertEqual(len(scores), 3)
        self.assertTrue(all(value > 0.99 for value in scores))

    def test_pinned_hef_pooled_output_matches_source_height_mean(self):
        source = np.full((5, 19, 11), -20, np.float32)
        tokens = [1, 1, 10, 1, 2] + [10] * 14
        for step, token in enumerate(tokens):
            source[:, step, token] = 20
        pooled = source.mean(axis=0, keepdims=True)
        validate_outputs("lpr", {"lprnet/avgpool1": pooled.shape}, None)
        self.assertEqual(decode_lprnet(pooled), decode_lprnet(source))
        for shape in ((19, 1, 11), (1, 19, 10), (1, 20, 11)):
            with self.assertRaises(ValueError):
                validate_outputs("lpr", {"wrong": shape}, None)
            with self.assertRaises(ValueError):
                decode_lprnet(np.zeros(shape, np.float32))

    def test_clip_padding_preserves_cosine_geometry(self):
        rng = np.random.default_rng(12)
        a, b = rng.normal(size=(2, 512)).astype(np.float32)
        cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        padded_a, padded_b = normalize_embedding(a), normalize_embedding(b)
        self.assertEqual(padded_a.shape, (768,))
        self.assertTrue((padded_a[512:] == 0).all())
        self.assertAlmostEqual(
            float(np.dot(padded_a, padded_b)), float(cosine), places=6
        )
        with self.assertRaises(ValueError):
            normalize_embedding(np.zeros(512))

    def test_image_contracts_preserve_color_and_geometry(self):
        image = Image.new("RGB", (500, 200), (10, 20, 30))
        pixels = clip_image_pixels(image)
        self.assertEqual(pixels.shape, (224, 224, 3))
        np.testing.assert_array_equal(pixels[0, 0], [10, 20, 30])
        bgr = np.full((20, 80, 3), [30, 20, 10], np.uint8)
        # The models have different pixel contracts: CLIP RGB, LPRNet BGR.
        np.testing.assert_array_equal(lpr_pixels(bgr)[0, 0], [30, 20, 10])


class TestIndexBoundary(unittest.TestCase):
    def test_existing_vectors_require_explicit_reindex_before_hailo(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Mock()
            db.execute_sql.return_value.fetchone.return_value = [10]
            with self.assertRaisesRegex(ValueError, "reindex"):
                ensure_search_space(db, directory, HAILO_MODEL, False)
            db.drop_embeddings_tables.assert_not_called()
            ensure_search_space(db, directory, HAILO_MODEL, True)
            db.drop_embeddings_tables.assert_called_once()
            marker = Path(directory) / ".semantic-search-model.json"
            self.assertEqual(json.loads(marker.read_text())["model"], HAILO_MODEL)
            with self.assertRaises(ValueError):
                ensure_search_space(db, directory, "jinav1", False)

    def test_same_hailo_space_keeps_existing_vectors(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Mock()
            db.execute_sql.return_value.fetchone.return_value = [0]
            ensure_search_space(db, directory, HAILO_MODEL, False)
            ensure_search_space(db, directory, HAILO_MODEL, False)
            db.drop_embeddings_tables.assert_not_called()
