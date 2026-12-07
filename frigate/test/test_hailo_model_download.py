"""Optional R50 downloads preserve the cache and never touch custom models."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from frigate.util.hailo_model_download import (
    ensure_bird_model,
    ensure_mobilefacenet_model,
    ensure_r50_model,
    ensure_scrfd_model,
)


class TestR50Download(unittest.TestCase):
    def test_mobilefacenet_selection_downloads_only_its_default_preset(self):
        with (
            patch.multiple(
                "frigate.util.hailo_model_download",
                MFN_PATH=str(self.path),
                MFN_SHA256=hashlib.sha256(self.payload).hexdigest(),
            ),
            patch(
                "frigate.util.hailo_model_download.urllib.request.urlopen",
                return_value=io.BytesIO(self.payload),
            ) as request,
        ):
            ensure_mobilefacenet_model(str(self.path), "arcface_r100")
            ensure_mobilefacenet_model(
                str(self.path.parent / "custom.hef"), "arcface_mobilefacenet"
            )
            request.assert_not_called()
            ensure_mobilefacenet_model(str(self.path), "arcface_mobilefacenet")
            ensure_mobilefacenet_model(str(self.path), "arcface_mobilefacenet")
            self.assertEqual(request.call_count, 1)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "arcface_r50.hef"
        self.payload = b"test HEF bytes"
        self.patches = patch.multiple(
            "frigate.util.hailo_model_download",
            R50_PATH=str(self.path),
            R50_SHA256=hashlib.sha256(self.payload).hexdigest(),
        )
        self.patches.start()
        self.addCleanup(self.patches.stop)

    def test_verified_download_is_cached_and_reused_offline(self):
        with patch(
            "frigate.util.hailo_model_download.urllib.request.urlopen",
            return_value=io.BytesIO(self.payload),
        ) as request:
            ensure_r50_model(str(self.path), "arcface_r50")
            ensure_r50_model(str(self.path), "arcface_r50")
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(request.call_count, 1)
        self.assertFalse(list(self.path.parent.glob("*.part")))

    def test_scrfd_preset_downloads_and_reuses_cache_without_touching_custom_paths(
        self,
    ):
        with (
            patch.multiple(
                "frigate.util.hailo_model_download",
                SCRFD_PATH=str(self.path),
                SCRFD_SHA256=hashlib.sha256(self.payload).hexdigest(),
            ),
            patch(
                "frigate.util.hailo_model_download.urllib.request.urlopen",
                return_value=io.BytesIO(self.payload),
            ) as request,
        ):
            ensure_scrfd_model(str(self.path))
            ensure_scrfd_model(str(self.path))
            ensure_scrfd_model(str(self.path.parent / "custom.hef"))
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(request.call_count, 1)

    def test_wrong_download_is_not_installed(self):
        with (
            patch(
                "frigate.util.hailo_model_download.urllib.request.urlopen",
                return_value=io.BytesIO(b"bad response"),
            ),
            self.assertRaisesRegex(ValueError, "hash mismatch"),
        ):
            ensure_r50_model(str(self.path), "arcface_r50")
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.path.parent.glob("*.part")))

    def test_corrupt_cache_is_not_silently_overwritten(self):
        self.path.write_bytes(b"other model")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            ensure_r50_model(str(self.path), "arcface_r50")
        self.assertEqual(self.path.read_bytes(), b"other model")

    def test_custom_and_legacy_models_never_download(self):
        with patch(
            "frigate.util.hailo_model_download.urllib.request.urlopen"
        ) as request:
            ensure_r50_model(str(self.path), "arcface_r100")
            ensure_r50_model(str(self.path.parent / "custom.hef"), "arcface_r50")
        request.assert_not_called()

    def test_network_failure_cleans_partial_download(self):
        with (
            patch(
                "frigate.util.hailo_model_download.urllib.request.urlopen",
                side_effect=TimeoutError("download timed out"),
            ),
            self.assertRaises(TimeoutError),
        ):
            ensure_r50_model(str(self.path), "arcface_r50")
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.path.parent.glob("*.part")))


class TestBirdDownload(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.model = root / "bird.hef"
        self.labels = root / "birdmap.txt"
        self.payload = b"bird model"
        self.label_bytes = b"bird species\nbackground\n"
        patches = patch.multiple(
            "frigate.util.hailo_model_download",
            BIRD_PATH=str(self.model),
            BIRD_LABEL_PATH=str(self.labels),
            BIRD_SHA256=hashlib.sha256(self.payload).hexdigest(),
            BIRD_LABEL_SHA256=hashlib.sha256(self.label_bytes).hexdigest(),
        )
        patches.start()
        self.addCleanup(patches.stop)

    def test_model_and_exact_labels_download_once(self):
        with patch(
            "frigate.util.hailo_model_download.urllib.request.urlopen",
            side_effect=[io.BytesIO(self.payload), io.BytesIO(self.label_bytes)],
        ) as request:
            ensure_bird_model(str(self.model), str(self.labels), "logits")
            ensure_bird_model(str(self.model), str(self.labels), "logits")
        self.assertEqual(request.call_count, 2)
        self.assertEqual(self.labels.read_bytes(), self.label_bytes)

    def test_custom_paths_do_not_download_and_wrong_semantics_are_rejected(self):
        with patch(
            "frigate.util.hailo_model_download.urllib.request.urlopen"
        ) as request:
            ensure_bird_model("/custom/bird.hef", str(self.labels), "logits")
            ensure_bird_model(str(self.model), "/custom/labels.txt", "logits")
            with self.assertRaisesRegex(ValueError, "requires output_kind"):
                ensure_bird_model(str(self.model), str(self.labels), "probabilities")
        request.assert_not_called()

    def test_label_download_failure_retries_without_redownloading_model(self):
        with (
            patch(
                "frigate.util.hailo_model_download.urllib.request.urlopen",
                side_effect=[io.BytesIO(self.payload), TimeoutError("network")],
            ),
            self.assertRaises(TimeoutError),
        ):
            ensure_bird_model(str(self.model), str(self.labels), "logits")
        self.assertTrue(self.model.exists())
        self.assertFalse(self.labels.exists())
        with patch(
            "frigate.util.hailo_model_download.urllib.request.urlopen",
            return_value=io.BytesIO(self.label_bytes),
        ) as request:
            ensure_bird_model(str(self.model), str(self.labels), "logits")
        self.assertEqual(request.call_count, 1)
