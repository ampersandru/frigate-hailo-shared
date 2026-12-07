"""Optional R50 downloads preserve the cache and never touch custom models."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from frigate.util.hailo_model_download import ensure_r50_model


class TestR50Download(unittest.TestCase):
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
