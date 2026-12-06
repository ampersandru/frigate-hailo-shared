"""Portable admission tests for source identity and calibration contracts."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from build_models import fetch_checked
from compile_model import file_digest, load_calibration


class BuildInputTests(unittest.TestCase):
    """Reject incompatible inputs before any compiler work or downloads."""

    def test_cached_source_is_rehashed(self):
        """A stale local file cannot bypass the source hash check."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source").write_bytes(b"changed weights")
            with self.assertRaisesRegex(ValueError, "Source hash mismatch"):
                fetch_checked(root, ("https://example.invalid/", "0" * 64, "source"))

    def test_calibration_rejects_normalized_or_transposed_arrays(self):
        """There is no silent layout conversion or double normalization."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calib.npy"
            for data in (
                np.zeros((1, 3, 112, 112), dtype=np.uint8),
                np.zeros((1, 112, 112, 3), dtype=np.float32),
                np.zeros((0, 112, 112, 3), dtype=np.uint8),
            ):
                np.save(path, data)
                with self.assertRaises(ValueError):
                    load_calibration(path, 112)

    def test_raw_calibration_preserves_channels_and_values(self):
        """Accepted arrays retain the byte contract used by inference."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calib.npy"
            data = np.full((2, 112, 112, 3), [1, 127, 255], dtype=np.uint8)
            np.save(path, data)
            np.testing.assert_array_equal(load_calibration(path, 112), data)
            self.assertEqual(
                file_digest(path), hashlib.sha256(path.read_bytes()).hexdigest()
            )


if __name__ == "__main__":
    unittest.main()
