"""Portable tests for optional alphanumeric recognition and RPC readiness."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from frigate.test.test_hailo_mps import isolated_config_module
from frigate.util.hailo_experimental import decode_ppocr, ppocr_pixels
from frigate.util.hailo_isolation import IsolatedModel
from frigate.util.hailo_mps import validate_outputs
from frigate.util.hailo_service import service_responsive


class TestPPOCR(unittest.TestCase):
    def test_blank_repeat_and_alphanumeric_ctc(self):
        logits = np.full((1, 40, 38), -20, np.float32)
        logits[:, :, 0] = 20
        # 7, repeat 7, blank, A, blank, B, C, 1, 2, 3
        tokens = [9, 9, 1, 12, 0, 13, 14, 3, 4, 5]
        for step, token in enumerate(tokens):
            logits[0, step, :] = -20
            logits[0, step, token] = 20
        text, scores = decode_ppocr(logits)
        self.assertEqual(text, "7ABC123")
        self.assertEqual(len(scores), 7)
        self.assertTrue(all(score > 0.99 for score in scores))
        with self.assertRaises(ValueError):
            decode_ppocr(logits.transpose(0, 2, 1))
        with self.assertRaises(ValueError):
            decode_ppocr(np.full((1, 40, 38), np.nan))

    def test_full_and_us_band_preserve_bgr_and_padding(self):
        pixels = np.zeros((100, 100, 3), np.uint8)
        pixels[:, :, 0] = 42
        full = ppocr_pixels(pixels)
        self.assertEqual(full.shape, (48, 320, 3))
        self.assertEqual(full.dtype, np.uint8)
        np.testing.assert_array_equal(full[0, 0], [42, 0, 0])
        np.testing.assert_array_equal(full[:, 49:], 128)
        band = ppocr_pixels(pixels, "us_band")
        self.assertTrue((band[:, :83, 0] == 42).all())
        with self.assertRaises(ValueError):
            ppocr_pixels(pixels, "unknown")

    def test_model_contract_and_config_require_explicit_provenance(self):
        validate_outputs("lpr_ppocr", {"logits": (1, 40, 38)}, None)
        with self.assertRaises(ValueError):
            validate_outputs("lpr_ppocr", {"logits": (1, 40, 18385)}, None)
        config = isolated_config_module()
        with self.assertRaises(ValueError):
            config.LicensePlateRecognitionConfig(recognition_backend="hailo_ppocr")
        selection = config.LicensePlateRecognitionConfig(
            recognition_backend="hailo_ppocr",
            hailo_recognition_model="/config/test.hef",
            hailo_recognition_sha256="a" * 64,
        )
        self.assertEqual(selection.hailo_plate_profile, "full")

    def test_isolated_initialization_failure_leaves_no_child(self):
        # The child exits before importing the unavailable hardware SDK.
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                IsolatedModel(
                    str(Path(directory) / "missing.hef"), (48, 320, 3), "lpr_ppocr"
                )

    def test_disposable_sdk_child_runs_and_rejects_bad_input_without_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.hef").write_bytes(b"fake HEF")
            (root / "hailo_platform.py").write_text(
                "from pathlib import Path\n"
                "from frigate.test.test_hailo_mps import FakeSDK\n"
                "import frigate.util.hailo_diagnostics as metrics\n"
                f"metrics.METRICS_DIR = Path({str(root / 'metrics')!r})\n"
                "sdk = FakeSDK()\n"
                "VDevice, HEF = sdk.VDevice, sdk.HEF\n"
                "FormatType = sdk.FormatType\n"
                "HailoRTException = sdk.HailoRTException\n"
                "HailoSchedulingAlgorithm = sdk.HailoSchedulingAlgorithm\n"
            )
            with patch.object(sys, "path", [directory, *sys.path]):
                model = IsolatedModel(
                    str(root / "model.hef"), (112, 112, 3), "embedding"
                )
                try:
                    pixels = np.zeros((112, 112, 3), np.uint8)
                    self.assertTrue((model.run(pixels)["embedding"] == 1).all())
                    pid = model.process.pid
                    with self.assertRaises(ValueError):
                        model.run(np.zeros((3, 112, 112), np.uint8))
                    self.assertEqual(model.process.pid, pid)
                    self.assertTrue((model.run(pixels)["embedding"] == 2).all())
                    model.process.terminate()
                    model.process.join(timeout=3)
                    with self.assertRaises(RuntimeError):
                        model.run(pixels)
                    self.assertIsNone(model.process)
                    model.retry_at = 0
                    self.assertTrue((model.run(pixels)["embedding"] == 1).all())
                finally:
                    model.close()
                self.assertIsNone(model.process)

    def test_generation_change_discards_child_before_submit(self):
        with tempfile.TemporaryDirectory() as directory:
            epoch = Path(directory) / "generation"
            epoch.write_text("a" * 32)
            with patch.dict(
                os.environ, {"HAILO_MPS_GENERATION_FILE": str(epoch)}, clear=True
            ):
                with patch.object(IsolatedModel, "_start"):
                    model = IsolatedModel("unused.hef", (48, 320, 3), "lpr_ppocr")
                epoch.write_text("b" * 32)
                with self.assertRaisesRegex(RuntimeError, "generation changed"):
                    model.run(np.zeros((48, 320, 3), np.uint8))
                self.assertEqual(model.generation, "b" * 32)
                self.assertIsNone(model.process)
                epoch.unlink()
                with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
                    model.run(np.zeros((48, 320, 3), np.uint8))
                model.close()

    def test_vendor_rpc_requires_success_trailer_and_bounded_request(self):
        for output, returncode, expected in (
            (b"HTTP/2 200\r\n\r\ngrpc-status: 0\r\n", 0, True),
            (b"HTTP/2 200\r\n\r\ngrpc-status: 12\r\n", 0, False),
            (b"HTTP/2 200\r\n", 0, False),
            (b"grpc-status: 0\r\n", 1, False),
        ):
            response = subprocess.CompletedProcess([], returncode, output, b"")
            with patch(
                "frigate.util.hailo_service.subprocess.run", return_value=response
            ) as run:
                self.assertEqual(service_responsive("hailort-service:50051"), expected)
                self.assertEqual(run.call_args.kwargs["input"], bytes(5))
                self.assertEqual(run.call_args.kwargs["timeout"], 3.5)
        with patch(
            "frigate.util.hailo_service.subprocess.run", side_effect=FileNotFoundError
        ):
            self.assertFalse(service_responsive("localhost:50051"))


if __name__ == "__main__":
    unittest.main()
