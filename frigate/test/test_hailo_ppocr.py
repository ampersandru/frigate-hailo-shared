"""Portable tests for optional alphanumeric recognition and RPC readiness."""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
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

    @unittest.skipUnless(
        shutil.which("curl"), "curl is required for transport regression"
    )
    def test_binary_protobuf_body_does_not_hide_grpc_trailer(self):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            status = 0

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/grpc")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Trailer", "grpc-status")
                self.end_headers()
                # A nonempty framed protobuf response with no text newline.
                body = b"\x00\x00\x00\x00\x06\x12\x04\x08\x04\x10\x15"
                self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n")
                self.wfile.write(f"0\r\ngrpc-status: {self.status}\r\n\r\n".encode())
                self.wfile.flush()
                self.close_connection = True

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        run = subprocess.run

        def use_local_http1(command, **kwargs):
            # Exercise curl's real body/trailer separation without a gRPC daemon.
            command = [
                "--http1.1" if value == "--http2-prior-knowledge" else value
                for value in command
            ]
            return run(command, **kwargs)

        try:
            address = f"127.0.0.1:{server.server_port}"
            with patch(
                "frigate.util.hailo_service.subprocess.run", side_effect=use_local_http1
            ):
                self.assertTrue(service_responsive(address))
                Handler.status = 12
                self.assertFalse(service_responsive(address))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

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
                command = run.call_args.args[0]
                self.assertIn("--dump-header", command)
                self.assertIn("--output", command)
                self.assertNotIn("--include", command)
                self.assertEqual(run.call_args.kwargs["input"], bytes(5))
                self.assertEqual(run.call_args.kwargs["timeout"], 3.5)
        with patch(
            "frigate.util.hailo_service.subprocess.run", side_effect=FileNotFoundError
        ):
            self.assertFalse(service_responsive("localhost:50051"))


if __name__ == "__main__":
    unittest.main()
