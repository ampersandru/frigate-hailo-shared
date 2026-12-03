"""External MPS endpoint, startup and Whisper-adapter checks without a Hailo device."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from frigate.util.hailo_service import parse_service_address, service_reachable


def load_script(name: str, relative: str):
    """Import a build script without executing its command-line entry point."""
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, root / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestHailoService(unittest.TestCase):
    def test_address_contract(self):
        self.assertEqual(
            parse_service_address("hailort-service:50051"), ("hailort-service", 50051)
        )
        self.assertEqual(parse_service_address("[::1]:50051"), ("::1", 50051))
        for value in (
            "",
            "http://host:50051",
            "host",
            "host:0",
            "host:65536",
            " host:50051",
            "user:pass@host:50051",
            "host:50051/path",
            "unix:///tmp/hailort_uds.sock",
            "host:50051?q=a",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_service_address(value)

    def test_reachability_is_tcp_only(self):
        with patch("socket.create_connection") as connect:
            self.assertTrue(service_reachable("hailort-service:50051", 0.2))
            connect.assert_called_once_with(("hailort-service", 50051), timeout=0.2)
        with patch("socket.create_connection", side_effect=OSError):
            self.assertFalse(service_reachable("host:50051"))

    def test_startup_prefers_saved_setting_before_loading_native_library(self):
        startup = load_script(
            "external_startup", "docker/hailo-external/launch_frigate.py"
        )
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            self.assertEqual(startup.load_address(config, {}), "hailort-service:50051")
            self.assertEqual(
                startup.load_address(config, {"HAILORT_SERVICE_ADDRESS": "env:1234"}),
                "env:1234",
            )
            config.write_text(
                "networking:\n  hailo_service_address: saved:2345\npassword: !secret unrelated\n"
            )
            self.assertEqual(
                startup.load_address(config, {"HAILORT_SERVICE_ADDRESS": "env:1234"}),
                "saved:2345",
            )
            config.write_text(
                "networking:\n  hailo_service_address: 'http://invalid'\n"
            )
            with self.assertRaises(ValueError):
                startup.load_address(config, {})

    def test_pinned_whisper_adapter_is_explicit_mps_and_bounded(self):
        adapter = load_script(
            "whisper_adapter", "docker/hailo-external/whisper/patch_reference.py"
        )
        source = (
            'params.group_id = "SHARED"\n'
            "self.timeout_ms = 100_000_000\n"
            "self._thread.join(timeout=5)\n"
            "for i in range(free_start, seq_len - 1):"
        )
        result = adapter.patched(source)
        self.assertIn("params.multi_process_service = True", result)
        self.assertIn("self.timeout_ms = 10_000", result)
        self.assertIn("if not self._running:", result)
        with self.assertRaises(ValueError):
            adapter.patched("unrecognized source")

    def test_whisper_assets_are_two_h8_hefs_and_matching_decoder_arrays(self):
        fetch = load_script(
            "whisper_fetch", "docker/hailo-external/whisper/fetch_assets.py"
        )
        config = {
            "whisper_h8": {
                "models": {
                    "hailo8": {
                        "default": [
                            {
                                "name": "base-encoder",
                                "url": "https://example.test/encoder.hef",
                            },
                            {
                                "name": "base-decoder",
                                "url": "https://example.test/decoder.hef",
                            },
                        ]
                    }
                }
            },
            "npy": [
                {
                    "name": "token_embedding_weight_base.npy",
                    "url": "https://example.test/tokens.npy",
                },
                {
                    "name": "onnx_add_input_base.npy",
                    "url": "https://example.test/add.npy",
                },
            ],
        }
        entries = fetch.asset_entries(config, "base")
        self.assertEqual(len(entries), 4)
        self.assertEqual(sum(entry["name"].endswith(".hef") for entry in entries), 2)


if __name__ == "__main__":
    unittest.main()
