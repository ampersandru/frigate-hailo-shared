"""External MPS endpoint, startup and Whisper-adapter checks without a Hailo device."""

import ast
import importlib.util
import os
import subprocess
import sys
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
    def test_ready_script_imports_without_pythonpath_and_uses_tcp_address(self):
        root = Path(__file__).resolve().parents[2]
        script = root / "docker/hailo-mps/wait_service.py"
        probe = (
            "import runpy; from unittest.mock import patch; "
            "from pathlib import Path; "
            "p = patch('socket.create_connection'); c = p.start(); "
            f"runpy.run_path({str(script)!r}, run_name='__main__'); "
            "c.assert_called_once_with(('custom-service', 12345), timeout=1.0)"
        )
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-I", "-c", probe],
                cwd=directory,
                env={
                    **os.environ,
                    "PYTHONPATH": "",
                    "HAILORT_SERVICE_ADDRESS": "custom-service:12345",
                },
                capture_output=True,
                check=False,
                text=True,
                timeout=10,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        up = (
            root / "docker/hailo-mps/rootfs/etc/s6-overlay/s6-rc.d/hailort-ready/up"
        ).read_text()
        self.assertTrue(up.startswith("/command/with-contenv python3 "))

    def test_remote_temperature_sampling_skips_local_device_and_clears_cache(self):
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root / "frigate/util/services.py").read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "get_hailo_temps"
        )
        namespace = {"os": os, "_hailo_device_details": [{"stale": True}]}
        exec(  # noqa: S102 - isolate this repository function from optional GPU imports
            compile(
                ast.Module(body=[function], type_ignores=[]), "services.py", "exec"
            ),
            namespace,
        )
        with (
            patch.dict(os.environ, {"HAILO_MPS_EXTERNAL": "1"}),
            patch(
                "builtins.__import__",
                side_effect=AssertionError("must not import local device API"),
            ),
        ):
            self.assertEqual(namespace["get_hailo_temps"](), {})
        self.assertEqual(namespace["_hailo_device_details"], [])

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
            self.assertEqual(startup.load_address(config), "")
            self.assertEqual(
                startup.load_address(config),
                "",
            )
            config.write_text(
                "networking:\n  hailo_service_address: saved:2345\npassword: !secret unrelated\n"
            )
            self.assertEqual(
                startup.load_address(config),
                "saved:2345",
            )
            config.write_text(
                "networking:\n  hailo_service_address: 'http://invalid'\n"
            )
            with self.assertRaises(ValueError):
                startup.load_address(config)

    def test_unified_image_selects_bundled_or_external_before_native_load(self):
        startup = load_script(
            "unified_startup", "docker/hailo-external/launch_frigate.py"
        )
        environment = {
            "HAILORT_SERVICE_ADDRESS": "stale:50051",
            "HAILO_SERVICE_SHARED_MEMORY_OFF": "1",
            "HAILO_MPS_EXTERNAL": "1",
        }
        startup.configure_environment("", environment)
        self.assertEqual(environment["HAILO_MPS_MODE"], "bundled")
        self.assertEqual(environment["HAILO_MPS_EXTERNAL"], "0")
        self.assertNotIn("HAILORT_SERVICE_ADDRESS", environment)
        self.assertNotIn("HAILO_SERVICE_SHARED_MEMORY_OFF", environment)
        with self.assertRaisesRegex(ValueError, "restarting the container"):
            startup.configure_environment(
                "remote:50051", environment, process_restart=True
            )
        startup.configure_environment("remote:50051", environment)
        self.assertEqual(environment["HAILO_MPS_EXTERNAL"], "1")
        self.assertEqual(environment["HAILORT_SERVICE_ADDRESS"], "remote:50051")
        startup.configure_environment("other:50052", environment, process_restart=True)
        self.assertEqual(environment["HAILORT_SERVICE_ADDRESS"], "other:50052")
        with self.assertRaisesRegex(ValueError, "restarting the container"):
            startup.configure_environment("", environment, process_restart=True)

    def test_blank_config_overrides_stale_environment_and_alias_is_unified(self):
        startup = load_script(
            "unified_config", "docker/hailo-external/launch_frigate.py"
        )
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("networking:\n  hailo_service_address: ''\n")
            with patch.dict(
                os.environ,
                {"HAILORT_SERVICE_ADDRESS": "stale:50051", "HAILO_MPS_EXTERNAL": "1"},
            ):
                self.assertEqual(startup.load_address(config), "")
        root = Path(__file__).resolve().parents[2]
        dockerfile = (root / "docker/hailo-mps/Dockerfile").read_text()
        bundled = dockerfile.split("FROM mps-base AS frigate-mps")[1].split(
            "FROM frigate-mps AS external-frigate"
        )[0]
        alias = dockerfile.split("FROM frigate-mps AS external-frigate")[1].split(
            "FROM mps-base AS hailort-service"
        )[0]
        self.assertIn(
            'ENTRYPOINT ["python3", "/opt/frigate/docker/hailo-external/launch_frigate.py"]',
            bundled,
        )
        self.assertNotIn("ENV HAILO_MPS_EXTERNAL=1", alias)
        self.assertNotIn("ENTRYPOINT", alias)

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
