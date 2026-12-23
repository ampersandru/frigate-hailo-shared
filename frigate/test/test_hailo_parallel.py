"""Portable service-dashboard and isolated request-pipeline regression checks."""

import ast
import importlib.util
import json
import logging
import queue
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDashboard(unittest.TestCase):
    def test_recovery_history_is_separate_bounded_and_whitelisted(self):
        sample = dict(
            self.sample(),
            kind="recovery",
            recent_calls=[],
            details={
                "state": "cooldown",
                "starts": 2,
                "model_kind": "bird",
                "retry_at": 123,
                "recent_failures": [
                    {"reason": "session_failed", "timestamp": 100, "secret": "excluded"}
                ],
                "secret": "excluded",
            },
        )
        self.state.ingest(sample)
        snapshot = self.state.snapshot()
        self.assertEqual(snapshot["clients"], [])
        self.assertEqual(snapshot["recoveries"][0]["details"]["state"], "cooldown")
        self.assertNotIn("secret", str(snapshot))
        sample["details"]["recent_failures"] *= 11
        with self.assertRaises(ValueError):
            self.state.ingest(sample)

    def test_client_average_is_validated_and_column_is_between_completed_and_errors(
        self,
    ):
        sample = self.sample()
        sample["average_call_ms"] = 15.25
        self.state.ingest(sample)
        self.assertEqual(self.state.snapshot()["clients"][0]["average_call_ms"], 15.25)
        for invalid in (float("nan"), float("inf"), -1, "15"):
            with self.assertRaises(ValueError):
                self.state.ingest(dict(sample, average_call_ms=invalid))
        self.state.ingest(dict(sample, completed=0, average_call_ms=None))
        self.assertIsNone(self.state.snapshot()["clients"][0]["average_call_ms"])
        self.state.ingest(self.sample())
        self.assertIsNone(self.state.snapshot()["clients"][0]["average_call_ms"])
        html = (ROOT / "docker/hailo-external/dashboard/index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "<th>Completed</th><th>Average call duration</th><th>Errors</th>", html
        )

    def test_plus_identifier_is_not_exposed_in_clients_or_recent_calls(self):
        for name in ("a" * 32, "b" * 32 + ".hef", "plus://" + "c" * 32):
            self.state.ingest(dict(self.sample(), model=name))
            snapshot = self.state.snapshot()
            self.assertEqual(snapshot["clients"][0]["model"], "Frigate+ Object Model")
            self.assertEqual(
                snapshot["recent_calls"][0]["model"], "Frigate+ Object Model"
            )
        self.state.ingest(dict(self.sample(), model="YOLOv9m Hailo-8"))
        self.assertEqual(
            self.state.snapshot()["clients"][0]["model"], "YOLOv9m Hailo-8"
        )

    def setUp(self):
        self.module = load(
            "dashboard_server", "docker/hailo-external/dashboard/server.py"
        )
        self.state = self.module.State()
        self.token = "private-test-token-123456"
        self.server = self.module.make_server(self.state, self.token, ("127.0.0.1", 0))
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self.thread.join, 5)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def sample(self, client="one"):
        return {
            "client_id": client,
            "service": "frigate",
            "kind": "object",
            "model": "model.hef",
            "completed": 2,
            "errors": 0,
            "pid": 123,
            "loaded": True,
            "recent_calls": [
                {"timestamp": time.time(), "duration_ms": 12.5, "success": True}
            ],
            "secret": "must not persist",
        }

    def request(self, path, body=None, token=None):
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": "Bearer " + (token or self.token)},
        )
        return urllib.request.urlopen(req, timeout=3)

    def test_generation_api_is_authenticated_and_changes_with_service_instance(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("/api/generation", token="wrong")
        self.assertEqual(error.exception.code, 401)
        error.exception.close()
        with self.request("/api/generation") as response:
            generation = json.load(response)["generation"]
        self.assertEqual(len(generation), 32)
        self.assertNotEqual(generation, self.module.State().generation)

    def test_api_auth_snapshot_and_static_ui(self):
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.request("/api/status", token="wrong")
        self.assertEqual(error.exception.code, 401)
        error.exception.close()
        with self.request("/api/clients", self.sample()) as result:
            self.assertEqual(result.status, 200)
        with self.request("/api/status") as result:
            payload = json.load(result)
        self.assertEqual(payload["recent_calls"][0]["duration_ms"], 12.5)
        self.assertNotIn("secret", json.dumps(payload))
        for path in ("/", "/app.js", "/graphs.js", "/style.css"):
            with self.request(path) as result:
                self.assertEqual(result.status, 200)
                self.assertIn(
                    "frame-ancestors 'none'", result.headers["Content-Security-Policy"]
                )

    def test_explicit_unauthenticated_mode_and_token_precedence(self):
        server = self.module.make_server(
            self.state, "", ("127.0.0.1", 0), allow_unauthenticated=True
        )
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urllib.request.urlopen(url + "/api/auth", timeout=3) as response:
                self.assertFalse(json.load(response)["authentication_required"])
            payload = self.sample()
            payload["recent_calls"][0].update(
                async_mode=True,
                batch_limit=4,
                in_flight_at_submit=3,
                actual_batch_size=4,
            )
            request = urllib.request.Request(
                url + "/api/clients", data=json.dumps(payload).encode()
            )
            with urllib.request.urlopen(request, timeout=3) as response:
                self.assertEqual(response.status, 200)
            with urllib.request.urlopen(url + "/api/status", timeout=3) as response:
                call = json.load(response)["recent_calls"][0]
            self.assertEqual(call["batch_limit"], 4)
            self.assertEqual(call["in_flight_at_submit"], 3)
            self.assertIsNone(call["actual_batch_size"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(5)
        with self.request("/api/auth") as response:
            self.assertTrue(json.load(response)["authentication_required"])

    def test_missing_token_disables_dashboard_without_stopping_native_service(self):
        supervisor = load("service_supervisor", "docker/hailo-external/run_service.py")
        with (
            patch.dict("sys.modules", {"dashboard.server": self.module}),
            patch.dict(
                "os.environ",
                {
                    "HAILO_DASHBOARD_ENABLED": "1",
                    "HAILO_DASHBOARD_TOKEN": "",
                    "HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED": "0",
                    "HAILORT_SERVICE_ADDRESS": "0.0.0.0:50051",
                },
            ),
            patch("os.execv", side_effect=SystemExit("native service")) as execute,
        ):
            with self.assertRaisesRegex(SystemExit, "native service"):
                supervisor.main()
        self.assertEqual(
            execute.call_args.args[0], "/opt/hailort-mps/bin/hailort_service"
        )

    def test_snapshots_bounded_validated_and_stale(self):
        for i in range(140):
            self.state.ingest(self.sample(str(i)))
        self.assertEqual(len(self.state.clients), 128)
        self.state.clients["139"]["received_at"] -= 11
        self.assertTrue(self.state.snapshot()["clients"][-1]["stale"])
        for bad in (float("nan"), float("inf"), -1):
            data = self.sample()
            data["recent_calls"][0]["duration_ms"] = bad
            with self.assertRaises(ValueError):
                self.state.ingest(data)
        with self.assertRaises(ValueError):
            self.module.make_server(self.state, "short", ("127.0.0.1", 0))

    def test_publisher_disabled_and_backpressure_never_block(self):
        from frigate.util import hailo_telemetry

        with patch.dict("os.environ", {"HAILO_TELEMETRY_URL": ""}):
            hailo_telemetry.publish(self.sample())
        with patch.dict(
            "os.environ",
            {"HAILO_TELEMETRY_URL": self.url, "HAILO_DASHBOARD_TOKEN": self.token},
        ):
            hailo_telemetry.publish(self.sample())
            deadline = time.monotonic() + 3
            while not self.state.clients and time.monotonic() < deadline:
                time.sleep(0.02)
        self.assertIn("one", self.state.clients)


class TestIsolatedPipeline(unittest.TestCase):
    """Exercise actual pipeline code without importing Linux-only Frigate modules."""

    def setUp(self):
        self.fake = load("fake_pipeline_sdk", "frigate/test/fake_hailo_platform.py")
        tree = ast.parse((ROOT / "frigate/detectors/plugins/hailo8l.py").read_text())
        names = {"HailoPipeline", "read_output", "to_detections"}
        nodes = [
            n
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
        ]
        namespace = {
            "queue": queue,
            "np": np,
            "time": time,
            "partial": partial,
            "logger": logging.getLogger(__name__),
            "HailoAsyncInference": object,
            "ASYNC_WAIT_S": 0.05,
            "ASYNC_SEND_LIMIT_S": 1,
        }
        exec(  # noqa: S102 - execute only selected repository AST nodes
            compile(ast.Module(body=nodes, type_ignores=[]), "hailo8l.py", "exec"),
            namespace,
        )
        self.pipeline_class = namespace["HailoPipeline"]
        self.addCleanup(self.fake.reset)

    def pipeline(self, batch=4, maximum=8):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "model.hef"
        path.touch()
        model = self.fake.InferModel(str(path))
        engine = types.SimpleNamespace(
            infer_model=model,
            diagnostics=None,
            _create_bindings=lambda configured: configured.create_bindings(
                output_buffers={
                    self.fake.OUTPUT_NAME: np.zeros(self.fake.NMS_SHAPE, np.float32)
                }
            ),
        )
        pipeline = self.pipeline_class(engine, batch, maximum)
        self.addCleanup(pipeline.close)
        return pipeline

    def test_bounded_slots_and_distinct_results_after_buffer_reuse(self):
        self.fake.reset(queue_size=8)
        pipeline = self.pipeline(4, 3)
        self.assertEqual((pipeline.burst, pipeline.queue_size), (3, 3))
        for i in range(12):
            pipeline.send(str(i), np.full((1, 320, 320, 3), i, np.uint8))
        results = {}
        for _ in range(12):
            request, result = pipeline.receive()
            self.assertIsNotNone(request)
            results[request] = result
        self.assertEqual(len(results), 12)
        for i in range(12):
            self.assertEqual(round(float(results[str(i)][0, 2]) * 256), i)
        pipeline.close()
        pipeline.close()

    def test_sdk_queue_caps_batch_and_configure_falls_back(self):
        self.fake.reset(queue_size=2, fail_batch=[8])
        pipeline = self.pipeline(8, 8)
        self.assertEqual((pipeline.burst, pipeline.queue_size), (2, 2))


if __name__ == "__main__":
    unittest.main()
