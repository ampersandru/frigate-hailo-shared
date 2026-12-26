"""Diagnostics must report client state without owning an inference device."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from frigate.util.hailo_diagnostics import (
    FaceDiagnostics,
    ModelDiagnostics,
    collect_diagnostics,
    diagnostic_model_name,
)


class TestHailoDiagnostics(unittest.TestCase):
    def test_plus_name_uses_cached_metadata_or_generic_label(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / ("a" * 32)
            metadata = Path(f"{model}.json")
            self.assertEqual(
                diagnostic_model_name("object", str(model)), "Frigate+ Object Model"
            )
            metadata.write_text(json.dumps({"name": "YOLOv9m Hailo-8"}))
            self.assertEqual(
                diagnostic_model_name("object", str(model)), "YOLOv9m Hailo-8"
            )
            for contents in ("invalid JSON", "[]", json.dumps({"name": "a" * 32})):
                metadata.write_text(contents)
                self.assertEqual(
                    diagnostic_model_name("object", str(model)),
                    "Frigate+ Object Model",
                )
            self.assertEqual(
                diagnostic_model_name("object", "plus://" + "b" * 32),
                "Frigate+ Object Model",
            )
            self.assertEqual(
                diagnostic_model_name("object", "/models/yolov9m.hef"),
                "yolov9m.hef",
            )

    def test_average_includes_successful_calls_older_than_recent_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ModelDiagnostics("embedding", "face.hef", Path(directory))
            try:
                model.record(1.0, True)
                for _ in range(40):
                    model.record(0.01, True)
                model.record(100.0, False)
                model._flush()
                row = json.loads(model.path.read_text())
                self.assertEqual(row["completed"], 41)
                self.assertEqual(row["average_call_ms"], round(1400 / 41, 3))
            finally:
                model.close()

    def test_recent_pipeline_metadata_and_bounded_latency_percentiles(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ModelDiagnostics("object", "objects.hef", Path(directory))
            try:
                model.record(
                    0.01,
                    True,
                    metadata={
                        "async_mode": True,
                        "batch_limit": 4,
                        "in_flight_at_submit": 3,
                    },
                )
                model.record(0.02, True)
                model.record(0.9, False)
                model._flush()
                row = json.loads(model.path.read_text())
                self.assertEqual(row["latency_sample"]["count"], 2)
                self.assertEqual(row["latency_sample"]["p50_ms"], 10)
                self.assertEqual(row["latency_sample"]["p95_ms"], 20)
                self.assertEqual(row["average_call_ms"], 15)
                self.assertEqual(row["recent_calls"][0]["batch_limit"], 4)
                self.assertIsNone(row["recent_calls"][0]["actual_batch_size"])
            finally:
                model.close()

    def test_counters_close_rate_and_safe_model_name(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = ModelDiagnostics("embedding", "/private/models/face.hef", root)
            try:
                model.loaded = True
                model.record(0.012, True)
                model.record(0.020, False)
                model._flush()
                with patch("psutil.process_iter", return_value=[]):
                    row = collect_diagnostics(root)["models"][0]
                self.assertEqual(row["model"], "face.hef")
                self.assertEqual(row["pid"], os.getpid())
                self.assertTrue(row["loaded"])
                self.assertEqual(row["completed"], 1)
                self.assertEqual(row["errors"], 1)
                self.assertEqual(row["last_call_ms"], 12)
                with (
                    patch(
                        "frigate.util.hailo_diagnostics.time.time",
                        return_value=model.started + 10000,
                    ),
                    patch("psutil.process_iter", return_value=[]),
                ):
                    idle = collect_diagnostics(root)["models"][0]
                self.assertEqual(idle["calls_per_second"], 0)
            finally:
                model.close()
            self.assertFalse(json.loads(model.path.read_text())["loaded"])

    def test_stall_requires_an_active_call_not_an_idle_model(self):
        with tempfile.TemporaryDirectory() as directory:
            model = ModelDiagnostics("embedding", "face.hef", Path(directory))
            try:
                model.loaded = True
                model.details["active_call_started"] = time.time() - 10
                model.publish(force=True)
                with patch("psutil.process_iter", return_value=[]):
                    self.assertTrue(
                        collect_diagnostics(Path(directory))["models"][0][
                            "inference_stalled"
                        ]
                    )
                model.details["active_call_started"] = None
                model.publish(force=True)
                with patch("psutil.process_iter", return_value=[]):
                    self.assertFalse(
                        collect_diagnostics(Path(directory))["models"][0][
                            "inference_stalled"
                        ]
                    )
            finally:
                model.close()

    def test_malformed_and_reused_pid_snapshots_are_not_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broken.json").write_text("not json")
            model = ModelDiagnostics("bird", "bird.hef", root)
            model.close()
            row = json.loads(model.path.read_text())
            row["process_started"] -= 100
            model.path.write_text(json.dumps(row))
            with patch("psutil.process_iter", return_value=[]):
                self.assertEqual(collect_diagnostics(root)["models"], [])
            self.assertFalse(model.path.exists())

    def test_unwritable_telemetry_does_not_interrupt_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            not_directory = Path(directory) / "file"
            not_directory.write_text("occupied")
            model = ModelDiagnostics("scrfd", "scrfd.hef", not_directory)
            model.record(0.01, True)
            model.close()
            self.assertEqual(model.completed, 1)

    def test_service_process_report_uses_process_metadata_only(self):
        from types import SimpleNamespace

        service = SimpleNamespace(
            pid=42,
            info={
                "exe": "/opt/hailort-mps/bin/hailort_service",
                "create_time": 100,
                "memory_info": SimpleNamespace(rss=1048576),
            },
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("psutil.process_iter", return_value=[service]),
            patch("frigate.util.hailo_diagnostics.time.time", return_value=110),
        ):
            result = collect_diagnostics(Path(directory))
        self.assertEqual(
            result["service"], {"pid": 42, "uptime_seconds": 10, "memory_mb": 1}
        )

    def test_pipeline_stages_are_separate_from_npu_model_counters(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("frigate.util.hailo_diagnostics.METRICS_DIR", Path(directory)),
        ):
            pipeline = FaceDiagnostics()
            pipeline.stage("live_alignment", 0.001)
            pipeline.stage("gallery_embedding", 0.020)
            pipeline.gallery(3, True)
            pipeline.close()
            with patch("psutil.process_iter", return_value=[]):
                snapshot = collect_diagnostics(Path(directory))
            self.assertEqual(snapshot["models"], [])
            stages = snapshot["face_pipeline"][0]["details"]
            self.assertEqual(stages["live_alignment"], {"last_ms": 1, "count": 1})
            self.assertEqual(stages["gallery_embedding"]["last_ms"], 20)
            self.assertEqual(stages["gallery"], {"size": 3, "building": True})


if __name__ == "__main__":
    unittest.main()
