"""Portable scheduler/admission/report checks. No Hailo or live Frigate used."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

SPEC = importlib.util.spec_from_file_location(
    "benchmark", Path(__file__).with_name("hailo_benchmark.py")
)
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


class FakePipeline:
    queue_size = 4
    error = None

    def __init__(self):
        self.waiting = []
        self.maximum = 0

    def send(self, key, tensor):
        self.waiting.append(key)
        self.maximum = max(self.maximum, len(self.waiting))

    def receive(self):
        # Complete out of order to check request matching and frame accounting.
        return self.waiting.pop(), np.zeros((20, 6), np.float32)


class TestBenchmark(unittest.TestCase):
    def test_grid_bounds_randomization_and_fifo_controls(self):
        args = ([1, 2, 4, 8, 16], [1, 2, 4, 8, 16, 32, 64], [1, 2, 4], ["mixed"], 2, 42)
        cases = bench.grid(*args)
        self.assertEqual(cases, bench.grid(*args))
        asynchronous = [row for row in cases if row["mode"] == "async"]
        self.assertEqual(len(asynchronous), 150)
        self.assertEqual(len({row["id"] for row in cases}), len(cases))
        self.assertTrue(all(row["batch"] <= row["outstanding"] for row in asynchronous))
        self.assertEqual(cases[0]["control"], "before")
        self.assertEqual(cases[-1]["control"], "after")

    def test_async_bounds_and_fixed_four_regions_per_completed_frame(self):
        pipeline = FakePipeline()
        args = SimpleNamespace(cameras=4, fps=0)
        prepared = [("fixture", [np.zeros((2, 2, 3), np.uint8)] * 4)]
        stream = io.StringIO()
        result = bench.run_window(
            pipeline, None, prepared, {"regions": 2}, args, 0.03, stream
        )
        self.assertGreater(result["frames"], 0)
        self.assertLessEqual(pipeline.maximum, pipeline.queue_size)
        self.assertEqual(pipeline.waiting, [])
        self.assertGreaterEqual(result["completed"], result["frames"] * 4)
        self.assertTrue(
            all(
                row["fixture"] == "fixture"
                for row in map(json.loads, stream.getvalue().splitlines())
            )
        )

    def test_report_keeps_requested_and_effective_limits_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = root / "0000"
            case.mkdir()
            bench.save(
                case / "result.json",
                dict(
                    spec=dict(
                        id="0000",
                        scenario="mixed",
                        repeat=0,
                        mode="async",
                        batch=4,
                        outstanding=16,
                        regions=2,
                    ),
                    effective=dict(batch=4, outstanding=8),
                    calls_per_second=30,
                    request_ms=dict(p50=15, p95=20),
                    frame_ms=dict(p95=40),
                    frames_per_second=7,
                    simulated_skipped_frames=0,
                ),
            )
            bench.report(root)
            self.assertIn("4/16/2|4/8|", (root / "REPORT.md").read_text())
            self.assertIn("actual", (root / "REPORT.md").read_text().lower())

    def test_guard_stops_on_production_restart_and_temperature(self):
        args = SimpleNamespace(
            stats_url="unused", dashboard_url="unused", max_temp=85, latency_factor=6
        )
        baseline = dict(
            timestamp=1,
            frigate=dict(
                cameras={"cam": dict(camera_fps=5, process_fps=5)},
                detectors={"hailo": dict(pid=123, inference_speed=20)},
            ),
        )
        with (
            patch.object(bench.Guard, "sample", return_value=baseline),
            patch.object(bench.time, "sleep"),
        ):
            guard = bench.Guard(args)
        changed = json.loads(json.dumps(baseline))
        changed["frigate"]["detectors"]["hailo"]["pid"] = 124
        with (
            patch.object(guard, "sample", return_value=changed),
            self.assertRaisesRegex(RuntimeError, "PID"),
        ):
            guard.check()
        hot = dict(baseline, hailort=dict(sensors=dict(temperature_c=85)))
        with (
            patch.object(guard, "sample", return_value=hot),
            self.assertRaisesRegex(RuntimeError, "Temperature"),
        ):
            guard.check()

    def test_guard_stops_on_repeated_missing_monitoring(self):
        args = SimpleNamespace(
            stats_url="unused", dashboard_url="", max_temp=85, latency_factor=6
        )
        baseline = dict(
            timestamp=1,
            frigate=dict(
                cameras={"cam": dict(camera_fps=5, process_fps=5)},
                detectors={"hailo": dict(pid=123, inference_speed=20)},
            ),
        )
        with (
            patch.object(bench.Guard, "sample", return_value=baseline),
            patch.object(bench.time, "sleep"),
        ):
            guard = bench.Guard(args)
        with patch.object(guard, "sample", side_effect=OSError("offline")):
            self.assertTrue(guard.check()["monitor_error"])
            with self.assertRaisesRegex(RuntimeError, "unavailable twice"):
                guard.check()

    def test_serial_baseline_has_one_request_and_completes_frames(self):
        args = SimpleNamespace(cameras=2, fps=0)
        prepared = [("fixture", [np.zeros((2, 2, 3), np.uint8)] * 4)]
        result = bench.run_window(
            None,
            lambda _: np.zeros((20, 6), np.float32),
            prepared,
            {"regions": 4},
            args,
            0.03,
            io.StringIO(),
        )
        self.assertGreater(result["frames"], 0)
        self.assertGreaterEqual(result["completed"], result["frames"] * 4)

    def test_mixed_positive_control_preserves_face_stages_and_bird_labels(self):
        class Model:
            def __init__(self, path, shape, kind, classes=None):
                self.kind = kind

            def run(self, pixels):
                return {
                    "output": np.ones(
                        512 if self.kind == "embedding" else 3, np.float32
                    )
                }

            def close(self):
                pass

        face = np.array(
            [[0, 0, 100, 100, 0.9, 20, 30, 70, 30, 50, 50, 25, 70, 65, 70]], np.float32
        )
        image = np.zeros((128, 128, 3), np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels.txt"
            labels.write_text("bird1\nbird2\nbackground\n")
            args = SimpleNamespace(
                scrfd_model="scrfd",
                face_model="face",
                bird_model="bird",
                bird_labels=str(labels),
                bird_output="logits",
                face_rate=2,
                bird_rate=2,
            )
            with (
                patch("frigate.util.hailo_mps.MPSModel", Model),
                patch(
                    "frigate.util.hailo_face.prepare_scrfd",
                    return_value=(image, (128, 128)),
                ),
                patch("frigate.util.hailo_face.decode_scrfd", return_value=face),
                patch("frigate.util.hailo_face.restore_scrfd", return_value=face),
                patch(
                    "frigate.util.hailo_face.align_scrfd",
                    return_value=np.zeros((112, 112, 3), np.uint8),
                ),
                patch.object(bench.threading, "Thread") as thread,
            ):
                thread.return_value.is_alive.return_value = False
                client = bench.Enrichments(
                    args, {"face_astronaut": image, "bird_eagle": image}, root
                )
                try:
                    self.assertEqual(
                        set(client.controls["face"]["stages_ms"]),
                        {"detection_pipeline", "alignment", "embedding_request"},
                    )
                    self.assertEqual(client.controls["face"]["faces"], 1)
                    self.assertEqual(len(client.controls["bird"]["top3"]), 3)
                    self.assertTrue((root / "face-control-aligned.png").exists())
                finally:
                    client.close()

    def test_total_budget_expires_and_terminates_only_attached_worker(self):
        with patch.object(bench.time, "monotonic", return_value=100):
            budget = bench.RuntimeBudget(1, start_timer=False)
        worker = Mock()
        worker.poll.return_value = None
        with patch.object(bench.time, "monotonic", return_value=159):
            budget.attach(worker)
            budget.check()
        with patch.object(bench.time, "monotonic", return_value=160):
            with self.assertRaises(bench.TimeLimitReached):
                budget.check()
        budget._expire()
        worker.terminate.assert_called_once()
        budget.detach()
        budget._expire()
        worker.terminate.assert_called_once()
        budget.close()

    def test_zero_budget_is_unlimited(self):
        budget = bench.RuntimeBudget(0, start_timer=False)
        try:
            with patch.object(bench.time, "monotonic", return_value=1e12):
                budget.check()
        finally:
            budget.close()

    def test_interrupted_window_is_excluded_from_time_limited_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "0000").mkdir()
            bench.save(root / "0000/result.json", {"interrupted": True})
            bench.save(root / "RUN_STATUS.json", {"status": "time_limit"})
            bench.report(root)
            report = (root / "REPORT.md").read_text()
            self.assertIn("time_limit", report)
            self.assertIn("No complete measurement", report)
            self.assertFalse((root / "summary.csv").exists())

    def test_cli_time_limit_writes_partial_status_without_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [
                "hailo_benchmark.py",
                "run",
                "--output",
                directory,
                "--service-address",
                "localhost:50051",
                "--max-minutes",
                "30",
            ]
            with (
                patch.object(bench.sys, "argv", command),
                patch.object(
                    bench, "run_suite", side_effect=bench.TimeLimitReached("budget")
                ),
                patch("builtins.print"),
            ):
                bench.main()
            status = json.loads((Path(directory) / "RUN_STATUS.json").read_text())
            self.assertEqual(status["status"], "time_limit")
            self.assertFalse(status["complete"])
            self.assertEqual(status["max_minutes"], 30)
            self.assertTrue((Path(directory) / "REPORT.md").exists())
            self.assertFalse((Path(directory) / "STOPPED.json").exists())

    def test_hailort_421_stream_without_frame_size_uses_flat_float32_shape(self):
        streams = {"nms": SimpleNamespace(shape=(40080,))}
        model = SimpleNamespace(
            output_names=list(streams), output=lambda name: streams[name]
        )
        buffers = bench.object_output_buffers(model)
        self.assertEqual(buffers["nms"].shape, (40080,))
        self.assertEqual(buffers["nms"].dtype, np.float32)
        streams["nms"].shape = (2, 3, 5)
        self.assertEqual(bench.object_output_buffers(model)["nms"].shape, (30,))
        streams["nms"].shape = (0,)
        with self.assertRaises(ValueError):
            bench.object_output_buffers(model)


if __name__ == "__main__":
    unittest.main()
