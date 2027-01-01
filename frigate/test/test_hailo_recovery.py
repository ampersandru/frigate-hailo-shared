"""Portable epoch, completion and recovery regressions without a Hailo device."""

import ast
import asyncio
import datetime
import logging
import os
import tempfile
import threading
import types
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from frigate.util.hailo_recovery import (
    RecoveryBudget,
    ServiceGeneration,
    ServiceSessionError,
    ServiceWatcher,
    read_generation,
)

ROOT = Path(__file__).resolve().parents[2]


def extract(path, name, namespace):
    """Run repository code without importing Linux-only application dependencies."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    node = next(node for node in tree.body if getattr(node, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)  # noqa: S102
    return namespace[name]


class TestRecovery(unittest.TestCase):
    def test_generation_rejects_missing_or_changed_owner_permanently(self):
        with patch(
            "frigate.util.hailo_recovery.read_generation",
            side_effect=["a" * 32, "b" * 32],
        ):
            session = ServiceGeneration()
            with self.assertRaises(ServiceSessionError):
                session.check()
            with self.assertRaises(ServiceSessionError):
                session.check()
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "generation"
            with patch.dict(
                os.environ,
                {
                    "HAILO_MPS_GENERATION_FILE": str(file),
                    "HAILO_MPS_GENERATION_URL": "",
                },
            ):
                with self.assertRaises(ServiceSessionError):
                    read_generation()
                file.write_text("a" * 32)
                self.assertEqual(read_generation(), "a" * 32)
                file.write_text("a" * 33)
                with self.assertRaises(ServiceSessionError):
                    read_generation()

    def test_watcher_detects_idle_session_change_without_hot_path_http(self):
        lost = threading.Event()
        with patch(
            "frigate.util.hailo_recovery.read_generation",
            side_effect=["a" * 32, "b" * 32],
        ) as read:
            watcher = ServiceWatcher(lambda error: lost.set(), interval=0.05)
            try:
                watcher.check()
                self.assertEqual(read.call_count, 1)
                self.assertTrue(lost.wait(1))
                with self.assertRaises(ServiceSessionError):
                    watcher.check()
            finally:
                watcher.close()
            self.assertFalse(watcher.thread.is_alive())

    def test_repeated_failures_cool_down_despite_wall_clock_steps(self):
        with (
            patch("frigate.util.hailo_recovery.ModelDiagnostics") as diagnostics,
            patch.dict(
                os.environ,
                {
                    "HAILO_MPS_RECOVERY_LIMIT": "3",
                    "HAILO_MPS_RECOVERY_WINDOW_SECONDS": "900",
                    "HAILO_MPS_RECOVERY_COOLDOWN_SECONDS": "300",
                },
            ),
            patch(
                "frigate.util.hailo_recovery.time.monotonic",
                side_effect=[10, 11, 12, 1000],
            ),
            patch("frigate.util.hailo_recovery.time.time", side_effect=lambda: 100),
        ):
            budget = RecoveryBudget("bird", "bird.hef")
            self.assertEqual(budget.failed("session_failed"), 5)
            budget.ready()
            self.assertEqual(budget.failed("deadline_exceeded"), 5)
            self.assertEqual(budget.failed("generation_changed"), 300)
            self.assertEqual(diagnostics.return_value.details["state"], "cooldown")
            self.assertEqual(
                len(diagnostics.return_value.details["recent_failures"]), 3
            )
            self.assertEqual(budget.failed("session_failed"), 5)
            budget.close()

    def test_object_failure_exits_only_dedicated_detector_and_never_releases(self):
        exits = Mock()
        retained = []
        namespace = {
            "logger": logging.getLogger(__name__),
            "os": types.SimpleNamespace(_exit=exits),
            "mp": types.SimpleNamespace(
                current_process=lambda: types.SimpleNamespace(name="benchmark")
            ),
            "_ABANDONED_OBJECT_SESSIONS": retained,
            "VDevice": object,
            "np": np,
        }
        # Only these methods are needed; skip SDK imports and constructor annotations.
        tree = ast.parse((ROOT / "frigate/detectors/plugins/hailo.py").read_text())
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "HailoAsyncInference"
        )
        methods = [
            node
            for node in cls.body
            if getattr(node, "name", None)
            in ("fail_service", "check_service", "begin_close")
        ]
        cls.body = methods
        exec(
            compile(ast.Module(body=[cls], type_ignores=[]), "hailo8l.py", "exec"),
            namespace,
        )  # noqa: S102
        engine = namespace["HailoAsyncInference"]()
        engine.service_enabled, engine.stopping, engine.service_error = (
            True,
            False,
            None,
        )
        engine.diagnostics = Mock(details={})
        engine.service_watcher = None
        engine.fail_service(RuntimeError("lost"))
        exits.assert_not_called()
        self.assertEqual(retained, [engine])
        self.assertFalse(engine.begin_close())
        engine.stopping = False
        namespace["mp"].current_process = lambda: types.SimpleNamespace(
            name="frigate.detector:hailo"
        )
        engine.fail_service(RuntimeError("lost"))
        exits.assert_called_once_with(1)


class TestCropGeometry(unittest.TestCase):
    def test_i420_picture_height_and_regions_near_lower_edge(self):
        picture_shape = extract(
            "frigate/util/object.py", "get_picture_shape", {"np": np}
        )
        calculate = extract("frigate/util/image.py", "calculate_region", {})
        frame = np.zeros((720 * 3 // 2, 1280), dtype=np.uint8)
        self.assertEqual(picture_shape(frame), (720, 1280))
        box = calculate(picture_shape(frame), 1150, 670, 1230, 710, 224)
        self.assertLessEqual(box[3], 720)
        self.assertLessEqual(box[2], 1280)
        self.assertGreaterEqual(box[0], 0)

    def test_bird_crop_model_size_depends_on_extent_not_absolute_position(self):
        source = ast.parse(
            (ROOT / "frigate/data_processing/real_time/bird.py").read_text()
        )
        calls = [
            node
            for node in ast.walk(source)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "calculate_region"
        ]
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(ast.unparse(call.args[0]), "get_picture_shape(frame)")
        extent = compile(ast.Expression(call.args[5]), "bird.py", "eval")
        for x, y in ((0, 0), (300, 100), (1100, 600)):
            self.assertEqual(
                eval(extent, {"obj_data": {"box": [x, y, x + 80, y + 40]}}), 88
            )  # noqa: S307


class TestDetectionOutage(unittest.TestCase):
    def test_ipc_handler_error_and_malformed_message_do_not_kill_reader(self):
        zmq = types.SimpleNamespace(select=Mock(), NOBLOCK=0, ZMQError=RuntimeError)
        InterProcessCommunicator = extract(
            "frigate/comms/inter_process.py",
            "InterProcessCommunicator",
            {
                "Communicator": object,
                "Callable": Callable,
                "Any": Any,
                "MpEvent": threading.Event,
                "logger": logging.getLogger(__name__),
                "logging": logging,
                "zmq": zmq,
            },
        )
        reader = InterProcessCommunicator.__new__(InterProcessCommunicator)
        reader.stop_event = Mock()
        reader.stop_event.is_set.side_effect = [False, True]
        reader.socket = Mock()
        reader.socket.recv_json.side_effect = [["one", {}], ["malformed"], ["two", {}]]
        reader._dispatcher = Mock(
            side_effect=[RuntimeError("handler failed"), {"region": 1}]
        )
        zmq.select.side_effect = [([reader.socket], [], [])] * 3 + [([], [], [])]
        reader.read()
        self.assertEqual(reader.socket.send_json.call_args_list[0].args, ([],))
        self.assertEqual(reader.socket.send_json.call_args_list[1].args, ([],))
        self.assertEqual(
            reader.socket.send_json.call_args_list[2].args, ({"region": 1},)
        )

    def test_continuous_segment_can_be_stored_without_detection_watermark(self):
        source = ast.parse((ROOT / "frigate/record/maintainer.py").read_text())
        cls = next(
            node
            for node in source.body
            if isinstance(node, ast.ClassDef) and node.name == "RecordingMaintainer"
        )
        method = next(
            node
            for node in cls.body
            if getattr(node, "name", None) == "validate_and_move_segment"
        )
        cls.bases = []
        cls.body = [method]
        namespace = {
            "Any": Any,
            "SegmentInfo": object,
            "datetime": datetime,
            "asyncio": asyncio,
            "STREAM_TYPE_SUB": "sub",
            "RetainModeEnum": types.SimpleNamespace(all="all", motion="motion"),
        }
        exec(
            compile(ast.Module(body=[cls], type_ignores=[]), "maintainer.py", "exec"),
            namespace,
        )  # noqa: S102
        recorder = namespace["RecordingMaintainer"]()
        recorder.config = types.SimpleNamespace(
            cameras={
                "front": types.SimpleNamespace(
                    record=types.SimpleNamespace(
                        enabled=True,
                        continuous=types.SimpleNamespace(days=1),
                        motion=types.SimpleNamespace(days=0),
                        alerts=types.SimpleNamespace(
                            retain=types.SimpleNamespace(mode="all")
                        ),
                        detections=types.SimpleNamespace(
                            retain=types.SimpleNamespace(mode="all")
                        ),
                    )
                )
            }
        )
        start = datetime.datetime.now(datetime.UTC)
        recorder.end_time_cache = {
            "segment.mp4": (
                start + datetime.timedelta(seconds=10),
                10,
                False,
                None,
                None,
                "h264",
                [],
                None,
            )
        }
        recorder.object_recordings_info = {"front": [(start.timestamp() - 30,)]}
        recorder.segment_stats = Mock(
            return_value=Mock(should_discard_segment=lambda mode: False)
        )
        recorder.move_segment = AsyncMock(return_value={"stored": True})
        recording = {
            "cache_path": "segment.mp4",
            "start_time": start,
            "stream_type": "main",
        }
        self.assertIsNone(
            asyncio.run(recorder.validate_and_move_segment("front", [], recording))
        )
        recorder.move_segment.assert_not_called()
        result = asyncio.run(
            recorder.validate_and_move_segment(
                "front", [], dict(recording, without_stats=True)
            )
        )
        self.assertEqual(result, {"stored": True})
        recorder.move_segment.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
