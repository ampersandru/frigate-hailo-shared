"""Daemon evidence survives helper restarts without requiring a Hailo device."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "hailo_service_event_fixture", ROOT / "docker/hailo-mps/service_event.py"
)
events = importlib.util.module_from_spec(spec)
spec.loader.exec_module(events)


class TestServiceEvidence(unittest.TestCase):
    def test_start_finish_pair_persists_across_helper_lifetimes(self):
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            target = Path(directory)
            state = target / "run/instance.json"
            start = events.record_event("start", target, state, pid=123, mode="bundled")
            finish = events.record_event(
                "finish", target, state, exit_code=256, signal=11
            )
            self.assertEqual(start["instance"], finish["instance"])
            self.assertEqual(finish["pid"], 123)
            self.assertEqual(finish["signal"], 11)
            saved = [
                json.loads(line)
                for line in (target / "events.jsonl").read_text().splitlines()
            ]
            self.assertEqual([row["event"] for row in saved], ["start", "finish"])
            self.assertEqual(saved[1]["exit_code_raw"], 256)

    def test_normal_exit_does_not_interpret_undefined_signal_and_rotates(self):
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            target = Path(directory)
            state = target / "state"
            events.record_event("start", target, state, pid=99, mode="external_wait")
            row = events.record_event(
                "finish", target, state, exit_code=0, signal=99, limit=1
            )
            self.assertIsNone(row["signal"])
            self.assertEqual(row["mode"], "external_wait")
            self.assertTrue((target / "events.previous.jsonl").is_file())
            self.assertEqual(len((target / "events.jsonl").read_text().splitlines()), 1)

    def test_missing_state_is_reported_and_write_failure_still_emits(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("builtins.print") as output,
        ):
            target = Path(directory) / "not-a-directory"
            target.write_text("blocked")
            row = events.record_event(
                "finish", target, Path(directory) / "missing", exit_code=256, signal=9
            )
            self.assertIsNone(row["instance"])
            self.assertEqual(row["signal"], 9)
            self.assertIn("HAILO_SERVICE_EVENT", output.call_args_list[0].args[0])
            self.assertIn("Unable to persist", output.call_args_list[-1].args[0])

    def test_logging_pipeline_is_connected_and_uses_persistent_config(self):
        root = ROOT / "docker/hailo-mps/rootfs/etc/s6-overlay/s6-rc.d"
        self.assertEqual(
            (root / "hailort/producer-for").read_text().strip(), "hailort-log"
        )
        self.assertEqual(
            (root / "hailort-log/consumer-for").read_text().strip(), "hailort"
        )
        self.assertEqual(
            (root / "hailort-log/pipeline-name").read_text().strip(), "hailort-pipeline"
        )
        self.assertTrue((root / "user/contents.d/hailort-pipeline").exists())
        self.assertIn(
            "/config/hailo-diagnostics/service", (root / "hailort-log/run").read_text()
        )
        finish = (root / "hailort/finish").read_text()
        self.assertIn('"$1"', finish)
        self.assertIn('"$2"', finish)
        self.assertNotIn("/halt", finish)


if __name__ == "__main__":
    unittest.main()
