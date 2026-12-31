"""Tests for CameraMaintainer SHM cleanup on camera remove.

Regression coverage for the case where a camera is removed and then a
new camera is added with the same name. Without unlinking the per-frame
YUV SHM slots, the maintainer's frame_manager.create call hits
FileExistsError and falls back to reopening the existing segment at the
*old* size, which the new ffmpeg process then writes mismatched-size
frames into.
"""

import unittest
from unittest.mock import MagicMock, patch

from frigate.camera.maintainer import CameraMaintainer


class TestMaintainerUnlinkFrameSlotsOnRemove(unittest.TestCase):
    def _make_maintainer(self) -> CameraMaintainer:
        """Build a maintainer without invoking __init__ (avoids needing real
        FrigateConfig, queues, multiprocessing manager, etc.). We're only
        exercising the SHM-cleanup helper, so the surrounding init is
        irrelevant."""
        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer.frame_manager = MagicMock()
        return maintainer

    def test_unlinks_only_segments_with_matching_prefix(self) -> None:
        maintainer = self._make_maintainer()
        maintainer.frame_manager.shm_store = {
            "front_frame0": object(),
            "front_frame1": object(),
            "front_frame2": object(),
            # Different camera; must not be touched.
            "side_frame0": object(),
            # Detector input/output buffers are sized by the model and
            # cached by the long-lived DetectorRunner — must not be
            # touched even when their owning camera is removed.
            "front": object(),
            "out-front": object(),
        }

        # __name-mangled access from outside the class.
        maintainer._CameraMaintainer__unlink_camera_frame_slots("front")

        deleted = [c.args[0] for c in maintainer.frame_manager.delete.call_args_list]
        self.assertEqual(
            sorted(deleted),
            ["front_frame0", "front_frame1", "front_frame2"],
        )

    def test_handles_camera_with_no_slots(self) -> None:
        """Cameras that were removed before any frame slot was ever
        created (e.g. cancelled during preparing_clip) should be a no-op."""
        maintainer = self._make_maintainer()
        maintainer.frame_manager.shm_store = {"other_frame0": object()}

        maintainer._CameraMaintainer__unlink_camera_frame_slots("front")

        maintainer.frame_manager.delete.assert_not_called()

    def test_swallows_delete_errors(self) -> None:
        """Unlink failures shouldn't abort the remove loop — best-effort."""
        maintainer = self._make_maintainer()
        maintainer.frame_manager.shm_store = {
            "front_frame0": object(),
            "front_frame1": object(),
        }
        maintainer.frame_manager.delete.side_effect = OSError("simulated")

        # Both slots are attempted; the OSError on the first doesn't
        # prevent the second from being tried.
        with patch("frigate.camera.maintainer.logger"):
            maintainer._CameraMaintainer__unlink_camera_frame_slots("front")

        self.assertEqual(maintainer.frame_manager.delete.call_count, 2)


class TestCameraTrackerRequestIds(unittest.TestCase):
    def start(self, pipelined: bool) -> MagicMock:
        maintainer = CameraMaintainer.__new__(CameraMaintainer)
        maintainer.config = MagicMock()
        maintainer.regions_in_flight = 1
        maintainer.camera_processes = {}
        maintainer.camera_metrics = {"cam": MagicMock()}
        maintainer.camera_counters = {"cam": MagicMock()}
        maintainer.ptz_metrics = {"cam": MagicMock()}
        maintainer.region_grids = {"cam": []}
        maintainer.detection_queues = {
            maintainer.config.model_for_camera.return_value.scene: MagicMock()
        }
        maintainer.detected_frames_queue = MagicMock()
        with (
            patch("frigate.camera.maintainer.CameraTracker") as tracker,
            patch(
                "frigate.camera.maintainer.model_detectors",
                return_value={"d": MagicMock()},
            ) as scene_detectors,
            patch(
                "frigate.camera.maintainer.all_pipelined", return_value=pipelined
            ) as all_pipelined,
            patch.object(
                CameraMaintainer,
                "_CameraMaintainer__ensure_camera_stop_event",
                return_value=MagicMock(),
            ),
        ):
            maintainer._CameraMaintainer__start_camera_processor(
                "cam", MagicMock(enabled_in_config=True)
            )
        all_pipelined.assert_called_once_with(scene_detectors.return_value)
        return tracker

    def test_cameras_send_request_ids_only_to_pipelined_detectors(self) -> None:
        for pipelined in (False, True):
            with self.subTest(pipelined=pipelined):
                tracker = self.start(pipelined)
                self.assertIs(tracker.call_args.kwargs["request_ids"], pipelined)


if __name__ == "__main__":
    unittest.main()
