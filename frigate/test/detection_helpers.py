"""Shared by the detection tests: a camera's detection shared memory and
RemoteObjectDetector, and a CameraMaintainer built without starting anything."""

import os
import threading
import unittest
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from frigate.detectors import regions_in_flight
from frigate.object_detection import base
from frigate.util.image import UntrackedSharedMemory

if TYPE_CHECKING:
    from frigate.camera.maintainer import CameraMaintainer

H = W = 8
CAM = f"detection_test_cam_{os.environ.get('FRIGATE_TEST_GROUP', os.getpid())}"


def make_camera_shms(test: unittest.TestCase) -> tuple[np.ndarray, np.ndarray]:
    """CAM's input and out shared memory, as the app creates them."""
    shm = UntrackedSharedMemory(name=CAM, create=True, size=H * W * 3)
    out_shm = UntrackedSharedMemory(name=f"out-{CAM}", create=True, size=480)
    for s in (shm, out_shm):
        test.addCleanup(s.unlink)
        test.addCleanup(s.close)
    out = np.ndarray((20, 6), np.float32, buffer=out_shm.buf)
    out[:] = 0
    return np.ndarray((1, H, W, 3), np.uint8, buffer=shm.buf), out


def make_camera(
    test: unittest.TestCase, *, request_ids: bool = False, camera_counters=None
) -> base.RemoteObjectDetector:
    """A camera's RemoteObjectDetector putting requests on test.queue."""
    camera = base.RemoteObjectDetector(
        CAM,
        {0: "thing"},
        test.queue,
        SimpleNamespace(height=H, width=W),
        threading.Event(),
        request_ids=request_ids,
        camera_counters=camera_counters,
    )
    test.addCleanup(camera.detector_subscriber.stop)
    return camera


def stub_maintainer(detectors: dict) -> "CameraMaintainer":
    """A CameraMaintainer with no cameras, built without starting anything."""
    from frigate.camera.maintainer import CameraMaintainer

    maintainer = CameraMaintainer.__new__(CameraMaintainer)
    maintainer.config = SimpleNamespace(
        detectors=detectors,
        cameras={},
        model=SimpleNamespace(width=320, height=320, merged_labelmap={}),
        logger=None,
    )
    from frigate.detectors.detector_config import ModelConfig
    from frigate.detectors.device import parse_device

    options = next(iter(detectors.values())) if detectors else None
    model = ModelConfig(
        width=320,
        height=320,
        devices=["hailo"] if options and options.type == "hailo" else ["cpu"],
    )
    if options and options.type == "hailo":
        from frigate.detectors.detector_config import HailoModelOptions

        model.hailo = HailoModelOptions(
            **{
                key: getattr(options, key)
                for key in (
                    "async_mode",
                    "batch_size",
                    "max_in_flight",
                    "parallel_regions",
                )
            }
        )
    maintainer.config.models = [model]
    maintainer.config.model_for_camera = lambda name: model
    maintainer.config.devices_for_model = lambda selected: [
        parse_device(device) for device in selected.devices
    ]
    maintainer.detection_queues = {"default": None}
    maintainer.regions_in_flight = regions_in_flight(detectors)
    maintainer.detection_shms = []
    maintainer.camera_stop_events = {}
    maintainer.camera_metrics = {}
    maintainer.camera_counters = {}
    maintainer.ptz_metrics = {}
    maintainer.region_grids = {}
    maintainer.camera_processes = {}
    maintainer.capture_processes = {}
    maintainer.metrics_manager = None
    maintainer.detection_queue = maintainer.detected_frames_queue = None
    return maintainer
