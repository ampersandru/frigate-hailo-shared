"""Shared Hailo admin routes using the real Frigate role dependency on Linux."""

import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(os.name == "posix", "Full Frigate imports require Linux")
class TestSharedHailoApi(unittest.TestCase):
    def setUp(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from frigate.api.hailo import router

        self.app = FastAPI()
        self.app.frigate_config = SimpleNamespace(
            proxy=SimpleNamespace(separator=","),
            auth=SimpleNamespace(roles={"admin": {}, "viewer": {}}),
            detectors={
                "shared": SimpleNamespace(
                    type="hailo_shared", endpoint="/run/test.sock"
                )
            },
            face_recognition=SimpleNamespace(enabled=False, hailo=None),
        )
        self.app.include_router(router)
        self.worker = Mock()
        self.worker.control.return_value = {"online": True}
        self.patcher = patch("frigate.api.hailo.HailoClient", return_value=self.worker)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.admin = {"remote-role": "admin"}

    def test_status_requires_admin(self):
        for headers in ({}, {"remote-role": "viewer"}):
            self.assertEqual(
                self.client.get("/hailo/shared", headers=headers).status_code, 403
            )
        self.worker.control.assert_not_called()

    def test_admin_reads_status(self):
        response = self.client.get("/hailo/shared", headers=self.admin)
        self.assertEqual(response.status_code, 200)
        self.worker.control.assert_called_once_with("status")

    def test_rejects_unloading_models_used_by_active_face_backend(self):
        self.app.frigate_config.face_recognition = SimpleNamespace(
            enabled=True, hailo=SimpleNamespace(endpoint="/run/test.sock")
        )
        response = self.client.put(
            "/hailo/shared/models",
            headers=self.admin,
            json={"face_models_enabled": False},
        )
        self.assertEqual(response.status_code, 409)
        self.worker.control.assert_not_called()

    def test_model_change_is_admin_only_and_strict_boolean(self):
        url = "/hailo/shared/models"
        self.assertEqual(
            self.client.put(
                url,
                headers={"remote-role": "viewer"},
                json={"face_models_enabled": True},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.put(
                url, headers=self.admin, json={"face_models_enabled": "false"}
            ).status_code,
            422,
        )
        self.worker.control.assert_not_called()
        self.assertEqual(
            self.client.put(
                url, headers=self.admin, json={"face_models_enabled": True}
            ).status_code,
            200,
        )
        self.worker.control.assert_called_once_with(
            "configure_face", face_models_enabled=True
        )

    def test_offline_worker_returns_service_unavailable(self):
        self.worker.control.side_effect = ConnectionError()
        self.assertEqual(
            self.client.get("/hailo/shared", headers=self.admin).status_code, 503
        )

    def test_detector_temperature_comes_from_worker_not_a_second_device_owner(self):
        from frigate.stats.util import get_detector_stats

        detector = SimpleNamespace(
            detect_process=SimpleNamespace(pid=123),
            detector_config=SimpleNamespace(
                type="hailo_shared", endpoint="/run/test.sock"
            ),
            avg_inference_speed=SimpleNamespace(value=0.015),
            detection_start=SimpleNamespace(value=0),
        )
        with (
            patch("frigate.stats.util.HailoClient", return_value=self.worker),
            patch(
                "frigate.stats.util.get_detector_temperature",
                side_effect=AssertionError("must not open device"),
            ),
        ):
            self.worker.control.return_value = {
                "online": True,
                "sampled_at": time.time(),
                "devices": [{"temperature": 62.4}],
            }
            stats = get_detector_stats({"detectors": {"shared": detector}})["shared"]
            self.assertEqual(stats["temperature"], 62.4)
            self.assertEqual(stats["inference_speed"], 15)
            self.worker.control.side_effect = ConnectionError()
            stats = get_detector_stats({"detectors": {"shared": detector}})["shared"]
            self.assertNotIn("temperature", stats)
            self.assertFalse(stats["hailo"]["online"])
