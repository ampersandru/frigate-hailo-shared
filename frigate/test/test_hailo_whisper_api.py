"""Test the HTTP contract with fake inference, without a Hailo device."""

import importlib.util
import queue
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient


class FakeEngine:
    variant = "tiny"

    def __init__(self):
        self.calls, self.closed, self.failure = 0, False, None

    def status(self):
        return {"ready_for_request": True, "loaded": self.calls > 0}

    def transcribe(self, path):
        if self.failure:
            raise self.failure
        self.calls += 1
        self.path, self.audio = path, path.read_bytes()
        return {"text": "Turn on the kitchen light."}

    def close(self):
        self.closed = True


class TestWhisperAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = str(
            Path(__file__).resolve().parents[2] / "docker/hailo-external/whisper"
        )
        sys.path.insert(0, cls.directory)
        spec = importlib.util.spec_from_file_location(
            "hailo_whisper_api_fixture", Path(cls.directory) / "server.py"
        )
        cls.server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.server)

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(cls.directory)

    def setUp(self):
        self.engine = FakeEngine()
        self.client = TestClient(
            self.server.create_app(self.engine, api_key="test-key")
        )
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.assertTrue(self.engine.closed)

    def request(self, fields=None, audio=b"test audio"):
        return self.client.post(
            "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer test-key"},
            data={"model": "whisper-1", **(fields or {})},
            files={"file": ("test.wav", audio, "audio/wav")},
        )

    def test_authentication_models_and_health(self):
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        response = self.client.get(
            "/v1/models", headers={"Authorization": "Bearer test-key"}
        )
        self.assertEqual(response.json()["data"][0]["id"], "whisper-1")
        self.assertFalse(self.client.get("/health").json()["loaded"])
        self.assertEqual(self.engine.calls, 0)

    def test_json_text_repeated_requests_and_upload_cleanup(self):
        self.assertEqual(self.request().json(), {"text": "Turn on the kitchen light."})
        self.assertEqual(self.engine.audio, b"test audio")
        self.assertFalse(self.engine.path.exists())
        response = self.request(
            {"response_format": "text", "model": "hailo-whisper-tiny"}
        )
        self.assertEqual(response.text, "Turn on the kitchen light.")
        self.assertEqual(self.engine.calls, 2)

    def test_unsupported_options_are_not_ignored(self):
        for fields in (
            {"model": "other"},
            {"language": "fr"},
            {"response_format": "srt"},
            {"stream": "true"},
            {"temperature": "1"},
            {"prompt": "hint"},
        ):
            with self.subTest(fields=fields):
                self.assertEqual(self.request(fields).status_code, 400)
        self.assertEqual(self.engine.calls, 0)

    def test_upload_limits(self):
        self.assertEqual(self.request(audio=b"").status_code, 400)
        with patch.object(self.server, "MAX_UPLOAD_BYTES", 4):
            self.assertEqual(self.request(audio=b"12345").status_code, 413)
        self.assertEqual(self.engine.calls, 0)

    def test_busy_and_native_failure(self):
        self.engine.failure = self.server.WhisperBusyError("busy")
        self.assertEqual(self.request().status_code, 429)
        self.engine.failure = RuntimeError("private native error")
        with self.assertLogs(self.server.logger, level="ERROR"):
            response = self.request()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)

    def test_native_engine_reuses_clients_and_rejects_overlap(self):
        module = sys.modules["engine"]
        with patch.dict(
            "os.environ", {"HAILORT_SERVICE_ADDRESS": "hailort-service:50051"}
        ):
            engine = module.WhisperEngine()
        results = queue.Queue()
        pipeline = types.SimpleNamespace(
            get_chunk_length=lambda: 10,
            send_data=lambda pixels: results.put("test phrase"),
            _results_q=results,
            _thread=types.SimpleNamespace(is_alive=lambda: False),
            stop=lambda: None,
        )
        utilities = types.SimpleNamespace(
            improve_audio=lambda audio: (audio, None),
            preprocess_audio=lambda *a, **k: [np.zeros((1, 1, 1000, 80), np.float32)],
        )

        def initialize():
            engine.pipeline = pipeline

        with (
            patch.dict(
                sys.modules,
                {
                    "audio_utils": utilities,
                    "hailo_platform": types.SimpleNamespace(
                        HailoRTException=RuntimeError
                    ),
                },
            ),
            patch.object(
                module.subprocess,
                "run",
                return_value=types.SimpleNamespace(
                    stdout=np.ones(160, np.int16).tobytes()
                ),
            ),
            patch.object(engine, "_initialize", side_effect=initialize) as configure,
        ):
            self.assertEqual(
                engine.transcribe(Path("fixture.wav"))["text"], "test phrase"
            )
            self.assertEqual(
                engine.transcribe(Path("fixture.wav"))["text"], "test phrase"
            )
            self.assertEqual(configure.call_count, 1)
            engine.lock.acquire()
            try:
                with self.assertRaises(module.WhisperBusyError):
                    engine.transcribe(Path("fixture.wav"))
            finally:
                engine.lock.release()
            engine.close()
