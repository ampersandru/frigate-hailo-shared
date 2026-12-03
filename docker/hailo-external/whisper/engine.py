"""Persistent serialized Whisper MPS client with bounded audio decoding."""

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from frigate.util.hailo_service import parse_service_address, service_reachable


class WhisperBusyError(RuntimeError):
    """A request already owns the encoder and decoder."""


class WhisperEngine:
    """Keep native clients loaded across API requests, without CPU inference fallback."""

    def __init__(self, assets=Path("/models"), variant="tiny", timeout=120):
        if variant not in ("tiny", "base") or not 1 <= timeout <= 300:
            raise ValueError("Invalid Whisper variant or timeout")
        self.assets, self.variant, self.timeout = Path(assets), variant, timeout
        self.address = os.environ.get(
            "HAILORT_SERVICE_ADDRESS", "hailort-service:50051"
        )
        parse_service_address(self.address)
        os.environ["HAILORT_SERVICE_ADDRESS"] = self.address
        os.environ["HAILO_SERVICE_SHARED_MEMORY_OFF"] = "1"
        self.lock = threading.Lock()
        self.pipeline = None
        self.failed = False

    def status(self) -> dict:
        """Report transport/assets readiness separately from actual inference."""
        prepared = (self.assets / f"manifest-{self.variant}.json").is_file()
        reachable = service_reachable(self.address, timeout=0.2)
        return {
            "ready_for_request": prepared and reachable and not self.failed,
            "loaded": self.pipeline is not None,
            "busy": self.lock.locked(),
            "failed": self.failed,
            "service_reachable": reachable,
            "variant": self.variant,
        }

    def _initialize(self):
        # Reuse the standalone preflight's complete checksum and HEF checks.
        from transcribe import validated_paths

        encoder, decoder = validated_paths(self.assets, self.variant)
        if not service_reachable(self.address):
            raise RuntimeError("External HailoRT service is not reachable")
        sys.path.insert(0, "/opt/whisper-reference")
        import whisper_pipeline

        tokenizer = whisper_pipeline.AutoTokenizer.from_pretrained(
            str(self.assets / f"tokenizer-{self.variant}"), local_files_only=True
        )
        whisper_pipeline.AutoTokenizer = type(
            "LocalTokenizer",
            (),
            {"from_pretrained": staticmethod(lambda *a, **k: tokenizer)},
        )
        self.pipeline = whisper_pipeline.WhisperPipeline(
            str(encoder),
            str(decoder),
            variant=self.variant,
            npy_dir=str(self.assets),
            add_embed=True,
        )

    def transcribe(self, path: Path) -> dict:
        """Transcribe one <=30s file and bound total inference wait."""
        if not self.lock.acquire(blocking=False):
            raise WhisperBusyError("Whisper is processing another request")
        try:
            if self.failed:
                raise RuntimeError("Whisper client failed; restart it before retrying")
            try:
                decoded = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-i",
                        str(path),
                        "-t",
                        "31",
                        "-f",
                        "s16le",
                        "-ac",
                        "1",
                        "-acodec",
                        "pcm_s16le",
                        "-ar",
                        "16000",
                        "-",
                    ],
                    capture_output=True,
                    timeout=20,
                    check=True,
                ).stdout
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                raise ValueError(
                    "Unable to decode uploaded audio within the limit"
                ) from error
            audio = np.frombuffer(decoded, np.int16).astype(np.float32) / 32768.0
            if len(audio) == 0 or len(audio) > 30 * 16000:
                raise ValueError("Audio must be nonempty and no longer than 30 seconds")
            sys.path.insert(0, "/opt/whisper-reference")
            from audio_utils import improve_audio, preprocess_audio

            audio, _ = improve_audio(audio)
            from hailo_platform import HailoRTException

            try:
                if self.pipeline is None:
                    self._initialize()
                chunks = preprocess_audio(
                    audio,
                    chunk_length=self.pipeline.get_chunk_length(),
                    max_duration=30,
                )
                results = []
                deadline = time.monotonic() + self.timeout
                for index, chunk in enumerate(chunks):
                    started = time.monotonic()
                    self.pipeline.send_data(
                        np.ascontiguousarray(chunk, dtype=np.float32)
                    )
                    while True:
                        try:
                            text = self.pipeline._results_q.get(timeout=0.5)
                            break
                        except queue.Empty:
                            if not self.pipeline._thread.is_alive():
                                raise RuntimeError(
                                    "Whisper native inference thread exited"
                                ) from None
                            if time.monotonic() >= deadline:
                                raise TimeoutError(
                                    "Whisper request exceeded the inference timeout"
                                ) from None
                    results.append(
                        {
                            "chunk": index,
                            "elapsed_seconds": round(time.monotonic() - started, 3),
                            "text": text,
                        }
                    )
                return {
                    "text": " ".join(item["text"] for item in results).strip(),
                    "chunks": results,
                }
            except (OSError, ValueError, RuntimeError, TimeoutError, HailoRTException):
                self.failed = True
                self._close()
                raise RuntimeError(
                    "Whisper native pipeline failed; restart the client"
                ) from None
        finally:
            self.lock.release()

    def _close(self):
        if self.pipeline is not None:
            self.pipeline.stop()
            if self.pipeline._thread.is_alive():
                self.failed = True
                raise RuntimeError(
                    "Whisper native client did not stop within 15 seconds"
                )
            self.pipeline = None

    def close(self):
        """Finish the active bounded request before releasing native handles."""
        with self.lock:
            self._close()
