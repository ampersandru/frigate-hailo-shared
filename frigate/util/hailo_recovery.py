"""Service epochs and bounded recovery history shared by Hailo clients."""

import json
import os
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

from frigate.util.hailo_diagnostics import ModelDiagnostics


class ServiceSessionError(RuntimeError):
    """The service identity is unavailable or no longer matches this session."""


def read_generation():
    """Read an explicitly configured epoch without creating native SDK resources."""
    file = os.environ.get("HAILO_MPS_GENERATION_FILE")
    url = os.environ.get("HAILO_MPS_GENERATION_URL")
    if file and url:
        raise ValueError("Choose one Hailo service generation source")
    if not file and not url:
        return None
    try:
        if file:
            with Path(file).open() as source:
                generation = source.read(33).strip()
        else:
            request = urllib.request.Request(url)
            token = os.environ.get("HAILO_DASHBOARD_TOKEN")
            if token:
                request.add_header("Authorization", "Bearer " + token)
            with urllib.request.urlopen(request, timeout=1) as response:
                payload = response.read(262145)
            if len(payload) > 262144:
                raise ValueError("Hailo service status exceeds size limit")
            generation = json.loads(payload)["generation"]
        if (
            not isinstance(generation, str)
            or len(generation) != 32
            or any(char not in "0123456789abcdef" for char in generation)
        ):
            raise ValueError("Invalid Hailo service generation")
        return generation
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ServiceSessionError("Cannot verify Hailo service generation") from error


class ServiceGeneration:
    """A generation is captured once; any mismatch permanently invalidates it."""

    def __init__(self):
        self.value = read_generation()
        self.failed = False

    def check(self):
        """Never accept a new daemon as the owner of existing native handles."""
        if self.failed:
            raise ServiceSessionError("Hailo session is already invalid")
        try:
            current = read_generation()
            if current != self.value:
                raise ServiceSessionError("Hailo service generation changed")
        except RuntimeError:
            self.failed = True
            raise


class ServiceWatcher:
    """Poll epochs outside detector inference threads, including when idle."""

    def __init__(self, on_lost, interval=1.0):
        self.session = ServiceGeneration()
        self.on_lost = on_lost
        self.stop = threading.Event()
        self.interval = interval
        self.thread = None
        if self.session.value is not None:
            self.thread = threading.Thread(
                target=self._watch, daemon=True, name="hailo-generation"
            )
            self.thread.start()

    def _watch(self):
        while not self.stop.wait(self.interval):
            try:
                self.session.check()
            except RuntimeError as error:
                self.on_lost(error)
                return

    def check(self, force=False):
        """Hot paths read a flag; setup and cleanup can force an epoch check."""
        if self.session.failed:
            raise ServiceSessionError("Hailo service session is stale")
        if force:
            self.session.check()

    def close(self):
        """Stop polling without touching native resources."""
        self.stop.set()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.2)


class RecoveryBudget:
    """Per-model circuit breaker and a small history, with no tensors or identities."""

    def __init__(self, kind, path):
        self.limit = int(os.environ.get("HAILO_MPS_RECOVERY_LIMIT", "3"))
        self.window = float(os.environ.get("HAILO_MPS_RECOVERY_WINDOW_SECONDS", "900"))
        self.cooldown = float(
            os.environ.get("HAILO_MPS_RECOVERY_COOLDOWN_SECONDS", "300")
        )
        if (
            not 1 <= self.limit <= 100
            or not 1 <= self.window <= 86400
            or not 5 <= self.cooldown <= 3600
        ):
            raise ValueError("Invalid Hailo recovery circuit-breaker limits")
        self.failures = deque(maxlen=100)
        self.history = deque(maxlen=10)
        self.starts = 0
        self.diagnostics = ModelDiagnostics("recovery", path)
        self.kind = kind
        self.publish("starting")

    def publish(self, state, retry_seconds=0):
        """Expose waiting and failure history independently of successful model calls."""
        self.diagnostics.details = {
            "model_kind": self.kind,
            "state": state,
            "starts": self.starts,
            "recent_failures": list(self.history),
            "retry_at": time.time() + retry_seconds if retry_seconds else None,
        }
        self.diagnostics.publish(force=True)

    def ready(self):
        """A new child configured successfully; retain earlier failure history."""
        self.starts += 1
        self.publish("ready")

    def failed(self, reason):
        """Return a retry delay, extending repeated failures into a circuit cooldown."""
        now = time.monotonic()
        self.failures.append(now)
        self.history.append({"reason": reason, "timestamp": time.time()})
        repeated = (
            sum(now - when <= self.window for when in self.failures) >= self.limit
        )
        delay = self.cooldown if repeated else 5
        self.publish("cooldown" if repeated else "backoff", delay)
        return delay

    def close(self):
        """Close the diagnostic owner without changing any native session."""
        self.publish("closed")
        self.diagnostics.close()
