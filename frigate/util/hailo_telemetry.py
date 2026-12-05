"""Bounded optional client telemetry; never issue network I/O on inference threads."""

import json
import logging
import os
import queue
import threading
import urllib.request

logger = logging.getLogger(__name__)

_pending = queue.Queue(maxsize=32)
_lock = threading.Lock()
_started = False


def _worker():
    while True:
        body, address, token = _pending.get()
        try:
            request = urllib.request.Request(
                address.rstrip("/") + "/api/clients",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + token,
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=1) as response:
                response.read(256)
        except (OSError, ValueError):
            logger.debug("Hailo telemetry endpoint unavailable")
        finally:
            _pending.task_done()


def publish(snapshot):
    """Drop snapshots under backpressure; no tensors, audio, names or credentials."""
    global _started
    address = os.environ.get("HAILO_TELEMETRY_URL", "")
    token = os.environ.get("HAILO_DASHBOARD_TOKEN", "")
    if not address or (
        not token and os.environ.get("HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED") != "1"
    ):
        return
    try:
        body = json.dumps(snapshot, allow_nan=False).encode()
        if len(body) > 65536:
            return
        with _lock:
            if not _started:
                threading.Thread(
                    target=_worker, daemon=True, name="hailo-telemetry"
                ).start()
                _started = True
        _pending.put_nowait((body, address, token))
    except (queue.Full, RuntimeError, TypeError, ValueError):
        logger.debug("Hailo telemetry snapshot dropped")
