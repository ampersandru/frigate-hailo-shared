"""Read-only service dashboard and bounded instrumented-client snapshot receiver."""

import hmac
import importlib.metadata
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

logger = logging.getLogger(__name__)

MAX_BODY = 65536


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.clients = OrderedDict()
        self.daemon = None
        self.sensors = {"available": False, "reason": "No sample yet"}
        self.started = time.time()
        self.generation = uuid.uuid4().hex
        try:
            runtime = importlib.metadata.version("hailort")
        except importlib.metadata.PackageNotFoundError:
            runtime = None
        try:
            driver = Path("/sys/module/hailo_pci/version").read_text().strip()
        except OSError:
            driver = None
        self.versions = {"hailort": runtime, "driver": driver}
        try:
            self.vendor = json.loads(
                Path("/opt/hailort-mps/share/build-info.json").read_text()
            )
        except (OSError, ValueError):
            self.vendor = {"keepalive_patch": "unknown"}

    def ingest(self, payload):
        """Whitelist fields and bound memory, including clients that disappear."""
        if not isinstance(payload, dict):
            raise TypeError("Expected object")
        row = {}
        for key in ("client_id", "service", "kind", "model"):
            value = payload.get(key)
            if not isinstance(value, str) or not value or len(value) > 200:
                raise ValueError("Invalid client metadata")
            row[key] = value
        # Older clients publish the Frigate+ cache identifier as the model name.
        if row["kind"] == "object" and (
            row["model"].startswith("plus://")
            or re.fullmatch(r"[0-9a-fA-F]{32}(?:\.hef)?", row["model"])
        ):
            row["model"] = "Frigate+ Object Model"
        for key in ("completed", "errors", "pid"):
            value = payload.get(key)
            if type(value) is not int or not 0 <= value <= 2**63 - 1:
                raise ValueError("Invalid counter")
            row[key] = value
        row["loaded"] = payload.get("loaded") is True
        average = payload.get("average_call_ms")
        if average is not None and (
            type(average) not in (int, float)
            or not math.isfinite(average)
            or average < 0
        ):
            raise ValueError("Invalid average call duration")
        row["average_call_ms"] = average if row["completed"] else None
        details = payload.get("details", {})
        if not isinstance(details, dict):
            raise ValueError("Invalid client details")
        if row["kind"] == "recovery":
            state = details.get("state")
            if state not in ("starting", "ready", "backoff", "cooldown", "closed"):
                raise ValueError("Invalid recovery state")
            starts = details.get("starts")
            if type(starts) is not int or not 0 <= starts <= 2**63 - 1:
                raise ValueError("Invalid recovery count")
            model_kind = details.get("model_kind")
            if not isinstance(model_kind, str) or not 0 < len(model_kind) <= 64:
                raise ValueError("Invalid recovery model kind")
            retry = details.get("retry_at")
            if retry is not None and (
                type(retry) not in (int, float) or not math.isfinite(retry) or retry < 0
            ):
                raise ValueError("Invalid recovery deadline")
            history = details.get("recent_failures", [])
            if not isinstance(history, list) or len(history) > 10:
                raise ValueError("Invalid recovery history")
            clean_history = []
            for failure in history:
                if not isinstance(failure, dict) or failure.get("reason") not in (
                    "initialization_failed",
                    "generation_unavailable",
                    "generation_changed",
                    "session_failed",
                    "deadline_exceeded",
                ):
                    raise ValueError("Invalid recovery reason")
                timestamp = failure.get("timestamp")
                if (
                    type(timestamp) not in (int, float)
                    or not math.isfinite(timestamp)
                    or timestamp < 0
                ):
                    raise ValueError("Invalid recovery timestamp")
                clean_history.append(
                    {"reason": failure["reason"], "timestamp": timestamp}
                )
            row["details"] = {
                "state": state,
                "starts": starts,
                "model_kind": model_kind,
                "retry_at": retry,
                "recent_failures": clean_history,
            }
        events = payload.get("recent_calls", [])
        if not isinstance(events, list) or len(events) > 32:
            raise ValueError("Invalid recent calls")
        row["recent_calls"] = []
        for event in events:
            if not isinstance(event, dict):
                raise TypeError("Invalid call")
            clean = {}
            for key in ("timestamp", "duration_ms"):
                value = event.get(key)
                if (
                    type(value) not in (float, int)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("Invalid call timing")
                clean[key] = value
            clean["success"] = event.get("success") is True
            mode = event.get("async_mode")
            clean["async_mode"] = mode if type(mode) is bool else None
            for key in ("batch_limit", "in_flight_at_submit"):
                value = event.get(key)
                if value is not None and (
                    type(value) is not int or not 1 <= value <= 64
                ):
                    raise ValueError("Invalid pipeline metadata")
                clean[key] = value
            # Native completion callbacks do not expose the actual hardware burst.
            clean["actual_batch_size"] = None
            row["recent_calls"].append(clean)
        row["received_at"] = time.time()
        with self.lock:
            self.clients[row["client_id"]] = row
            self.clients.move_to_end(row["client_id"])
            while len(self.clients) > 128:
                self.clients.popitem(last=False)

    def snapshot(self):
        """CPU/RSS belong to service processes, not the accelerator itself."""
        now = time.time()
        with self.lock:
            rows = [
                dict(row, stale=now - row["received_at"] > 10)
                for row in self.clients.values()
            ]
            sensors = dict(self.sensors)
        process = None
        try:
            if self.daemon:
                process = {
                    "pid": self.daemon.pid,
                    "rss_bytes": self.daemon.memory_info().rss,
                    "cpu_percent": self.daemon.cpu_percent(),
                }
        except psutil.Error:
            pass
        calls = [
            dict(
                event,
                service=row["service"],
                model=row["model"],
                kind=row["kind"],
                client_id=row["client_id"],
            )
            for row in rows
            for event in row["recent_calls"]
        ]
        calls.sort(key=lambda event: event["timestamp"], reverse=True)
        return {
            "versions": self.versions,
            "vendor": self.vendor,
            "generation": self.generation,
            "uptime_s": now - self.started,
            "daemon": process,
            "sensors": sensors,
            "host_cpu_percent": psutil.cpu_percent(),
            "host_memory": psutil.virtual_memory()._asdict(),
            "clients": [row for row in rows if row["kind"] != "recovery"],
            "recoveries": [row for row in rows if row["kind"] == "recovery"],
            "recent_calls": calls[:200],
            "coverage": "Instrumented clients only; recent calls are a bounded tail, not a complete audit. Durations include client and scheduler wait.",
        }


def sensor_loop(state, stop):
    """Optional local control sampling; never allocate an inference VDevice."""
    while not stop.wait(10):
        sample = {
            "available": False,
            "reason": "Local control unavailable",
            "sampled_at": time.time(),
        }
        try:
            from hailo_platform import Device

            devices = Device.scan()
            if devices:
                with Device(devices[0]) as device:
                    temp = device.control.get_chip_temperature()
                    sample = {
                        "available": True,
                        "temperature_c": temp.ts0_temperature,
                        "temperature_2_c": getattr(temp, "ts1_temperature", None),
                        "identity": str(device.control.identify()),
                        "sampled_at": time.time(),
                        "core_power_w": None,
                    }
        except Exception:  # noqa: BLE001 - SDK availability/control errors are optional
            logger.debug("Local Hailo control sensors unavailable")
        with state.lock:
            state.sensors = sample


def make_server(
    state, token, address=("0.0.0.0", 8080), *, allow_unauthenticated=False
):
    if (token and len(token) < 16) or (not token and not allow_unauthenticated):
        raise ValueError("Set HAILO_DASHBOARD_TOKEN to at least 16 characters")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Do not log request headers, bodies or credentials.

        def respond(self, status, payload, content_type="application/json"):
            data = (
                payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            if not token and allow_unauthenticated:
                return True
            return hmac.compare_digest(
                self.headers.get("Authorization", ""), "Bearer " + token
            )

        def do_GET(self):
            static = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript"),
                "/graphs.js": ("graphs.js", "text/javascript"),
                "/style.css": ("style.css", "text/css"),
            }
            if self.path in static:
                name, mime = static[self.path]
                return self.respond(
                    200, (Path(__file__).parent / name).read_bytes(), mime
                )
            if self.path == "/api/auth":
                return self.respond(200, {"authentication_required": bool(token)})
            if self.path == "/api/generation":
                if not self.authorized():
                    return self.respond(401, {"error": "Unauthorized"})
                return self.respond(200, {"generation": state.generation})
            if self.path == "/api/status":
                if not self.authorized():
                    return self.respond(401, {"error": "Unauthorized"})
                return self.respond(200, state.snapshot())
            self.respond(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/clients":
                return self.respond(404, {"error": "Not found"})
            if not self.authorized():
                self.close_connection = True
                return self.respond(401, {"error": "Unauthorized"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    self.close_connection = True
                    return self.respond(413, {"error": "Payload too large or missing"})
                state.ingest(json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, RecursionError):
                return self.respond(400, {"error": "Invalid snapshot"})
            self.respond(200, {"ok": True})

        def setup(self):
            super().setup()
            self.connection.settimeout(3)

    return ThreadingHTTPServer(address, Handler)
