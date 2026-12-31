"""Bounded, best-effort diagnostics from native MPS clients, without device probes."""

import importlib.metadata
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from functools import lru_cache
from pathlib import Path

import psutil

from frigate.util.hailo_service import parse_service_address, service_reachable

logger = logging.getLogger(__name__)


def report_hailo_device(path: str, kind: str) -> None:
    """Publish configured enrichment placement to the beta's runtime registry."""
    import sys

    registry = sys.modules.get("frigate.detectors.detection_runners")
    model_type = {
        "embedding": "arcface",
        "bird": "hailo_bird",
        "lpr": "hailo_lprnet",
        "lpr_ppocr": "hailo_ppocr",
        "semantic_image": "hailo_clip",
        "semantic_text": "hailo_clip",
    }.get(kind)
    if registry is not None and model_type is not None:
        registry.record_loaded_device(str(path), model_type, "Hailo MPS")


METRICS_DIR = Path("/dev/shm/frigate-hailo-mps")


def latency_sample(calls) -> dict:
    """Nearest-rank percentiles of the bounded successful-call tail, not an interval benchmark."""
    successful = [call for call in calls if call.get("success")]
    values = sorted(call["duration_ms"] for call in successful)
    return {
        "count": len(values),
        "p50_ms": values[math.ceil(len(values) * 0.5) - 1] if values else None,
        "p95_ms": values[math.ceil(len(values) * 0.95) - 1] if values else None,
        "first_timestamp": min(
            (call["timestamp"] for call in successful), default=None
        ),
        "last_timestamp": max((call["timestamp"] for call in successful), default=None),
    }


def diagnostic_model_name(kind: str, path: str) -> str:
    """Use a cached Frigate+ name without exposing its opaque model identifier."""
    filename = Path(path).name
    if kind != "object" or not (
        path.startswith("plus://")
        or re.fullmatch(r"[0-9a-fA-F]{32}(?:\.hef)?", filename)
    ):
        return filename
    if not path.startswith("plus://"):
        metadata = Path(f"{path}.json")
        try:
            if metadata.stat().st_size <= 262144:
                info = json.loads(metadata.read_text(encoding="utf-8"))
                name = info.get("name") if isinstance(info, dict) else None
                if (
                    isinstance(name, str)
                    and 0 < len(name.strip()) <= 120
                    and all(character.isprintable() for character in name)
                    and not re.fullmatch(r"[0-9a-fA-F]{32}", name.strip())
                ):
                    return name.strip()
        except (OSError, ValueError):
            pass
    return "Frigate+ Object Model"


class ModelDiagnostics:
    """Publish small atomic snapshots at most once per second per model client."""

    def __init__(self, kind: str, path: str, directory: Path | None = None):
        self.pid = os.getpid()
        try:
            self.started = psutil.Process(self.pid).create_time()
        except psutil.Error:
            self.started = time.time()
        self.path = (directory or METRICS_DIR) / f"{self.pid}-{uuid.uuid4().hex}.json"
        self.kind = kind
        self.model = diagnostic_model_name(kind, path)
        self.loaded = False
        self.completed = 0
        self.errors = 0
        self.last_ms = None
        self.total_success_ms = 0.0
        self.calls = deque(maxlen=60)
        self.recent_calls = deque(maxlen=32)
        self.published = 0.0
        self.lock = threading.RLock()
        self.timer = None
        self.closed = False
        self.details = {}
        self.publish(force=True)

    def record(self, elapsed: float, success: bool, *, metadata: dict | None = None):
        """Count SDK submissions and include host/service wait in duration."""
        with self.lock:
            self._record(elapsed, success, metadata)

    def _record(self, elapsed: float, success: bool, metadata: dict | None = None):
        if self.closed:
            return
        self.recent_calls.append(
            {
                "timestamp": time.time(),
                "duration_ms": round(elapsed * 1000, 3),
                "success": bool(success),
                "async_mode": (metadata or {}).get("async_mode"),
                "batch_limit": (metadata or {}).get("batch_limit"),
                "in_flight_at_submit": (metadata or {}).get("in_flight_at_submit"),
                "actual_batch_size": None,
            }
        )
        if success:
            self.completed += 1
            self.total_success_ms += elapsed * 1000
            self.last_ms = round(elapsed * 1000, 3)
            second = int(time.time())
            if self.calls and self.calls[-1][0] == second:
                self.calls[-1][1] += 1
            else:
                self.calls.append([second, 1])
        else:
            self.errors += 1
        self.publish(force=not success)

    def publish(self, force: bool = False):
        """Never let optional diagnostics prevent inference."""
        with self.lock:
            self._publish(force)

    def _publish(self, force: bool):
        if os.getpid() != self.pid:
            return
        now = time.monotonic()
        if not force and now - self.published < 1:
            if self.timer is None:
                self.timer = threading.Timer(1, self._flush)
                self.timer.daemon = True
                try:
                    self.timer.start()
                except RuntimeError:
                    self.timer = None
            return
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        self.published = now
        temporary = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary.write_text(
                json.dumps(
                    {
                        "service": os.environ.get("HAILO_CLIENT_NAME", "frigate"),
                        "recent_calls": list(self.recent_calls),
                        "latency_sample": latency_sample(self.recent_calls),
                        "pid": self.pid,
                        "client_id": self.path.stem,
                        "process_started": self.started,
                        "kind": self.kind,
                        "model": self.model,
                        "loaded": self.loaded,
                        "completed": self.completed,
                        "average_call_ms": round(
                            self.total_success_ms / self.completed, 3
                        )
                        if self.completed
                        else None,
                        "errors": self.errors,
                        "last_call_ms": self.last_ms,
                        "calls": list(self.calls),
                        "updated": time.time(),
                        "details": self.details,
                    }
                ),
                encoding="utf-8",
            )
            temporary.replace(self.path)
            from frigate.util.hailo_telemetry import publish

            publish(json.loads(self.path.read_text(encoding="utf-8")))
        except OSError:
            logger.debug("Unable to publish Hailo diagnostics", exc_info=True)

    def _flush(self):
        """Flush the final burst count even when a model becomes idle."""
        with self.lock:
            self.timer = None
            if not self.closed:
                self._publish(True)

    def close(self):
        """Publish the last counters and mark this configured client closed."""
        with self.lock:
            self.closed = True
            self.loaded = False
            self.publish(force=True)


class FaceDiagnostics(ModelDiagnostics):
    """Separate CPU/pipeline stages from native model-call counters."""

    def __init__(self):
        super().__init__("face_pipeline", "face_pipeline")
        self.loaded = True

    def stage(self, name: str, elapsed: float):
        """Publish a named stage without capturing images, vectors or identities."""
        with self.lock:
            previous = self.details.get(name, {})
            self.details[name] = {
                "last_ms": round(elapsed * 1000, 3),
                "count": previous.get("count", 0) + 1,
            }
            self.publish()

    def gallery(self, size: int, building: bool):
        """Expose cold-gallery work without disclosing enrolled identities."""
        with self.lock:
            self.details["gallery"] = {"size": size, "building": building}
            self.publish()


@lru_cache(maxsize=1)
def build_info() -> dict:
    """Read the image's build-time source inventory, not the upstream version label."""
    try:
        return json.loads(
            Path("/opt/frigate/docker/hailo-mps/build-info.json").read_text()
        )
    except (OSError, ValueError):
        return {"source_revision": os.environ.get("FRIGATE_MPS_REVISION", "unknown")}


def collect_diagnostics(directory: Path | None = None) -> dict:
    """Read model telemetry and vendor daemon state without opening Hailo devices."""
    now = time.time()
    models = []
    for path in list((directory or METRICS_DIR).glob("*.json"))[:4096]:
        try:
            if path.stat().st_size > 16384:
                continue
            row = json.loads(path.read_text(encoding="utf-8"))
            process = psutil.Process(int(row["pid"]))
            if abs(process.create_time() - row["process_started"]) > 0.01:
                path.unlink(missing_ok=True)
                continue
            row["calls_per_second"] = round(
                sum(
                    count
                    for second, count in row.pop("calls")
                    if now - 60 < second <= now
                )
                / min(60, max(1, now - row["process_started"])),
                2,
            )
            row["snapshot_age_seconds"] = round(max(0, now - row["updated"]), 1)
            active = row.get("details", {}).get("active_call_started")
            row["inference_stalled"] = (
                isinstance(active, (int, float)) and now - active > 5
            )
            models.append(row)
        except psutil.NoSuchProcess:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        except (OSError, ValueError, TypeError, KeyError, psutil.Error):
            continue
    service = None
    for process in psutil.process_iter(
        ["pid", "name", "exe", "create_time", "memory_info"]
    ):
        try:
            executable = Path(process.info["exe"] or "").name
            if executable == "hailort_service":
                memory = process.info["memory_info"]
                service = {
                    "pid": process.pid,
                    "uptime_seconds": round(max(0, now - process.info["create_time"])),
                    "memory_mb": round(memory.rss / 1048576, 1) if memory else None,
                }
                break
        except (psutil.Error, TypeError):
            continue
    try:
        version = importlib.metadata.version("hailort")
    except importlib.metadata.PackageNotFoundError:
        version = None
    address = os.environ.get("HAILORT_SERVICE_ADDRESS")
    connection = {
        "mode": "local",
        "address": "unix:///tmp/hailort_uds.sock",
        "reachable": None,
    }
    if address:
        try:
            parse_service_address(address)
            connection = {
                "mode": "tcp",
                "address": address,
                "reachable": service_reachable(address, timeout=0.2),
            }
        except ValueError:
            connection = {"mode": "tcp", "address": None, "reachable": False}
    return {
        "connection": connection,
        "build": build_info(),
        "runtime_version": version,
        "service": service,
        "models": sorted(
            [row for row in models if row["kind"] not in ("face_pipeline", "recovery")],
            key=lambda row: (row["kind"], row["pid"], row["model"]),
        ),
        "face_pipeline": [row for row in models if row["kind"] == "face_pipeline"],
        "recovery": [row for row in models if row["kind"] == "recovery"],
    }
