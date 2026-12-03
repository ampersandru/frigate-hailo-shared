"""Record daemon lifecycle evidence independently of transient Docker logs."""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path


def record_event(
    event,
    directory,
    state_path,
    pid=None,
    mode=None,
    exit_code=None,
    signal=None,
    limit=1000000,
):
    """Persist bounded start/finish records; always also emit the record to stdout."""
    row = {
        "event": event,
        "utc": datetime.now(UTC).isoformat(),
        "unix_time": time.time(),
        "source_revision": os.environ.get("FRIGATE_MPS_REVISION", "unknown"),
    }
    try:
        row["memory_events"] = {
            key: int(value)
            for key, value in (
                line.split()
                for line in Path("/sys/fs/cgroup/memory.events")
                .read_text()
                .splitlines()
            )
        }
    except (OSError, ValueError):
        row["memory_events"] = None
    if event == "start":
        row.update(instance=uuid.uuid4().hex, pid=pid, mode=mode)
        state = {key: row[key] for key in ("instance", "pid", "mode")}
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state), encoding="utf-8")
        except OSError as error:
            row["state_write_error"] = str(error)
    else:
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            row.update({key: state[key] for key in ("instance", "pid", "mode")})
        except (OSError, ValueError, KeyError, TypeError):
            row["instance"] = None
        row["exit_code_raw"] = exit_code
        # s6's second argument is meaningful only for a signaled exit (256).
        row["signal"] = signal if exit_code == 256 else None
    serialized = json.dumps(row, sort_keys=True)
    print("HAILO_SERVICE_EVENT " + serialized, flush=True)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "events.jsonl"
        if target.exists() and target.stat().st_size >= limit:
            target.replace(directory / "events.previous.jsonl")
        with target.open("a", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except OSError as error:
        print(
            f"Unable to persist Hailo service event: {error}",
            file=sys.stderr,
            flush=True,
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", choices=("start", "finish"))
    parser.add_argument("--pid", type=int)
    parser.add_argument("--mode", choices=("bundled", "external_wait"))
    parser.add_argument("--exit-code", type=int)
    parser.add_argument("--signal", type=int)
    args = parser.parse_args()
    record_event(
        args.event,
        Path(os.environ.get("HAILO_MPS_LOG_DIR", "/config/hailo-diagnostics/service")),
        Path("/run/hailort-diagnostic-instance.json"),
        pid=args.pid,
        mode=args.mode,
        exit_code=args.exit_code,
        signal=args.signal,
    )


if __name__ == "__main__":
    main()
