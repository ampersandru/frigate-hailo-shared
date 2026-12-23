"""Exercise the real daemon's keepalive with a process-local clock shim, no Hailo."""

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

ADDRESS = "127.0.0.1:50051"


def rpc(method, body):
    """Send a framed protobuf and require a successful gRPC trailer."""
    request = b"\0" + len(body).to_bytes(4, "big") + body
    response = subprocess.run(
        [
            "curl",
            "--silent",
            "--show-error",
            "--noproxy",
            "*",
            "--http2-prior-knowledge",
            "--max-time",
            "1",
            "--header",
            "content-type: application/grpc",
            "--header",
            "te: trailers",
            "--data-binary",
            "@-",
            "--output",
            os.devnull,
            "--dump-header",
            "-",
            f"http://{ADDRESS}/ProtoHailoRtRpc/{method}",
        ],
        input=request,
        capture_output=True,
        timeout=2,
        check=False,
    )
    return (
        response.returncode == 0
        and re.search(rb"(?:^|\r?\n)grpc-status: 0\r?\n", response.stdout) is not None
    )


def heartbeat(pid):
    """The test uses small IDs, so a two-byte protobuf varint is sufficient."""
    return rpc("client_keep_alive", bytes((8, pid % 128 + 128, pid // 128)))


def main():
    """The parent clock stays untouched; only the test daemon gets LD_PRELOAD."""
    with tempfile.TemporaryDirectory(prefix="hailort-clock-") as directory:
        root = Path(directory)
        offset = root / "offset"
        offset.write_text("0")
        logfile = root / "daemon.log"
        with logfile.open("wb") as output:
            process = subprocess.Popen(
                ["/opt/hailort-mps/bin/hailort_service", "standalone"],
                env={
                    **os.environ,
                    "HAILORT_SERVICE_ADDRESS": ADDRESS,
                    "LD_PRELOAD": "/opt/clock-test/clock_step.so",
                    "CLOCK_STEP_FILE": str(offset),
                },
                stdout=output,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 20
                while not rpc("get_service_version", b""):
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("Test daemon did not become ready")
                    time.sleep(0.2)

                def removed():
                    return re.findall(
                        r"Client disconnected, pid: (\d+)",
                        logfile.read_text(errors="replace"),
                    )

                def pump(seconds, pids):
                    until = time.monotonic() + seconds
                    while time.monotonic() < until:
                        for pid in pids:
                            if not heartbeat(pid):
                                raise RuntimeError("Test heartbeat failed")
                        time.sleep(0.15)

                first, second = 805, 5253
                pump(2, (first, second))
                if removed():
                    raise RuntimeError("Active client removed before clock step")
                for step in (10, 0):
                    # A step follows a heartbeat, before the next periodic check.
                    if not heartbeat(first) or not heartbeat(second):
                        raise RuntimeError("Test heartbeat failed before step")
                    offset.write_text(str(step))
                    # Let the daemon's periodic expiry check observe the step
                    # before a new heartbeat overwrites the old timestamp.
                    time.sleep(1.5)
                    pump(5, (first, second))
                    if removed():
                        raise RuntimeError(
                            f"Active client removed after clock step {step}"
                        )
                pump(7, (first,))
                if removed() != [str(second)]:
                    raise RuntimeError(
                        f"Only the inactive client should expire; got {removed()}"
                    )
                print(
                    "PASS: active clients survive clock steps; inactive client is reclaimed"
                )
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                print(logfile.read_text(errors="replace"))


if __name__ == "__main__":
    main()
