"""Supervise the unchanged native daemon and an optional read-only dashboard."""

import logging
import os
import signal
import subprocess
import threading

import psutil

from frigate.util.hailo_service import parse_service_address


def main():
    address = os.environ.get("HAILORT_SERVICE_ADDRESS", "0.0.0.0:50051")
    parse_service_address(address)
    os.environ["HAILORT_SERVICE_ADDRESS"] = address
    os.environ["HAILO_SERVICE_SHARED_MEMORY_OFF"] = "1"
    command = ["/opt/hailort-mps/bin/hailort_service", "standalone"]
    if os.environ.get("HAILO_DASHBOARD_ENABLED") != "1":
        os.execv(command[0], command)
    from dashboard.server import State, make_server, sensor_loop

    state = State()
    try:
        server = make_server(
            state,
            os.environ.get("HAILO_DASHBOARD_TOKEN", ""),
            allow_unauthenticated=os.environ.get(
                "HAILO_DASHBOARD_ALLOW_UNAUTHENTICATED"
            )
            == "1",
        )
    except ValueError:
        logging.getLogger(__name__).warning(
            "Dashboard disabled: configure a token of at least 16 characters or explicitly allow unauthenticated access"
        )
        os.execv(command[0], command)
    stop = threading.Event()
    child = subprocess.Popen(command)
    state.daemon = psutil.Process(child.pid)
    state.daemon.cpu_percent()

    def terminate(*_):
        stop.set()
        if child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if os.environ.get("HAILO_DASHBOARD_SENSORS", "1") == "1":
        threading.Thread(target=sensor_loop, args=(state, stop), daemon=True).start()
    try:
        while child.poll() is None:
            if stop.wait(0.5):
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                break
        result = child.wait()
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    raise SystemExit(result if result >= 0 else 128 - result)


if __name__ == "__main__":
    main()
