"""Wait for the configured vendor TCP endpoint or bundled Unix socket."""

import os
import socket
import sys
import time
from pathlib import Path

# This script also runs directly from s6, outside the package working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from frigate.util.hailo_service import service_reachable

deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        address = os.environ.get("HAILORT_SERVICE_ADDRESS")
        if address:
            if not service_reachable(address):
                raise OSError("HailoRT TCP endpoint is not ready")
        else:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(1)
                client.connect("/tmp/hailort_uds.sock")
        break
    except OSError:
        time.sleep(0.2)
else:
    raise SystemExit(
        "HailoRT service endpoint did not become reachable within 30 seconds"
    )
