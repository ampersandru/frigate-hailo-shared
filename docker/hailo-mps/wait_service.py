"""Wait for the vendor Unix socket before Frigate starts its Hailo clients."""

import socket
import time

deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(1)
            client.connect("/tmp/hailort_uds.sock")
        break
    except OSError:
        time.sleep(0.2)
else:
    raise SystemExit("HailoRT service socket did not become ready within 30 seconds")
