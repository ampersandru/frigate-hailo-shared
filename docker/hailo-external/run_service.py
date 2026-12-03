"""Run the unmodified vendor daemon in foreground with a native TCP listener."""

import os

from frigate.util.hailo_service import parse_service_address

address = os.environ.get("HAILORT_SERVICE_ADDRESS", "0.0.0.0:50051")
parse_service_address(address)
os.environ["HAILORT_SERVICE_ADDRESS"] = address
os.environ["HAILO_SERVICE_SHARED_MEMORY_OFF"] = "1"
os.execv("/opt/hailort-mps/bin/hailort_service", ["hailort_service", "standalone"])
