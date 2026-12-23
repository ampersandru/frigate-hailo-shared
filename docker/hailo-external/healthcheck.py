"""Container readiness checks the vendor version RPC without allocating a model."""

import os

from frigate.util.hailo_service import service_responsive

raise SystemExit(
    0
    if service_responsive(os.environ.get("HAILORT_HEALTH_ADDRESS", "127.0.0.1:50051"))
    else 1
)
