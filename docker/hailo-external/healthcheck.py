"""Container readiness checks TCP only and does not allocate a model."""

import os

from frigate.util.hailo_service import service_reachable

raise SystemExit(
    0
    if service_reachable(os.environ.get("HAILORT_HEALTH_ADDRESS", "127.0.0.1:50051"))
    else 1
)
