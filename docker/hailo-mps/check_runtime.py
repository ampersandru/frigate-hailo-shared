"""Check the service-enabled library is selected without opening any device."""

import ctypes
from pathlib import Path

ctypes.CDLL("libhailort.so.4.21.0")
maps = Path("/proc/self/maps").read_text()
if "/opt/hailort-mps/lib/libhailort.so.4.21.0" not in maps:
    raise SystemExit("The service-enabled HailoRT library is not selected")
if not Path("/opt/hailort-mps/bin/hailort_service").is_file():
    raise SystemExit("HailoRT service executable is missing")
print("Service-enabled HailoRT runtime selected; hardware inference is not tested")
