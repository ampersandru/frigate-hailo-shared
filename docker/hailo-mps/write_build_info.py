"""Record declared revision plus source hashes for an auditable image build."""

import hashlib
import json
import os
from pathlib import Path

root = Path("/opt/frigate")
files = [
    "frigate/util/hailo_mps.py",
    "frigate/util/hailo_recovery.py",
    "frigate/util/hailo_isolation.py",
    "frigate/util/hailo_telemetry.py",
    "frigate/object_detection/base.py",
    "frigate/comms/object_detector_signaler.py",
    "docker/hailo-external/dashboard/server.py",
    "frigate/util/hailo_service.py",
    "frigate/config/network.py",
    "docker/hailo-external/launch_frigate.py",
    "docker/hailo-external/frigate.run",
    "frigate/util/hailo_diagnostics.py",
    "frigate/util/hailo_face.py",
    "frigate/util/hailo_models.py",
    "frigate/data_processing/common/face/hailo.py",
    "frigate/data_processing/real_time/face.py",
    "frigate/data_processing/real_time/bird.py",
    "frigate/detectors/plugins/hailo8l.py",
    "frigate/config/classification.py",
    "frigate/config/config.py",
]
info = {
    "source_revision": os.environ.get("FRIGATE_MPS_REVISION", "unknown"),
    "build_notes": os.environ.get("FRIGATE_MPS_BUILD_NOTES", ""),
    "hailort": json.loads(Path("/opt/hailort-mps/share/build-info.json").read_text()),
    "source_sha256": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    },
}
(root / "docker/hailo-mps/build-info.json").write_text(
    json.dumps(info, indent=2) + "\n"
)
