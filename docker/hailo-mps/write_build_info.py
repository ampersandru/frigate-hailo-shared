"""Record declared revision plus source hashes for an auditable image build."""

import hashlib
import json
import os
from pathlib import Path

root = Path("/opt/frigate")
files = [
    "docker/hailo-mps/service_event.py",
    "docker/hailo-mps/rootfs/etc/s6-overlay/s6-rc.d/hailort/run",
    "docker/hailo-mps/rootfs/etc/s6-overlay/s6-rc.d/hailort/finish",
    "docker/hailo-mps/rootfs/etc/s6-overlay/s6-rc.d/hailort-log/run",
    "frigate/util/hailo_mps.py",
    "frigate/util/hailo_diagnostics.py",
    "frigate/util/hailo_face.py",
    "frigate/util/hailo_models.py",
    "frigate/util/hailo_lpr.py",
    "frigate/data_processing/common/license_plate/model.py",
    "frigate/data_processing/common/license_plate/mixin.py",
    "frigate/data_processing/real_time/license_plate.py",
    "frigate/data_processing/post/license_plate.py",
    "frigate/embeddings/maintainer.py",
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
    "source_sha256": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    },
}
(root / "docker/hailo-mps/build-info.json").write_text(
    json.dumps(info, indent=2) + "\n"
)
