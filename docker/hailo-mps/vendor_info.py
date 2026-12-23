"""Write the exact downstream daemon patch into installed build provenance."""

import hashlib
import json
import sys
from pathlib import Path


def main():
    """No runtime version or client ABI is changed by the service-only patch."""
    target, revision, enabled, patch = sys.argv[1:]
    if enabled not in ("0", "1"):
        raise ValueError("Patch flag must be 0 or 1")
    Path(target).write_text(
        json.dumps(
            {
                "upstream_revision": revision,
                "runtime_version": "4.21.0",
                "keepalive_patch": "steady-clock-v1" if enabled == "1" else None,
                "patch_sha256": hashlib.sha256(Path(patch).read_bytes()).hexdigest()
                if enabled == "1"
                else None,
                "scope": "daemon keepalive clock only"
                if enabled == "1"
                else "unmodified upstream source",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
