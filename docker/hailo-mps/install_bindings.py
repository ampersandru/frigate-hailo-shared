"""Install the beta's pinned HailoRT bindings alongside the packaged MPS runtime."""

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

WHEELS = {
    "x86_64": (
        "x86_64",
        "8112a973ab48095399b29d883f31987828df5861b8553f614c89f098a67b3fb6",
    ),
    "aarch64": (
        "aarch64",
        "658432a43573280d472f6402d7934669effe7f163ba3dffa31c50bbeeaa7c01d",
    ),
}


def main():
    """Keep image clients on the daemon's ABI without loading a user-site SDK."""
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("The pinned beta HailoRT wheels require CPython 3.11")
    architecture, expected = WHEELS[platform.machine()]
    name = f"hailort-4.21.0-cp311-cp311-linux_{architecture}.whl"
    url = f"https://github.com/frigate-nvr/hailort/releases/download/v4.21.0/{name}"
    with tempfile.TemporaryDirectory() as directory:
        wheel = Path(directory) / name
        urllib.request.urlretrieve(url, wheel)
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected:
            raise RuntimeError("HailoRT wheel checksum mismatch")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--break-system-packages",
                str(wheel),
            ],
            check=True,
        )
    if importlib.metadata.version("hailort") != "4.21.0":
        raise RuntimeError("Unexpected HailoRT bindings version")


if __name__ == "__main__":
    main()
