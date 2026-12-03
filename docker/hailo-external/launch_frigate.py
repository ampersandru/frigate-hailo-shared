"""Set the external native service address before /init loads HailoRT anywhere."""

import os
import subprocess
import sys
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from frigate.util.hailo_service import parse_service_address


def load_address(config_file: Path, environment: dict) -> str:
    """Prefer the saved UI setting, then container environment, then Compose DNS."""
    yaml = YAML(typ="safe")
    # Leave unrelated Frigate-specific scalar tags untouched; never execute tags.
    yaml.constructor.add_multi_constructor(
        "!", lambda loader, tag, node: loader.construct_scalar(node)
    )
    try:
        content = yaml.load(config_file.read_text()) if config_file.exists() else {}
    except (OSError, YAMLError) as error:
        raise ValueError("Cannot read Frigate config for HailoRT address") from error
    if not isinstance(content, dict):
        if content is None:
            content = {}
        else:
            raise ValueError("Frigate config must be a mapping")
    networking = content.get("networking", {})
    if not isinstance(networking, dict):
        raise TypeError("Frigate networking config must be a mapping")
    address = networking.get("hailo_service_address") or environment.get(
        "HAILORT_SERVICE_ADDRESS", "hailort-service:50051"
    )
    parse_service_address(address)
    return address


def main():
    config = Path(os.environ.get("CONFIG_FILE", "/config/config.yml"))
    if not config.exists() and config.suffix == ".yml":
        config = config.with_suffix(".yaml")
    try:
        address = load_address(config, os.environ)
    except (ValueError, TypeError):
        raise SystemExit(
            "Invalid external HailoRT address/config; use literal host:port in Networking or the container environment"
        ) from None
    os.environ["HAILORT_SERVICE_ADDRESS"] = address
    os.environ["HAILO_SERVICE_SHARED_MEMORY_OFF"] = "1"
    os.environ["HAILO_MPS_EXTERNAL"] = "1"
    if "--process" in sys.argv[1:]:
        subprocess.run(
            [sys.executable, "/opt/frigate/docker/hailo-mps/wait_service.py"],
            check=True,
        )
        # Bypass the original shebang's second with-contenv invocation, which
        # would otherwise replace the newly selected endpoint with startup env.
        os.execv("/bin/bash", ["bash", "/etc/s6-overlay/s6-rc.d/frigate/run.bundled"])
    os.execv("/init", ["/init"])


if __name__ == "__main__":
    main()
