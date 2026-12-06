"""Select bundled or external native MPS before s6 and native libraries start."""

import os
import subprocess
import sys
from pathlib import Path

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from frigate.util.hailo_service import parse_service_address


def load_address(config_file: Path) -> str:
    """The saved address selects external MPS; absent/blank selects bundled MPS."""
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
    address = networking.get("hailo_service_address", "")
    if not isinstance(address, str):
        raise TypeError("HailoRT service address must be a string")
    if address:
        parse_service_address(address)
    return address


def configure_environment(address: str, environment: dict, *, process_restart=False):
    """Keep the selected client mode consistent with the daemon supervised by s6."""
    mode = "external" if address else "bundled"
    if process_restart and environment.get("HAILO_MPS_MODE") != mode:
        raise ValueError(
            "Switching bundled/external HailoRT requires restarting the container, not only Frigate"
        )
    environment["HAILO_MPS_MODE"] = mode
    environment["HAILO_MPS_EXTERNAL"] = "1" if address else "0"
    if address:
        parse_service_address(address)
        environment["HAILORT_SERVICE_ADDRESS"] = address
        environment["HAILO_SERVICE_SHARED_MEMORY_OFF"] = "1"
    else:
        # Do not let stale Compose overrides silently select external transport.
        environment.pop("HAILORT_SERVICE_ADDRESS", None)
        environment.pop("HAILO_SERVICE_SHARED_MEMORY_OFF", None)


def main():
    config = Path(os.environ.get("CONFIG_FILE", "/config/config.yml"))
    if not config.exists() and config.suffix == ".yml":
        config = config.with_suffix(".yaml")
    try:
        address = load_address(config)
        configure_environment(
            address, os.environ, process_restart="--process" in sys.argv[1:]
        )
    except (ValueError, TypeError):
        raise SystemExit(
            "Invalid HailoRT config or mode change. Use blank for bundled or literal host:port for external. Restart the container when switching modes."
        ) from None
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
