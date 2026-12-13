"""Validate a native HailoRT TCP endpoint before loading its native library."""

import ipaddress
import os
import re
import socket
import subprocess
from urllib.parse import urlsplit


def parse_service_address(address: str) -> tuple[str, int]:
    """Accept host:port or [IPv6]:port, without credentials, paths or schemes."""
    if not isinstance(address, str) or address != address.strip() or not address:
        raise ValueError("HailoRT service address must be host:port")
    try:
        parsed = urlsplit("//" + address)
        host, port = parsed.hostname, parsed.port
    except ValueError as error:
        raise ValueError("Invalid HailoRT service host or port") from error
    if (
        not host
        or port is None
        or not 1 <= port <= 65535
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("HailoRT service address must contain only host and port")
    if ":" in host:
        ipaddress.IPv6Address(host)
    elif not re.fullmatch(r"[A-Za-z0-9_.-]+", host):
        raise ValueError("Invalid HailoRT service hostname")
    return host, port


def service_reachable(address: str, timeout: float = 1.0) -> bool:
    """Check TCP reachability only, without creating a VDevice or claiming health."""
    host, port = parse_service_address(address)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def service_responsive(address: str, timeout: float = 2.5) -> bool:
    """Probe the vendor version RPC without allocating device or model resources.

    This proves an RPC response, not successful inference or model progress.
    curl must support cleartext HTTP/2 (as in the service image).
    """
    parse_service_address(address)
    try:
        response = subprocess.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--dump-header",
                "-",
                "--output",
                os.devnull,
                "--noproxy",
                "*",
                "--http2-prior-knowledge",
                "--max-time",
                str(timeout),
                "--header",
                "content-type: application/grpc",
                "--header",
                "te: trailers",
                "--data-binary",
                "@-",
                f"http://{address}/ProtoHailoRtRpc/get_service_version",
            ],
            input=b"\x00\x00\x00\x00\x00",
            capture_output=True,
            timeout=timeout + 1,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    headers = response.stdout.lower()
    # Keep protobuf bytes out of the header stream. With --include, curl can
    # append trailers immediately after binary data, without a leading newline.
    statuses = re.findall(rb"(?:^|\r?\n)grpc-status:\s*(\d+)\s*(?:\r?\n|$)", headers)
    return response.returncode == 0 and statuses == [b"0"]
