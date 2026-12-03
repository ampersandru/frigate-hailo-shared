"""Validate a native HailoRT TCP endpoint before loading its native library."""

import ipaddress
import re
import socket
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
