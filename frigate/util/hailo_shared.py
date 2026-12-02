"""Local array protocol for the experimental shared Hailo worker."""

import io
import json
import socket
import struct
import time

import numpy as np

MAX_MESSAGE = 16 * 1024 * 1024


def receive_message(connection: socket.socket) -> bytes:
    """Read a bounded length-prefixed message without unpickling data."""

    def read_exact(size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < size:
            chunk = connection.recv(size - len(chunks))
            if not chunk:
                raise ConnectionError("Shared Hailo connection closed")
            chunks.extend(chunk)
        return bytes(chunks)

    size = struct.unpack("!I", read_exact(4))[0]
    if size > MAX_MESSAGE:
        raise ValueError("Shared Hailo message exceeds size limit")
    return read_exact(size)


def send_message(connection: socket.socket, payload: bytes) -> None:
    """Send one bounded message."""
    if len(payload) > MAX_MESSAGE:
        raise ValueError("Shared Hailo message exceeds size limit")
    connection.sendall(struct.pack("!I", len(payload)) + payload)


def encode_array(array: np.ndarray) -> bytes:
    """Encode a numeric array with no Python object serialization."""
    if array.dtype.hasobject:
        raise ValueError("Object arrays are not supported")
    output = io.BytesIO()
    np.save(output, array, allow_pickle=False)
    payload = output.getvalue()
    if len(payload) > MAX_MESSAGE:
        raise ValueError("Array exceeds size limit")
    return payload


def decode_array(payload: bytes) -> np.ndarray:
    """Decode a bounded numeric array."""
    if len(payload) > MAX_MESSAGE:
        raise ValueError("Array exceeds size limit")
    array = np.load(io.BytesIO(payload), allow_pickle=False)
    if not isinstance(array, np.ndarray) or array.nbytes > MAX_MESSAGE:
        raise ValueError("Invalid array")
    return array


class HailoClient:
    """Connect per request so a worker restart does not leave stale sockets."""

    def __init__(self, endpoint: str, timeout: float = 5.0):
        self.endpoint = endpoint
        self.timeout = timeout

    def request(self, operation: str, image: np.ndarray, **options) -> np.ndarray:
        """Submit an image or tensor and return the worker's numeric result."""
        payload = encode_array(image)
        deadline = time.monotonic() + self.timeout
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:

            def remaining() -> None:
                connection.settimeout(max(0.001, deadline - time.monotonic()))

            remaining()
            connection.connect(self.endpoint)
            send_message(
                connection,
                json.dumps({"operation": operation, **options}).encode(),
            )
            remaining()
            send_message(connection, payload)
            remaining()
            status = json.loads(receive_message(connection))
            if not status.get("ok"):
                raise RuntimeError(status.get("error", "Shared Hailo request failed"))
            remaining()
            return decode_array(receive_message(connection))

    def control(self, operation: str, **options) -> dict:
        """Read status or request a model-loading change without array payloads."""
        if operation not in ("status", "configure_face", "configure_object"):
            raise ValueError("Unknown shared Hailo control operation")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout)
            connection.connect(self.endpoint)
            send_message(
                connection, json.dumps({"operation": operation, **options}).encode()
            )
            response = json.loads(receive_message(connection))
            if not response.get("ok"):
                raise RuntimeError(response.get("error", "Shared Hailo control failed"))
            return response["result"]
