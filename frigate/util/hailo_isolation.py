"""Optional SDK child ownership with bounded IPC and no native teardown on failure."""

import ctypes
import json
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np


class EnrichmentBusyError(TimeoutError):
    """Admission expired without an SDK submission; the session remains valid."""


def _serve(connection, args, kwargs, parent_pid):
    """Own every native handle in a disposable process, never in the parent."""
    if sys.platform == "linux":
        # Terminate even if the owner dies while a native call is wedged.
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent_pid:
            os._exit(1)
    from frigate.util.hailo_mps import MPSModel

    try:
        model = MPSModel(*args, **kwargs, _worker=True)
        connection.send((True, None))
        while True:
            command, value = connection.recv()
            if command == "close":
                break
            try:
                result = model.run(value)
            except TimeoutError as error:
                connection.send((False, ("busy", str(error))))
                continue
            except (ValueError, TypeError) as error:
                connection.send((False, ("input", str(error))))
                continue
            except Exception:
                # No SDK destructors: the old service's IDs may be reused.
                connection.send((False, ("session", "Hailo SDK session failed")))
                break
            connection.send((True, result))
    except Exception:
        try:
            connection.send((False, ("session", "Cannot initialize Hailo SDK child")))
        except (OSError, EOFError):
            pass
    finally:
        connection.close()
        # Dedicated child only. The native service reclaims disconnected clients
        # through its keepalive mechanism; this is not a teardown-hang fix.
        os._exit(0)


class IsolatedModel:
    """Bound native stalls to one SDK child and recover on a subsequent request."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.pid = os.getpid()
        self.shape = tuple(args[1] if len(args) > 1 else kwargs["shape"])
        self.input_dtype = np.dtype(kwargs.get("input_dtype", "uint8"))
        self.lock = threading.Lock()
        self.closed = False
        self.process = None
        self.connection = None
        self.retry_at = 0.0
        self.generation = self._read_generation()
        self._start()

    @staticmethod
    def _read_generation():
        """Optionally fail closed on a missing epoch or an unreachable status API."""
        file = os.environ.get("HAILO_MPS_GENERATION_FILE")
        url = os.environ.get("HAILO_MPS_GENERATION_URL")
        if file and url:
            raise ValueError("Choose one Hailo service generation source")
        if not file and not url:
            return None
        try:
            if file:
                generation = Path(file).read_text().strip()
            else:
                request = urllib.request.Request(url)
                token = os.environ.get("HAILO_DASHBOARD_TOKEN")
                if token:
                    request.add_header("Authorization", "Bearer " + token)
                with urllib.request.urlopen(request, timeout=1) as response:
                    payload = response.read(262145)
                if len(payload) > 262144:
                    raise ValueError("Hailo service status exceeds size limit")
                generation = json.loads(payload)["generation"]
            if (
                not isinstance(generation, str)
                or len(generation) != 32
                or any(char not in "0123456789abcdef" for char in generation)
            ):
                raise ValueError("Invalid Hailo service generation")
            return generation
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise RuntimeError("Cannot verify Hailo service generation") from error

    def _start(self):
        context = mp.get_context("spawn")
        parent, child = context.Pipe()
        self.connection = parent
        self.process = context.Process(
            target=_serve, args=(child, self.args, self.kwargs, self.pid), daemon=True
        )
        try:
            self.process.start()
        except (OSError, RuntimeError, AssertionError) as error:
            parent.close()
            child.close()
            self.connection = None
            self.process.close()
            self.process = None
            raise RuntimeError("Cannot start Hailo SDK child") from error
        child.close()
        try:
            self._receive(30)
        except (RuntimeError, TimeoutError):
            self._discard()
            raise

    def _receive(self, timeout):
        if not self.connection.poll(timeout):
            raise TimeoutError("Hailo SDK child deadline exceeded")
        try:
            success, result = self.connection.recv()
        except (OSError, EOFError) as error:
            raise RuntimeError("Hailo SDK child disconnected") from error
        if not success:
            kind, message = result
            if kind == "busy":
                raise EnrichmentBusyError(message)
            if kind == "input":
                raise ValueError(message)
            raise RuntimeError(message)
        return result

    def _discard(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.process is not None:
            self.process.join(timeout=0.2)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=1)
            self.process.close()
            self.process = None
        self.retry_at = time.monotonic() + 5

    def run(self, image):
        """Reject contention immediately; never replay a failed inference."""
        if os.getpid() != self.pid:
            raise RuntimeError(
                "Create Hailo SDK children in their owning process after fork"
            )
        if (
            image.dtype != self.input_dtype
            or image.shape != self.shape
            or not np.isfinite(image).all()
        ):
            raise ValueError(f"Expected finite {self.input_dtype} input {self.shape}")
        if not self.lock.acquire(blocking=False):
            raise TimeoutError("Hailo SDK child is busy")
        try:
            if self.closed:
                raise RuntimeError("Hailo SDK child is closed")
            try:
                generation = self._read_generation()
            except RuntimeError:
                self._discard()
                raise
            if generation != self.generation:
                self._discard()
                self.generation = generation
                raise RuntimeError(
                    "Hailo service generation changed; SDK child discarded"
                )
            if self.process is None:
                if time.monotonic() < self.retry_at:
                    raise RuntimeError("Hailo SDK child reconnect is backing off")
                self._start()
            try:
                self.connection.send(("run", image))
                return self._receive(12)
            except EnrichmentBusyError:
                raise
            except (RuntimeError, TimeoutError, OSError) as error:
                self._discard()
                raise RuntimeError(
                    "Hailo SDK child failed; next request may reconnect"
                ) from error
        finally:
            self.lock.release()

    def close(self):
        """Stop only this disposable child; never release handles from the parent."""
        if os.getpid() != self.pid:
            return
        with self.lock:
            self.closed = True
            if self.process is not None:
                try:
                    self.connection.send(("close", None))
                except (OSError, EOFError):
                    pass
                self._discard()
