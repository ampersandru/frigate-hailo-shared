"""A fake hailo_platform for the Hailo detector's tests.

Implements only the parts of HailoRT's InferModel API that the plugin uses.
Timing models a model with several contexts behind the ROUND_ROBIN scheduler:
one device thread runs bursts of up to batch_size queued frames, and a burst
costs switch_ms + frames * FRAME_MS because the contexts load once per burst.

Tests install it with patch.dict(sys.modules, {"hailo_platform": module}) and
set a scenario with reset(**scenario). Scenario keys:
  switch_ms: a burst's fixed cost
  queue_size: the device's async queue
  fail_batch: batch sizes whose configure() raises
  hang: no request ever calls back
  fail: every request completes with an exception, which ends the pipeline
    as in HailoRT
  run_async_raises: every run_async raises
  slot_free_after_ms: the device frees a request's queue slot only this long
    after its callback returns
A request's tag is its first input byte. Each result's one box carries it as
y_min = tag / 256, so a result delivered for the wrong request is visible.
"""

import collections
import os
import threading
import time
import types

import numpy as np

FRAME_MS = 0.2
DEFAULTS = {
    "switch_ms": 2.0,
    "queue_size": 4,
    "fail_batch": [],
    "hang": False,
    "fail": False,
    "run_async_raises": False,
    "slot_free_after_ms": 0,
    # the device holds each burst it takes until it is stopped
    "hold_bursts": False,
}
SCENARIO = dict(DEFAULTS)
OPEN_DEVICES: list["VDevice"] = []  # every VDevice not yet released
CONFIGURED: list["ConfiguredInferModel"] = []  # every configured model, in order
ABORTED = 0  # requests a shutdown aborted


def reset(**scenario) -> None:
    """Stop every model, release every device, and set a new scenario."""
    global ABORTED
    for cim in CONFIGURED:
        cim.stop_device()
    for device in list(OPEN_DEVICES):
        device.release()
    SCENARIO.clear()
    SCENARIO.update(DEFAULTS)
    SCENARIO.update(scenario)
    CONFIGURED.clear()
    ABORTED = 0


class HailoRTException(Exception):
    pass


class HailoRTTimeout(HailoRTException):
    pass


class HailoSchedulingAlgorithm:
    NONE = "NONE"
    ROUND_ROBIN = "ROUND_ROBIN"


class FormatType:
    FLOAT32 = "FormatType.FLOAT32"


NUM_CLASSES = 3
NMS_SHAPE = (NUM_CLASSES, 5, 10)
OUTPUT_NAME = "fake/yolov8_nms_postprocess"
INPUT_SHAPE = (320, 320, 3)


class HEF:
    def __init__(self, path):
        if not os.path.exists(path):
            raise HailoRTException(f"HEF not found: {path}")
        self.path = path

    def get_input_vstream_infos(self):
        return [types.SimpleNamespace(name="fake/input_layer1", shape=INPUT_SHAPE)]

    def get_output_vstream_infos(self):
        return [
            types.SimpleNamespace(
                name=OUTPUT_NAME, format=types.SimpleNamespace(type=FormatType.FLOAT32)
            )
        ]


class _Params:
    scheduling_algorithm = HailoSchedulingAlgorithm.NONE


class VDevice:
    _busy = threading.Lock()  # one process may hold the device

    @staticmethod
    def create_params():
        return _Params()

    def __init__(self, params=None):
        if not VDevice._busy.acquire(blocking=False):
            raise HailoRTException("HAILO_OUT_OF_PHYSICAL_DEVICES: device busy")
        self.params = params
        OPEN_DEVICES.append(self)

    def create_infer_model(self, hef_source, name=""):
        if (
            self.params is None
            or self.params.scheduling_algorithm != HailoSchedulingAlgorithm.ROUND_ROBIN
        ):
            raise HailoRTException("the VDevice must use ROUND_ROBIN scheduling")
        return InferModel(hef_source)

    def release(self):
        if self in OPEN_DEVICES:
            OPEN_DEVICES.remove(self)
            VDevice._busy.release()


class _Output:
    shape = NMS_SHAPE


class InferModel:
    def __init__(self, path):
        HEF(path)
        self.path = path
        self.batch_size = 0

    def set_batch_size(self, n):
        self.batch_size = n

    def output(self, name=None):
        return _Output()

    def configure(self):
        if self.batch_size in SCENARIO["fail_batch"]:
            raise HailoRTException(
                f"HAILO_INVALID_OPERATION: batch {self.batch_size} not supported"
            )
        cim = ConfiguredInferModel(self.batch_size or 1, dict(SCENARIO))
        CONFIGURED.append(cim)
        return cim


class _Stream:
    def __init__(self):
        self.buf = None

    def set_buffer(self, buf):
        self.buf = buf

    def get_buffer(self):
        return self.buf


class _NmsStream(_Stream):
    """Like HailoRT's NMS-by-class output: the buffer holds, per class, a box
    count then that many (y_min, x_min, y_max, x_max, score) rows, and
    get_buffer returns views into it, so a reused bindings set overwrites
    results not yet copied out."""

    def get_buffer(self):
        flat = self.buf.reshape(-1)
        out, offset = [], 0
        for _ in range(NUM_CLASSES):
            n = int(flat[offset])
            offset += 1
            out.append(flat[offset : offset + 5 * n].reshape(n, 5))
            offset += 5 * n
        return out


class Bindings:
    def __init__(self, output_buffers):
        self._output_names = list(output_buffers)
        self._in = _Stream()
        self._out = {n: _NmsStream() for n in self._output_names}
        for n, b in output_buffers.items():
            self._out[n].set_buffer(b)

    def input(self, name=None):
        return self._in

    def output(self, name=None):
        return self._out[name or self._output_names[0]]

    def fill_result(self):
        """Write one box in class 0 into the output buffer, carrying the tag."""
        tag = int(np.asarray(self._in.buf).reshape(-1)[0])
        flat = self._out[self._output_names[0]].buf.reshape(-1)
        flat[:] = 0
        flat[0] = 1
        flat[1:6] = (tag / 256, 0.25, 0.5, 0.5, 0.9)


def tag_from_y_min(y_min):
    """Decode the tag fill_result writes into its box."""
    return round(float(y_min) * 256)


class _Job:
    def __init__(self, bindings, callback):
        # the plugin sends one set of bindings per run_async, in both modes
        (self.bindings,) = bindings
        self.callback = callback
        self.done = threading.Event()

    def wait(self, timeout_ms):
        if not self.done.wait(timeout_ms / 1000.0):
            raise HailoRTTimeout("job wait timed out")


class ConfiguredInferModel:
    def __init__(self, batch_size, scenario):
        self.batch_size = batch_size
        self.s = scenario
        self.pending: collections.deque = collections.deque()  # jobs
        self.inflight = 0
        self.cv = threading.Condition()
        self.stop = False
        self.dead = False  # HailoRT shuts the pipeline down after a failed request
        self.bursts: list[int] = []  # burst sizes
        self.worker = threading.Thread(target=self._device, daemon=True)
        self.worker.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        # like HailoRT's: leaving the block does not shut the model down
        return False

    def stop_device(self):
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        self.worker.join(5)

    def shutdown(self):
        global ABORTED
        self.stop_device()
        # like HailoRT: what is still queued completes with an abort
        with self.cv:
            aborted = list(self.pending)
            self.pending.clear()
        for job in aborted:
            ABORTED += 1
            if job.callback:
                exc = HailoRTException("HAILO_STREAM_ABORT: shutdown")
                job.callback(completion_info=types.SimpleNamespace(exception=exc))

    def get_async_queue_size(self):
        if self.stop:
            raise HailoRTException("HAILO_INVALID_OPERATION: model is shut down")
        return self.s["queue_size"]

    def create_bindings(self, input_buffers=None, output_buffers=None):
        return Bindings(
            output_buffers or {OUTPUT_NAME: np.empty(NMS_SHAPE, np.float32)}
        )

    def wait_for_async_ready(self, timeout_ms=1000):
        with self.cv:
            ok = self.cv.wait_for(
                lambda: self.inflight < self.s["queue_size"],
                timeout_ms / 1000.0,
            )
        if not ok:
            raise HailoRTTimeout("wait_for_async_ready timed out")

    def run_async(self, bindings, callback=None):
        if self.s["run_async_raises"]:
            raise HailoRTException("HAILO_INTERNAL_FAILURE: run_async")
        if self.dead:
            raise HailoRTException(
                "HAILO_STREAM_ABORT: pipeline was shut down after an error"
            )
        job = _Job(bindings, callback)
        with self.cv:
            if self.inflight == self.s["queue_size"]:
                raise HailoRTException("HAILO_QUEUE_IS_FULL")
            self.inflight += 1
            self.pending.append(job)
            self.cv.notify_all()
        return job

    def _device(self):
        while True:
            with self.cv:
                while not self.stop and not self.pending:
                    self.cv.wait()
                if self.stop:
                    return
                take = min(self.batch_size, len(self.pending))
                burst = [self.pending.popleft() for _ in range(take)]
                self.bursts.append(len(burst))
                if self.s["hold_bursts"]:
                    self.cv.wait_for(lambda: self.stop)
            time.sleep((self.s["switch_ms"] + len(burst) * FRAME_MS) / 1000)
            for job in burst:
                job.bindings.fill_result()
                self._finish(job)

    def _finish(self, job):
        late = self.s["slot_free_after_ms"]
        if not late:
            self._free_slot()
        try:
            if self.s["hang"]:
                return  # the callback never comes
            exc = None
            if self.s["fail"]:
                exc = HailoRTException("HAILO_STREAM_ABORT")
                self.dead = True
            if job.callback:
                job.callback(completion_info=types.SimpleNamespace(exception=exc))
            job.done.set()
        finally:
            if late:
                time.sleep(late / 1000.0)
                self._free_slot()

    def _free_slot(self):
        with self.cv:
            self.inflight -= 1
            self.cv.notify_all()
