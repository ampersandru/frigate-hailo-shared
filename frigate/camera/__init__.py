import multiprocessing as mp
import queue
import time
from multiprocessing.managers import SyncManager, ValueProxy
from multiprocessing.sharedctypes import Synchronized
from multiprocessing.synchronize import Event

from frigate.const import SLOW_FRAME_SECONDS


class CameraMetrics:
    camera_fps: ValueProxy[float]
    detection_fps: ValueProxy[float]
    detection_frame: ValueProxy[float]
    process_fps: ValueProxy[float]
    skipped_fps: ValueProxy[float]
    read_start: ValueProxy[float]
    audio_rms: ValueProxy[float]
    audio_dBFS: ValueProxy[float]

    frame_queue: queue.Queue

    process_pid: ValueProxy[int]
    capture_process_pid: ValueProxy[int]
    ffmpeg_pid: ValueProxy[int]
    reconnects_last_hour: ValueProxy[int]
    stalls_last_hour: ValueProxy[int]

    def __init__(self, manager: SyncManager):
        self.camera_fps = manager.Value("d", 0)
        self.detection_fps = manager.Value("d", 0)
        self.detection_frame = manager.Value("d", 0)
        self.process_fps = manager.Value("d", 0)
        self.skipped_fps = manager.Value("d", 0)
        self.read_start = manager.Value("d", 0)
        self.audio_rms = manager.Value("d", 0)
        self.audio_dBFS = manager.Value("d", 0)

        self.frame_queue = manager.Queue(maxsize=2)

        self.process_pid = manager.Value("i", 0)
        self.capture_process_pid = manager.Value("i", 0)
        self.ffmpeg_pid = manager.Value("i", 0)
        self.reconnects_last_hour = manager.Value("i", 0)
        self.stalls_last_hour = manager.Value("i", 0)


class PTZMetrics:
    autotracker_enabled: Synchronized

    start_time: Synchronized
    stop_time: Synchronized
    frame_time: Synchronized
    zoom_level: Synchronized
    max_zoom: Synchronized
    min_zoom: Synchronized

    tracking_active: Event
    motor_stopped: Event
    reset: Event

    def __init__(self, *, autotracker_enabled: bool):
        self.autotracker_enabled = mp.Value("i", autotracker_enabled)  # type: ignore[assignment]

        self.start_time = mp.Value("d", 0)  # type: ignore[assignment]
        self.stop_time = mp.Value("d", 0)  # type: ignore[assignment]
        self.frame_time = mp.Value("d", 0)  # type: ignore[assignment]
        self.zoom_level = mp.Value("d", 0)  # type: ignore[assignment]
        self.max_zoom = mp.Value("d", 0)  # type: ignore[assignment]
        self.min_zoom = mp.Value("d", 0)  # type: ignore[assignment]

        self.tracking_active = mp.Event()
        self.motor_stopped = mp.Event()
        self.reset = mp.Event()

        self.motor_stopped.set()


class CameraCounters:
    """A camera's cumulative counters, since its processes were started.

    Raw shared values rather than manager proxies, so counting a frame is not
    a round trip to the manager. They reach the camera processes as Process
    arguments and are read directly by the stats thread in the main process.
    Each counter is written by one process only.
    """

    # frames read from ffmpeg (capture process)
    frames_total: Synchronized
    # frames read but not queued for processing, as skipped_fps (capture process)
    skipped_total: Synchronized
    # frames with regions sent to the detector (camera process)
    frames_with_regions_total: Synchronized
    # of those, frames whose regions were not all answered within
    # SLOW_FRAME_SECONDS of the frame being dequeued (camera process); absent
    # when SLOW_FRAME_SECONDS is None
    slow_frames_total: Synchronized
    # processed frames dropped because the tracked objects queue was full
    # (camera process)
    frames_dropped_total: Synchronized
    # regions given no detections: a timeout, or regions unanswered at a
    # frame's deadline with several regions in flight (camera process)
    regions_missed_total: Synchronized

    NAMES = (
        "frames_total",
        "skipped_total",
        "frames_with_regions_total",
        *(() if SLOW_FRAME_SECONDS is None else ("slow_frames_total",)),
        "frames_dropped_total",
        "regions_missed_total",
    )

    def __init__(self) -> None:
        for name in self.NAMES:
            setattr(self, name, mp.Value("Q", 0))

        # when this set started from zero (epoch seconds): a consumer that sees
        # it change knows the counters restarted, by a Frigate restart or the
        # camera being added again
        self.since = time.time()

    def values(self) -> dict[str, int]:
        """Reads each counter without its lock, an aligned 8 byte load, so a
        camera process killed while holding a lock cannot hang the stats."""
        return {name: getattr(self, name).get_obj().value for name in self.NAMES}


def increment(counter: Synchronized, amount: int = 1) -> None:
    """Adds to a counter. Under its lock: a restarted capture thread can
    briefly run alongside the one it replaces, in the same process."""
    with counter.get_lock():
        counter.value += amount
