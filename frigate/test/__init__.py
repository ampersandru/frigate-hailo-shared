import os
import sys


def _unreachable_stream_info(ffmpeg, path: str) -> dict:
    return {"width": 0, "height": 0, "fourcc": None}


# Validating a camera without detect dimensions probes its stream. Test streams
# are unreachable, so return the failed probe result instead of waiting ~12s per
# stream for ffprobe to time out
if sys.platform == "linux":
    from frigate.config.config import stream_info_retriever

    stream_info_retriever.get_stream_info = _unreachable_stream_info

    # The beta runs test groups concurrently. Keep real detection IPC private
    # to each group, including its forkserver children.
    from frigate.comms import object_detector_signaler

    group = os.environ.setdefault("FRIGATE_TEST_GROUP", str(os.getpid()))
    object_detector_signaler.SOCKET_PUB = f"ipc:///tmp/cache/test_{group}_detector_pub"
    object_detector_signaler.SOCKET_SUB = f"ipc:///tmp/cache/test_{group}_detector_sub"
