"""Facilitates communication between processes for object detection signals."""

import threading
import time

import zmq

SOCKET_PUB = "ipc:///tmp/cache/detector_pub"
SOCKET_SUB = "ipc:///tmp/cache/detector_sub"

TOPIC_BASE = "object_detector/"
# how long a camera waits for a detection result
DETECTION_TIMEOUT_S = 5.0
# A camera with several regions in flight has one request slot per region: its
# own name, then "{camera}~1", "{camera}~2"... ("~" cannot appear in a camera
# name). Each slot has its own input and output shared memory.
SLOT_SEPARATOR = "~"


def make_request(slot: str, seq: int) -> str:
    """A detection request id, "{slot}/{seq}".

    A runner publishes the request back as its reply, so a camera waiting for
    sequence N can tell its own reply from a late one for an earlier request.
    "/" cannot appear in a camera name. A caller's sequence must not repeat
    across restarts, or a restarted camera could take its predecessor's reply.
    """
    return f"{slot}/{seq}"


def slot_name(camera: str, index: int) -> str:
    """The name of a camera's request slot (index 0 is the camera's own)."""
    return camera if index == 0 else f"{camera}{SLOT_SEPARATOR}{index}"


def request_slot(request: str) -> str:
    """The shared memory slot a request names (a plain camera name is its own)."""
    return request.partition("/")[0]


def reply_topic(request: str) -> str:
    """The topic a request's reply is published on.

    It ends in "/", so a subscription to it never matches a longer request id
    ("cam/1/" is not a prefix of "cam/12/").
    """
    return f"{TOPIC_BASE}{request}/"


class ZmqProxyRunner(threading.Thread):
    def __init__(self, context: zmq.Context[zmq.Socket]) -> None:
        super().__init__(name="detector_proxy")
        self.context = context

    def run(self) -> None:
        """Run the proxy."""
        incoming = self.context.socket(zmq.XSUB)
        incoming.bind(SOCKET_PUB)
        outgoing = self.context.socket(zmq.XPUB)
        outgoing.bind(SOCKET_SUB)

        # Blocking: This will unblock (via exception) when we destroy the context
        # The incoming and outgoing sockets will be closed automatically
        # when the context is destroyed as well.
        try:
            zmq.proxy(incoming, outgoing)
        except zmq.ZMQError:
            pass


class DetectorProxy:
    """Proxies object detection signals."""

    def __init__(self) -> None:
        self.context = zmq.Context()
        self.runner = ZmqProxyRunner(self.context)
        self.runner.start()

    def stop(self) -> None:
        # destroying the context will tell the proxy to stop
        self.context.destroy()
        self.runner.join()


class ObjectDetectorPublisher:
    """Publishes signal for object detection to different processes."""

    topic_base = TOPIC_BASE

    def __init__(self, topic: str = "") -> None:
        self.topic = f"{self.topic_base}{topic}"
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.connect(SOCKET_PUB)

    def publish(self, sub_topic: str = "") -> None:
        """Publish message."""
        self.socket.send_string(f"{self.topic}{sub_topic}/")

    def stop(self) -> None:
        self.socket.close()
        self.context.destroy()


class ObjectDetectorSubscriber:
    """Simplifies receiving a signal for object detection."""

    topic_base = TOPIC_BASE

    def __init__(self, topic: str = "", slot_replies: bool = False) -> None:
        """slot_replies: also receive the replies for the other request slots
        of the camera named by topic (slot_name)."""
        self.topic = reply_topic(topic)
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, self.topic)

        if slot_replies:
            self.socket.setsockopt_string(
                zmq.SUBSCRIBE, f"{TOPIC_BASE}{topic}{SLOT_SEPARATOR}"
            )

        self.socket.connect(SOCKET_SUB)

    def check_for_update(self, timeout: float = DETECTION_TIMEOUT_S) -> str | None:
        """Returns message or None if no update."""
        try:
            has_update, _, _ = zmq.select([self.socket], [], [], timeout)

            if has_update:
                return self.socket.recv_string(flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            pass

        return None

    def wait_for(self, request: str, timeout: float = DETECTION_TIMEOUT_S) -> bool:
        """Wait for the reply to a request, discarding replies to earlier ones.

        For a subscriber with one request in flight: other replies are dropped.
        """
        reply = reply_topic(request)
        deadline = time.monotonic() + timeout

        while (remaining := deadline - time.monotonic()) > 0:
            update = self.check_for_update(remaining)

            # None is a timeout or a socket error: either way, stop waiting
            if update is None:
                return False

            if update == reply:
                return True

        return False

    def stop(self) -> None:
        self.socket.close()
        self.context.destroy()
