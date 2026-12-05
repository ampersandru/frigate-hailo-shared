import unittest
from unittest.mock import patch

import zmq

from frigate.comms.object_detector_signaler import (
    ObjectDetectorPublisher,
    ObjectDetectorSubscriber,
    make_request,
    reply_topic,
    request_slot,
)


class TestRequestIds(unittest.TestCase):
    def test_plain_camera_name_keeps_its_topic(self):
        self.assertEqual(reply_topic("front_door"), "object_detector/front_door/")

        with patch("frigate.comms.object_detector_signaler.zmq.Context"):
            publisher = ObjectDetectorPublisher()
            subscriber = ObjectDetectorSubscriber("front_door")

        publisher.publish("front_door")
        publisher.socket.send_string.assert_called_once_with(reply_topic("front_door"))
        subscriber.socket.setsockopt_string.assert_called_once_with(
            zmq.SUBSCRIBE, reply_topic("front_door")
        )

    def test_request_reply_reaches_the_camera_subscription(self):
        self.assertTrue(
            reply_topic(make_request("front_door", 12)).startswith(
                reply_topic("front_door")
            )
        )

    def test_request_slot(self):
        self.assertEqual(request_slot(make_request("front_door", 3)), "front_door")
        self.assertEqual(request_slot("front_door"), "front_door")

    def test_reply_topics_do_not_prefix_longer_ids(self):
        self.assertFalse(
            reply_topic(make_request("cam", 12)).startswith(
                reply_topic(make_request("cam", 1))
            )
        )


class TestWaitFor(unittest.TestCase):
    def setUp(self):
        # no socket: check_for_update is replaced in each test
        self.subscriber = ObjectDetectorSubscriber.__new__(ObjectDetectorSubscriber)

    def test_skips_replies_to_earlier_requests(self):
        request = make_request("cam", 2)
        replies = [reply_topic(make_request("cam", 1)), reply_topic(request)]
        with patch.object(self.subscriber, "check_for_update", side_effect=replies):
            self.assertTrue(self.subscriber.wait_for(request, timeout=5))

    def test_times_out_without_its_own_reply(self):
        stale = reply_topic(make_request("cam", 1))
        with patch.object(self.subscriber, "check_for_update", return_value=stale):
            self.assertFalse(
                self.subscriber.wait_for(make_request("cam", 2), timeout=0.01)
            )

    def test_stops_on_a_socket_error(self):
        with patch.object(
            self.subscriber, "check_for_update", return_value=None
        ) as check:
            self.assertFalse(self.subscriber.wait_for(make_request("cam", 2)))
        check.assert_called_once()


if __name__ == "__main__":
    unittest.main()
