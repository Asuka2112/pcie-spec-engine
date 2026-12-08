from concurrent.futures import ThreadPoolExecutor

import zmq
from minisgl.utils import ZmqPubQueue, ZmqSubQueue


def test_first_message_reaches_each_subscriber(tmp_path):
    address = f"ipc://{tmp_path / 'tp'}"

    def publish():
        queue = ZmqPubQueue(address, True, dict, subscriber_count=3, subscription_timeout_ms=5000)
        try:
            queue.put({"request": 1})
        finally:
            queue.stop()

    with ThreadPoolExecutor(max_workers=1) as executor:
        sender = executor.submit(publish)
        subscribers = [ZmqSubQueue(address, False, dict) for _ in range(3)]
        try:
            for subscriber in subscribers:
                subscriber.socket.setsockopt(zmq.RCVTIMEO, 5000)
                assert subscriber.get() == {"request": 1}
            sender.result(timeout=5)
        finally:
            for subscriber in subscribers:
                subscriber.stop()
