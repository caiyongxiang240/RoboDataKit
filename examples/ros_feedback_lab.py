"""Send two camera views and reordered joints through a live ROS 2 executor."""

import argparse
from array import array
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

from robodatakit.feedback_ros import attach_ros

CAMERAS = ["observation.images.side", "observation.images.top"]
STATES = [[0.125, 0.5], [0.25, 0.625]]
COLORS = [[9, 23, 47], [58, 110, 197]]


class TransportCheck:
    """Verify the transport and color conversion on a machine without a policy release."""

    schema = dict(
        state_dim=2, state={"names": ["shoulder", "elbow"]}, cameras=CAMERAS, rgb_shape=[2, 3, 48, 64]
    )

    def __init__(self):
        self.count = 0

    def reset(self, reason):
        raise RuntimeError(f"unexpected reset during transport check: {reason}")

    def reject(self, reason):
        raise RuntimeError(f"unexpected rejection during transport check: {reason}")

    def observe(self, stamp_ns, state, rgb, *, camera_stamps):
        np.testing.assert_array_equal(state, STATES[self.count])
        for camera, color in zip(CAMERAS, COLORS):
            np.testing.assert_array_equal(rgb[camera], np.broadcast_to(color, (48, 64, 3)))
        self.count += 1
        if self.count == 2:
            return dict(version="transport", action=[state.tolist()])


def _run(monitor):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String

    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    node = rclpy.create_node("robodatakit_lab_" + uuid4().hex)
    executor.add_node(node)

    def wait_for(condition, stage):
        deadline = monotonic() + 15
        while not condition():
            if monotonic() > deadline:
                raise TimeoutError(f"ROS 2 timed out during {stage}")
            executor.spin_once(timeout_sec=0.05)

    try:
        # Private topic names keep the experiment separate from existing robot topics.
        topics = dict(zip(CAMERAS, ["~/side", "~/top"]))
        bridge = attach_ros(
            node, monitor, joint_topic="~/states", camera_topics=topics, prediction_topic="~/predictions"
        )
        received = []
        subscription = node.create_subscription(
            String, "~/predictions", lambda msg: received.append(json.loads(msg.data)), 10
        )
        joints = node.create_publisher(JointState, "~/states", 10)
        images = [node.create_publisher(Image, topic, 10) for topic in topics.values()]
        wait_for(
            lambda: subscription.get_publisher_count()
            and all(p.get_subscription_count() for p in [joints, *images]),
            "discovery",
        )

        for i, state in enumerate(STATES):
            stamp = 5_000_000_000 + i * 100_000_000
            clocks = {}
            for j, (name, publisher) in enumerate(zip(CAMERAS, images)):
                clocks[name] = stamp - (j + 1) * 5_000_000
                image = Image()
                image.header.stamp.sec, image.header.stamp.nanosec = divmod(clocks[name], 1_000_000_000)
                image.height, image.width, image.step = 48, 64, 194
                image.encoding = "bgr8" if j else "rgb8"
                row = bytes(COLORS[j][::-1] if j else COLORS[j]) * 64 + bytes([251, 252])
                image.data = array("B", row * 48)
                publisher.publish(image)

            # Different topics have independent delivery order. Wait for both callbacks.
            wait_for(lambda: all(t in bridge.frames[k] for k, t in clocks.items()), "camera delivery")
            message = JointState()
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp, 1_000_000_000)
            message.name = ["elbow", "shoulder"]
            message.position = state[::-1]
            joints.publish(message)
            wait_for(lambda: bridge.last_stamp == stamp, "joint delivery")
        wait_for(lambda: received, "prediction delivery")
        (result,) = received
        if result["stamp_ns"] != stamp or result["camera_stamps"] != clocks:
            raise RuntimeError("prediction lost its acquisition timestamps")
        return result
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--version")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--inbox", type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        result = _run(TransportCheck())
        if result["version"] != "transport" or result["action"] != [STATES[-1]]:
            raise RuntimeError("unexpected transport check result")
        print("Verified joint order, image colors, timestamps and ROS 2 delivery.")
        return
    if not all(vars(args).values()):
        parser.error("supply --store, --version, --profile and --inbox together")

    from robodatakit.deployment import load_release
    from robodatakit.feedback import load_monitor

    release = load_release(args.store, args.version)
    frames = np.broadcast_to(
        np.asarray(COLORS, dtype=np.uint8)[None, :, :, None, None], (1, 2, 3, 48, 64)
    )
    expected = release.predict(dict(state=np.array([STATES], np.float32), rgb=frames.copy()))
    monitor = load_monitor(args.store, args.version, args.profile, args.inbox)
    try:
        result = _run(monitor)
    finally:
        monitor.close()
    if result["version"] != args.version:
        raise RuntimeError("the ROS 2 prediction came from a different release")
    np.testing.assert_allclose(result["action"], expected[0], rtol=1e-4, atol=1e-5)
    print("Verified the live ROS 2 prediction against direct ONNX inference.", result["version"])


if __name__ == "__main__":
    main()
