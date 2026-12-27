"""Exercise ROS 2 time alignment and node behavior without installing a ROS distribution."""

from array import array
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robodatakit.feedback_ros import CausalBridge, attach_ros, serve_ros

NS = 1_000_000_000
START = 1_700_000_000 * NS


def header(t):
    seconds, nanos = divmod(t, NS)
    return SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=nanos))


def joint(t):
    return SimpleNamespace(header=header(t), name=["b", "a"], position=array("d", [0.75, 0.5]))


def image(t, encoding="rgb8"):
    return SimpleNamespace(
        header=header(t),
        height=2,
        width=1,
        step=4,
        encoding=encoding,
        data=array("B", [1, 2, 3, 255, 4, 5, 6, 255]),
    )


def monitor(cameras=()):
    schema = dict(
        state=dict(names=["a", "b"], units=["rad", "m"]),
        state_dim=2,
        cameras=list(cameras),
        rgb_shape=[len(cameras), 3, 2, 1] if cameras else [],
    )
    output = Mock(schema=schema)
    output.observe.return_value = dict(version="e" * 64, action=[[0.1, 0.2]])
    return output


class SensorTiming(unittest.TestCase):
    def test_integer_clocks_reordered_joints_and_padded_rows(self):
        policy = monitor(["side", "top"])
        bridge = CausalBridge(policy)
        # Epoch seconds at float64 precision would collapse these timestamps.
        bridge.image("side", image(START + 1))
        buffered = image(START - 1, "bgr8")
        bridge.image("side", buffered)
        bridge.image("side", image(START - 10))
        buffered.data[0] = 99
        bridge.image("top", image(START))
        response = bridge.joint(joint(START))
        self.assertEqual(response["camera_stamps"], {"side": START - 1, "top": START})
        self.assertEqual(response["version"], "e" * 64)
        args, kwargs = policy.observe.call_args
        self.assertEqual(args[0], START)
        self.assertEqual(args[1].dtype, np.float32)
        np.testing.assert_array_equal(args[1], [0.5, 0.75])
        np.testing.assert_array_equal(args[2]["side"], [[[3, 2, 1]], [[6, 5, 4]]])
        np.testing.assert_array_equal(args[2]["top"], [[[1, 2, 3]], [[4, 5, 6]]])
        self.assertTrue(args[2]["side"].flags.c_contiguous)
        self.assertEqual(kwargs["camera_stamps"], response["camera_stamps"])
        later = bridge.joint(joint(START + 1))
        self.assertEqual(later["camera_stamps"], {"side": START + 1, "top": START})
        policy.reject.assert_not_called()

    def test_future_missing_and_expired_images_break_history(self):
        policy = monitor(["top"])
        bridge = CausalBridge(policy, max_age_ms=10)
        bridge.image("top", image(START))
        self.assertIsNone(bridge.joint(joint(START - 1)))
        policy.reject.assert_called_once_with("missing_camera")
        policy.reset.assert_called_once_with("missing_camera")
        policy.observe.assert_not_called()
        self.assertIsNotNone(bridge.joint(joint(START + 10_000_000)))
        self.assertIsNone(bridge.joint(joint(START + 10_000_001)))
        policy.reject.assert_called_with("stale")
        policy.reset.assert_called_with("stale")
        policy.observe.assert_called_once()

    def test_duplicate_and_backward_joint_timestamps_have_different_effects(self):
        policy = monitor(["top"])
        bridge = CausalBridge(policy)
        bridge.image("top", image(START))
        bridge.joint(joint(START))
        self.assertIsNone(bridge.joint(joint(START)))
        policy.reject.assert_called_once_with("out_of_order")
        policy.reset.assert_not_called()
        self.assertIsNone(bridge.joint(joint(START - 5)))
        policy.reset.assert_called_once_with("out_of_order")
        self.assertIsNone(bridge.joint(joint(START + 1)))
        policy.reject.assert_called_with("missing_camera")
        policy.observe.assert_called_once()

    def test_long_gap_starts_a_new_history_even_for_state_only_policies(self):
        policy = monitor()
        policy.observe.return_value = None
        bridge = CausalBridge(policy, max_gap_ms=20)
        for t in (0, 20_000_000, 40_000_001):
            self.assertIsNone(bridge.joint(joint(t)))
        policy.reset.assert_called_once_with("gap")
        self.assertEqual(policy.observe.call_count, 3)
        self.assertEqual(policy.observe.call_args.kwargs, {"camera_stamps": {}})

    def test_bounded_buffer_and_duplicate_images(self):
        policy = monitor(["top"])
        bridge = CausalBridge(policy, queue_size=2)
        for t in (20, 30, 10):
            bridge.image("top", image(t))
        self.assertEqual(set(bridge.frames["top"]), {20, 30})
        policy.reject.assert_called_once_with("other")
        bridge.image("top", image(20, "bgr8"))
        policy.reject.assert_called_with("out_of_order")
        self.assertIsNone(bridge.joint(joint(19)))
        bridge.joint(joint(20))
        self.assertEqual(policy.observe.call_args.args[2]["top"][0, 0, 0], 1)

    def test_malformed_images_are_not_cached(self):
        policy = monitor(["top"])
        bridge = CausalBridge(policy)
        for field, value in (
            ("encoding", "mono8"),
            ("step", 2),
            ("height", 3),
            ("width", 2),
            ("data", b""),
            ("data", bytes(9)),
            ("header", header(-1)),
        ):
            with self.subTest(field=field):
                frame = image(START)
                setattr(frame, field, value)
                bridge.image("top", frame)
                policy.reject.assert_called_with("invalid")
                self.assertFalse(bridge.frames["top"])

    def test_malformed_joint_samples_cannot_seed_history(self):
        policy = monitor()
        bridge = CausalBridge(policy)
        for field, value in (
            ("name", ["b", "b"]),
            ("name", ["a", "c"]),
            ("position", [1]),
            ("position", [np.nan, 1]),
            ("position", [1e99, 1]),
            ("header", header(-1)),
        ):
            with self.subTest(field=field):
                data = joint(START)
                setattr(data, field, value)
                self.assertIsNone(bridge.joint(data))
                policy.reject.assert_called_with("invalid")
                policy.reset.assert_called_with("invalid")
        policy.observe.assert_not_called()
        self.assertIsNone(bridge.last_stamp)

    @unittest.skipUnless(find_spec("rosbags"), "Requires the rosbag2 extra")
    def test_recorded_delivery_order_limits_eligible_exposures(self):
        from examples.make_interop_demo import make_demo
        from robodatakit.convert_rosbag import IMAGE, JOINT, _messages, _store

        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "capture"
            make_demo(root)
            topics = {"/arm/state": JOINT, "/cam/top": IMAGE, "/cam/side": IMAGE}
            messages = list(_messages(root / "bag", topics, _store()))
        for age, count in ((80, 0), (110, 5)):
            policy = monitor(["side", "top"])
            policy.schema.update(state=dict(names=["shoulder", "elbow"]), rgb_shape=[2, 3, 48, 64])
            bridge = CausalBridge(policy, max_age_ms=age)
            for topic, _, _, msg in messages:
                if topic == "/arm/state":
                    bridge.joint(msg)
                else:
                    bridge.image(topic.removeprefix("/cam/"), msg)
            self.assertEqual(policy.observe.call_count, count)
            self.assertEqual(policy.reject.call_count, 6 - count)
            # At each joint sample the newest delivered exposures are 95 and 70 ms old.
            for i, c in enumerate(policy.observe.call_args_list, 1):
                stamp = c.args[0]
                np.testing.assert_allclose(c.args[1], [0.1 * i, 0.8 - 0.05 * i])
                self.assertEqual(
                    c.kwargs["camera_stamps"], {"side": stamp - 95_000_000, "top": stamp - 70_000_000}
                )

    def test_invalid_mapping_and_time_limits(self):
        for options in (
            dict(queue_size=0),
            dict(queue_size=True),
            dict(max_age_ms=-1),
            dict(max_age_ms=float("inf")),
            dict(max_gap_ms=0),
        ):
            with self.assertRaises(ValueError):
                CausalBridge(monitor(), **options)
        for field, values in (("names", None), ("names", ["a", "a"]), ("units", ["deg", "m"])):
            policy = monitor()
            policy.schema["state"][field] = values
            with self.assertRaises(ValueError):
                CausalBridge(policy)
        node = Mock()
        node.resolve_topic_name.side_effect = lambda topic: "/" + topic.lstrip("/")
        for mapping in (
            None,
            {},
            {"side": "/video"},
            {"top": "joint_states"},
            {"top": "/robodatakit/predictions"},
        ):
            with self.assertRaises(ValueError):
                attach_ros(node, monitor(["top"]), camera_topics=mapping)
        node.create_publisher.assert_not_called()

    def test_only_complete_predictions_are_published_and_the_node_closes(self):
        node = Mock()
        node.resolve_topic_name.side_effect = lambda topic: topic
        ros = Mock()
        ros.create_node.return_value = node
        modules = {
            "rclpy": ros,
            "rclpy.executors": SimpleNamespace(ExternalShutdownException=KeyboardInterrupt),
            "rclpy.qos": SimpleNamespace(QoSProfile=SimpleNamespace, ReliabilityPolicy=Mock()),
            "sensor_msgs.msg": SimpleNamespace(Image=object, JointState=object),
            "std_msgs.msg": SimpleNamespace(String=SimpleNamespace),
        }
        policy = monitor(["side"])
        policy.observe.side_effect = [None, policy.observe.return_value]

        def spin(active):
            callbacks = {c.args[1]: c.args[2] for c in active.create_subscription.call_args_list}
            callbacks["/camera"](image(START))
            callbacks["/joint_states"](joint(START))
            publisher = node.create_publisher.return_value
            publisher.publish.assert_not_called()
            callbacks["/joint_states"](joint(START + 1))
            publisher.publish.assert_called_once()
            output = json.loads(publisher.publish.call_args.args[0].data)
            self.assertEqual(
                output,
                dict(
                    version="e" * 64,
                    stamp_ns=START + 1,
                    action=[[0.1, 0.2]],
                    camera_stamps={"side": START},
                ),
            )
            raise KeyboardInterrupt

        ros.spin.side_effect = spin
        with patch.dict(sys.modules, modules):
            serve_ros(policy, camera_topics={"side": "/camera"})
        node.create_publisher.assert_called_once_with(SimpleNamespace, "/robodatakit/predictions", 10)
        node.destroy_node.assert_called_once()
        ros.try_shutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
