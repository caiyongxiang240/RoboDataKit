"""Align ROS 2 observations by capture time and publish versioned predictions for inspection."""

from functools import partial
import json
import math

import numpy as np


def _stamp(message):
    stamp = message.header.stamp
    seconds, nanos = stamp.sec, stamp.nanosec
    if (
        type(seconds) is not int
        or not 0 <= seconds < 2**31
        or type(nanos) is not int
        or not 0 <= nanos < 1_000_000_000
    ):
        raise ValueError("invalid ROS header timestamp")
    return seconds * 1_000_000_000 + nanos


def _rgb(message, height, width):
    """Decode interleaved eight-bit pixels and detach them from the middleware buffer."""
    stride = message.step
    if (
        (message.height, message.width) != (height, width)
        or message.encoding not in ("rgb8", "bgr8")
        or type(stride) is not int
        or stride < 3 * width
    ):
        raise ValueError("unexpected dimensions, encoding or row stride")
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if raw.size != height * stride:
        raise ValueError("incomplete or oversized image payload")
    image = raw.reshape(height, stride)[:, : 3 * width].reshape(height, width, 3)
    if message.encoding == "bgr8":
        image = image[:, :, ::-1]
    return image.copy(order="C")


def _positions(message, names):
    if (
        len(message.name) != len(names)
        or set(message.name) != set(names)
        or len(message.position) != len(names)
    ):
        raise ValueError("unexpected joint names or positions")
    by_name = dict(zip(message.name, message.position))
    with np.errstate(over="ignore"):
        state = np.asarray([by_name[name] for name in names], dtype=np.float32)
    if state.shape != (len(names),) or not np.isfinite(state).all():
        raise ValueError("invalid joint positions")
    return state


class CausalBridge:
    """Handle serialized sensor callbacks. A joint message sets the decision timestamp."""

    def __init__(self, monitor, *, max_age_ms=80, max_gap_ms=250, queue_size=10):
        for value in (max_age_ms, max_gap_ms):
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError("expected a finite nonnegative time in milliseconds")
        if max_gap_ms < 1e-6 or type(queue_size) is not int or queue_size < 1:
            raise ValueError("expected a positive gap and queue size")
        self.max_age = int(max_age_ms * 1_000_000)
        self.max_gap = int(max_gap_ms * 1_000_000)
        self.queue_size = queue_size
        self.monitor = monitor
        schema = monitor.schema
        names = schema["state"]["names"]
        if (
            not isinstance(names, list)
            or len(names) != schema["state_dim"]
            or not all(isinstance(name, str) and name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("ROS 2 requires distinct state names in the policy schema")
        units = schema["state"].get("units")
        if units is not None and (
            len(units) != len(names) or any(unit not in ("rad", "m") for unit in units)
        ):
            raise ValueError("JointState positions require radians or meters")
        self.names = tuple(names)
        self.frames = {key: {} for key in schema["cameras"]}
        self.shape = schema["rgb_shape"][-2:]
        self.last_stamp = None

    def image(self, camera, message):
        """Retain the most recent exposures, even when they arrive out of order."""
        pending = self.frames[camera]
        try:
            stamp = _stamp(message)
            frame = _rgb(message, *self.shape)
        except (AttributeError, BufferError, TypeError, ValueError, OverflowError):
            self.monitor.reject("invalid")
            return
        if stamp in pending:
            self.monitor.reject("out_of_order")
            return
        pending[stamp] = frame
        if len(pending) > self.queue_size:
            oldest = min(pending)
            del pending[oldest]
            # Replacing a frame already used by a decision is routine.
            if self.last_stamp is None or oldest > self.last_stamp:
                self.monitor.reject("other")

    def _skip(self, reason):
        self.monitor.reject(reason)
        self.monitor.reset(reason)

    def joint(self, message):
        """Use only images already received and captured at or before this joint sample."""
        try:
            stamp = _stamp(message)
            state = _positions(message, self.names)
        except (AttributeError, TypeError, ValueError, OverflowError):
            self._skip("invalid")
            return None
        previous, self.last_stamp = self.last_stamp, stamp
        if previous is not None:
            if stamp == previous:
                self.monitor.reject("out_of_order")
                return None
            if stamp < previous:
                for pending in self.frames.values():
                    pending.clear()
                self._skip("out_of_order")
                return None
            if stamp - previous > self.max_gap:
                self.monitor.reset("gap")
                for pending in self.frames.values():
                    for old in [t for t in pending if t <= previous]:
                        del pending[old]

        rgb, clocks = {}, {}
        for key, pending in self.frames.items():
            selected = max((t for t in pending if t <= stamp), default=None)
            if selected is None:
                self._skip("missing_camera")
                return None
            if stamp - selected > self.max_age:
                self._skip("stale")
                return None
            # The latest usable exposure may serve another joint sample.
            for old in [t for t in pending if t < selected]:
                del pending[old]
            rgb[key], clocks[key] = pending[selected], selected
        result = self.monitor.observe(stamp, state, rgb, camera_stamps=clocks)
        if result is None:
            return None
        return dict(
            stamp_ns=stamp, camera_stamps=clocks, version=result["version"], action=result["action"]
        )


def attach_ros(
    node,
    monitor,
    *,
    joint_topic="/joint_states",
    camera_topics=None,
    prediction_topic="/robodatakit/predictions",
    max_age_ms=80,
    max_gap_ms=250,
    queue_size=10,
):
    """Attach one monitor to an existing ROS 2 node and return its causal image buffer."""
    bridge = CausalBridge(monitor, max_age_ms=max_age_ms, max_gap_ms=max_gap_ms, queue_size=queue_size)
    topics = {} if camera_topics is None else camera_topics
    if not isinstance(topics, dict) or set(topics) != set(bridge.frames):
        raise ValueError("map every camera in the release to its ROS 2 image topic")
    all_topics = [joint_topic, prediction_topic, *topics.values()]
    if not all(isinstance(t, str) and t.strip() for t in all_topics) or len(
        {node.resolve_topic_name(t) for t in all_topics}
    ) != len(all_topics):
        raise ValueError("choose distinct topics for the sensors and prediction output")

    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import String

    publisher = node.create_publisher(String, prediction_topic, queue_size)
    sensors = QoSProfile(depth=queue_size, reliability=ReliabilityPolicy.BEST_EFFORT)

    def on_joint(message):
        result = bridge.joint(message)
        if result is not None:
            publisher.publish(String(data=json.dumps(result, allow_nan=False, separators=(",", ":"))))

    for camera, topic in topics.items():
        node.create_subscription(Image, topic, partial(bridge.image, camera), sensors)
    node.create_subscription(JointState, joint_topic, on_joint, sensors)
    return bridge


def serve_ros(
    monitor,
    *,
    joint_topic="/joint_states",
    camera_topics=None,
    prediction_topic="/robodatakit/predictions",
    max_age_ms=80,
    max_gap_ms=250,
    queue_size=10,
):
    """Run a single ROS 2 node until shutdown. The caller owns the monitor."""
    try:
        import rclpy
        from rclpy.executors import ExternalShutdownException
    except ImportError as exc:
        raise ImportError("source the ROS 2 setup script and use its Python interpreter") from exc

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node("robodatakit_feedback")
        attach_ros(
            node,
            monitor,
            joint_topic=joint_topic,
            camera_topics=camera_topics,
            prediction_topic=prediction_topic,
            max_age_ms=max_age_ms,
            max_gap_ms=max_gap_ms,
            queue_size=queue_size,
        )
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
