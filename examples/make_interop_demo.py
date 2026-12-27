"""Record six control decisions and two cameras in a ROS 2 SQLite bag.

The first overhead image captures the scene at 4.970 s. The recorder stores
it at 5.012 s, after the first control message has already been written.
"""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .make_conversion_demo import _images
else:
    from make_conversion_demo import _images


def make_demo(folder, *, drop_side_frame=None):
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    if drop_side_frame is not None and drop_side_frame not in range(6):
        raise ValueError("drop_side_frame must be between 0 and 5")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    names = ["shoulder", "elbow"]
    mapping = {
        "fps": 10,
        "robot_type": "demo-arm",
        "source_episode": 7,
        "task": "Pick up the block",
        "end": "truncated",
        "control_mode": "position",
        "state": "/arm/state",
        "action": "/arm/command",
        "state_names": names,
        "action_names": names,
        "state_units": ["rad", "rad"],
        "action_units": ["rad", "rad"],
        "cameras": {"observation.images.up": "/cam/top", "observation.images.side": "/cam/side"},
        "calibration": {
            "observation.images.up": {"intrinsics": [[60, 0, 31.5], [0, 60, 23.5], [0, 0, 1]]}
        },
    }

    store = get_typestore(Stores.ROS2_HUMBLE)
    types = store.types

    def header(ms, frame_id):
        seconds, remainder = divmod(ms, 1000)
        stamp = types["builtin_interfaces/msg/Time"](seconds, remainder * 1_000_000)
        return types["std_msgs/msg/Header"](stamp, frame_id)

    messages = [(5005, "/notes", types["std_msgs/msg/String"]("End of clip at six commands"))]
    empty = np.empty(0, dtype=np.float64)
    for i in range(6):
        tick = 5000 + 100 * i
        q = np.array([0.1 * i, 0.8 - 0.05 * i])
        # JointState names define each message's channel order, which can change.
        order = -1 if i % 2 else 1
        for key, stamp, lag, values in (
            ("state", tick - 10, 1, q),
            ("action", tick, 2, q + [0.1, -0.05]),
        ):
            msg = types["sensor_msgs/msg/JointState"](
                header(stamp, "arm"), names[::order], values[::order].copy(), empty, empty
            )
            messages.append((stamp + lag, mapping[key], msg))

    for view, start, period, lag, encoding in (
        ("top", 4970, 50, 42, "bgr8"),
        ("side", 4995, 100, 3, "rgb8"),
    ):
        side = view == "side"
        for i, rgb in enumerate(_images(6 if side else 12, side=side)):
            if side and i == drop_side_frame:
                continue
            stamp = start + period * i
            h, w, _ = rgb.shape
            pixels = rgb if side else rgb[:, :, ::-1]
            msg = types["sensor_msgs/msg/Image"](
                header(stamp, view), h, w, encoding, 0, 3 * w, pixels.ravel()
            )
            messages.append((stamp + lag, f"/cam/{view}", msg))

    with Writer(folder / "bag", version=9) as writer:
        connections = {}
        for recorded_ms, topic, msg in sorted(messages, key=lambda item: item[0]):
            if topic not in connections:
                connections[topic] = writer.add_connection(topic, msg.__msgtype__, typestore=store)
            payload = store.serialize_cdr(msg, msg.__msgtype__)
            writer.write(connections[topic], recorded_ms * 1_000_000, payload)
    (folder / "bag.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new demo directory")
    parser.add_argument(
        "--drop-side-frame", type=int, choices=range(6), help="omit one side image to test missing data"
    )
    args = parser.parse_args()
    try:
        make_demo(args.folder, drop_side_frame=args.drop_side_frame)
    except (OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Created {args.folder / 'bag'} and {args.folder / 'bag.json'}")
