"""Exercise standard CDR messages, including independently reordered acquisition times."""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if find_spec("rosbags") is None:
    raise unittest.SkipTest("Requires rosbags")

from rosbags.rosbag2 import Reader, StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from robodatakit.conversion_model import Dataset, align, validate
from robodatakit.convert_rosbag import IMAGE, JOINT, read_rosbag, write_rosbag


class Rosbag(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bag = self.root / "source"
        self.store = get_typestore(Stores.ROS2_HUMBLE)
        self.types = self.store.types
        self.t0 = 1_700_000_000_000_000_003
        self.mapping = dict(
            state="/q",
            action="/u",
            state_names=["A", "B"],
            task="move",
            fps=10,
            cameras={"top": "/rgb"},
            end="truncated",
        )

    def header(self, ns):
        time = self.types["builtin_interfaces/msg/Time"](*divmod(ns, 1_000_000_000))
        return self.types["std_msgs/msg/Header"](time, "")

    def record(self, plugin=StoragePlugin.SQLITE3, *, offset=-1, encoding="bgr8", duplicate=False):
        with Writer(self.bag, version=9, storage_plugin=plugin) as writer:

            def conn(topic, kind):
                return writer.add_connection(topic, kind, typestore=self.store)

            def write(c, t, msg):
                writer.write(c, t, self.store.serialize_cdr(msg, c.msgtype))

            q, u, rgb = conn("/q", JOINT), conn("/u", JOINT), conn("/rgb", IMAGE)
            extra = conn("/note", "std_msgs/msg/String")
            write(extra, self.t0, self.types[extra.msgtype]("not a sensor"))
            empty = np.empty(0)
            for i in range(2):
                tick = self.t0 + 100_000_000 * i
                names = ["A", "B"] if i else ["B", "A"]
                values = np.array([1.0, 2.0]) if i else np.array([2.0, 1.0])
                state = self.types[JOINT](self.header(tick - 15), names, values, values, empty)
                action = self.types[JOINT](self.header(tick), names, values, empty, empty)
                write(q, tick, state)
                write(u, tick + 20, action)
                # Each six-byte pixel row has two bytes of padding. The second
                # acquisition is recorded first, so a time-ordered read must buffer it.
                pixels = np.array([i, 12, 3, 4, 5, 6, 255, 255] * 2, dtype=np.uint8)
                stamp = (self.t0 if duplicate else tick) + offset
                image = self.types[IMAGE](self.header(stamp), 2, 2, encoding, 0, 8, pixels)
                write(rgb, self.t0 + 200_000_000 - i, image)

    def test_unix_ns_padded_bgr_and_reordered_mcap(self):
        self.record(StoragePlugin.MCAP)
        for path in (self.bag, next(self.bag.glob("*.mcap"))):
            info = {}
            data = read_rosbag(path, self.mapping, info)
            self.assertEqual(info["unmapped_topics"], ["/note"])
            self.assertEqual(info["unmapped_fields"], ["/q.velocity"])
            selection, _ = align(data)
            ep = selection.episodes[0]
            np.testing.assert_array_equal(ep.state, [[1.0, 2.0], [1.0, 2.0]])
            # With no explicit action_names, the first command specifies the order.
            np.testing.assert_array_equal(ep.action, [[2.0, 1.0], [2.0, 1.0]])
            first = ep.events["messages"]["top"][0]
            self.assertEqual(first, [self.t0 - 1, self.t0 + 200_000_000])
            for _ in range(2):
                images = list(ep.cameras["top"].frames())
                self.assertEqual(len(images), 2)
                for i, (_, pixels) in enumerate(images):
                    np.testing.assert_array_equal(pixels, [[[3, 12, i], [6, 5, 4]]] * 2)

    def test_one_nanosecond_future_is_not_causal(self):
        self.record(offset=1)
        data = read_rosbag(next(self.bag.glob("*.db3")), self.mapping)
        with self.assertRaisesRegex(ValueError, "no causal"):
            align(data)
        aligned, report = align(data, "nearest")
        self.assertEqual(report["details"][0]["cameras"]["top"]["future_frames"], 2)
        output = self.root / "out"
        write_rosbag(output, aligned)
        with Reader(output) as reader:
            self.assertEqual(reader.start_time, self.t0)
            self.assertEqual(reader.end_time, self.t0 + 200_000_001)
            self.assertEqual(reader.message_count, 6)
        again = read_rosbag(output)
        self.assertEqual(again.episodes[0].events, aligned.episodes[0].events)

    def test_episode_namespaces_and_edited_recording_time(self):
        self.record()
        data, _ = align(read_rosbag(self.bag, self.mapping))
        meta = dict(data.meta, splits={"train": "0:1", "validation": "1:2"})
        ep = data.episodes[0]
        single = replace(ep, action=ep.action.astype(np.float32), events={"end": "terminal"})
        second = replace(single, source_episode=9, action=single.action + 1)
        multi = Dataset(meta, [single, second])
        output = self.root / "temp"
        write_rosbag(output, multi)
        moved = output.rename(self.root / "demo")
        again = read_rosbag(moved)
        validate(again)
        self.assertEqual(again.meta, multi.meta)
        for before, after in zip(multi.episodes, again.episodes):
            self.assertEqual(before.events, after.events)
            self.assertEqual(after.action.dtype, np.float32)
            np.testing.assert_array_equal(before.action, after.action)
        db = sqlite3.connect(next(moved.glob("*.db3")))
        self.addCleanup(db.close)
        db.execute("UPDATE messages SET timestamp = timestamp + 1 WHERE id = 1")
        db.commit()
        with self.assertRaisesRegex(ValueError, "clocks disagree"):
            read_rosbag(moved)

    def test_missing_or_ambiguous_topics_and_channels(self):
        self.record()
        for bad in [
            {"state": "/u"},
            {"action": "/other"},
            {"action": "/note"},
            {"unknown": 1},
            {"state_names": ["A", "A"]},
            {"action_names": ["A", "C"]},
            {"control_mode": "velocity"},
            {"cameras": {"state": "/rgb"}},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                read_rosbag(self.bag, dict(self.mapping, **bad))
        details = {}
        with self.assertRaisesRegex(ValueError, "missing ROS 2 topics"):
            read_rosbag(self.bag, dict(self.mapping, state="/other"), details)
        self.assertEqual(details["unmapped_topics"], ["/note", "/q"])
        self.assertEqual(details["missing_topics"], ["/other"])
        with self.assertRaisesRegex(ValueError, "expected CDR"):
            read_rosbag(self.bag, dict(self.mapping, action="/note"), details)
        self.assertEqual(details["unsupported_topics"], ["/note"])

    def test_unsupported_image_and_duplicate_capture(self):
        self.record(encoding="mono8")
        with self.assertRaisesRegex(ValueError, "rgb8/bgr8"):
            read_rosbag(self.bag, self.mapping)
        self.bag = self.root / "duplicates"
        self.record(duplicate=True)
        with self.assertRaisesRegex(ValueError, "duplicate header"):
            read_rosbag(self.bag, self.mapping)
