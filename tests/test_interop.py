"""Compare the exported observations with known capture times, pixels and recorder clocks."""

from contextlib import closing, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if any(find_spec(k) is None for k in ("av", "rosbags", "pandas")):
    raise unittest.SkipTest("Requires rosbags and the LeRobot conversion dependencies")

import av
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

from examples.make_interop_demo import make_demo
from robodatakit import convert, verify_conversion
from robodatakit.clean_tables import DATA, MAP
from robodatakit.cli import main
from robodatakit.conversion_events import EVENTS

UP, SIDE = "observation.images.up", "observation.images.side"


class Interop(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "input" / "bag"
        self.mapping = self.source.with_suffix(".json")
        self.robot = self.root / "robot"

    def test_capture_time_selects_images_even_when_the_recorder_lags(self):
        make_demo(self.source.parent)
        ticks = np.arange(6)
        expected = np.column_stack((0.1 * ticks, 0.8 - 0.05 * ticks))
        for mode, offset, skew in [("causal", 0, -30), ("nearest", 1, 20)]:
            with self.subTest(mode=mode):
                dest = self.root / mode
                report = convert(self.source, dest, to="lerobot", mapping=self.mapping, alignment=mode)
                self.assertTrue(report["verified"])
                self.assertEqual(report["unmapped_topics"], ["/notes"])
                item = report["details"][0]
                self.assertEqual(item["end"], "truncated")
                self.assertFalse(item["has_final_observation"])
                self.assertEqual(item["messages"][UP]["recorded_after_command"], 6)
                self.assertEqual(item["messages"][SIDE]["recorded_after_command"], 0)
                self.assertEqual(item["cameras"][UP]["future_frames"], 6 * offset)
                self.assertEqual(item["cameras"][UP]["unused"], 6)
                rows = pq.read_table(dest / DATA)
                # The second, fourth and sixth messages list the elbow first.
                np.testing.assert_allclose(rows["observation.state"].to_pylist(), expected)
                np.testing.assert_allclose(rows["action"].to_pylist(), expected + [0.1, -0.05])
                lineage = pq.read_table(dest / MAP)
                np.testing.assert_allclose(lineage[f"{UP}/skew_ms"], skew)
                np.testing.assert_allclose(lineage[f"{SIDE}/skew_ms"], -5)
                with av.open(str(next((dest / "videos" / UP).rglob("*.mp4")))) as stream:
                    images = [frame.to_ndarray(format="rgb24") for frame in stream.decode(video=0)]
                self.assertEqual(len(images), 6)
                for i, image in enumerate(images):
                    x = 4 + 4 * (2 * i + offset)
                    np.testing.assert_array_equal(image[20, x - 1], [18, 34, 54])
                    np.testing.assert_array_equal(image[20, x], [248, 96, 74])

    def test_missing_image_leaves_only_an_error_report(self):
        make_demo(self.source.parent, drop_side_frame=2)
        path = self.root / "report.json"
        args = [
            "convert",
            str(self.source),
            "--mapping",
            str(self.mapping),
            "--to",
            "lerobot",
            "--output",
            str(self.robot),
            "--report",
            str(path),
        ]
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            self.assertEqual(main(args), 2)
        self.assertFalse(self.robot.exists())
        report = json.loads(path.read_text())
        self.assertFalse(report["verified"])
        self.assertEqual(report["missing_samples"][0]["frame"], 2)
        self.assertIn(SIDE, report["missing_samples"][0]["stream"])

    def test_event_changes_fail_even_with_unchanged_numeric_tables_and_video(self):
        make_demo(self.source.parent)
        convert(self.source, self.robot, to="lerobot", mapping=self.mapping)
        path = self.robot / EVENTS
        table = pq.read_table(path)
        for change in ("end", "record_time", "missing"):
            with self.subTest(change=change):
                if change == "missing":
                    path.unlink()
                else:
                    row = table.to_pylist()[0]
                    events = json.loads(row["events_json"])
                    if change == "end":
                        events["end"] = "terminal"
                    else:
                        events["messages"][UP][0][1] += 1
                    row["events_json"] = json.dumps(events)
                    pq.write_table(pa.Table.from_pylist([row], schema=table.schema), path)
                with self.assertRaises(ValueError):
                    verify_conversion(self.source, self.robot, mapping=self.mapping)

    @unittest.skipUnless(find_spec("h5py"), "Requires h5py")
    def test_hdf5_intermediate_preserves_selected_message_pairs(self):
        make_demo(self.source.parent)
        hdf5, rebuilt = self.root / "aligned.h5", self.root / "restored"
        convert(self.source, hdf5, to="hdf5", mapping=self.mapping, alignment="nearest")
        convert(hdf5, rebuilt, to="rosbag2", alignment="nearest")
        report = verify_conversion(self.source, rebuilt, mapping=self.mapping, alignment="nearest")
        self.assertEqual(report["details"][0]["cameras"][UP]["future_frames"], 6)
        with self.assertRaises(ValueError):
            verify_conversion(self.source, rebuilt, mapping=self.mapping, alignment="causal")

    @unittest.skipUnless(find_spec("tensorflow") and find_spec("tensorflow_datasets"), "Requires TFDS")
    def test_real_final_observation_and_transition_labels_survive_both_exports(self):
        from examples.make_rlds_demo import make_rlds_demo

        original = make_rlds_demo(self.root / "external")
        mapping = self.root / "external/mapping.json"
        bag, restored = self.root / "bag", self.root / "restored"
        convert(original, bag, to="rosbag2", mapping=mapping)
        convert(bag, self.robot, to="lerobot")
        actions = pq.read_table(self.robot / DATA, columns=["action"])["action"].to_pylist()
        self.assertEqual(len(actions), 12)
        self.assertNotIn([999.0, 999.0], actions)  # The terminal step's dummy command.
        events = [json.loads(x) for x in pq.read_table(self.robot / EVENTS)["events_json"].to_pylist()]
        self.assertEqual([e["end"] for e in events], ["terminal", "truncated"])
        self.assertEqual([e["reward"][-1] for e in events], [1, 0])
        self.assertEqual([e["discount"][-1] for e in events], [0, 1])
        np.testing.assert_allclose([e["final"]["state"] for e in events], [[0.6, 0.5], [0.6, 0.51]])

        convert(self.robot, restored, to="rlds")
        report = verify_conversion(original, restored, mapping=mapping)
        self.assertEqual((report["images_checked"], report["final_images_checked"]), (24, 4))

    @unittest.skipUnless(find_spec("tensorflow") and find_spec("tensorflow_datasets"), "Requires TFDS")
    def test_three_formats_preserve_record_and_header_stamps(self):
        import tensorflow_datasets as tfds

        make_demo(self.source.parent)
        rlds, rebuilt = self.root / "steps", self.root / "rebuilt"
        convert(self.source, self.robot, to="lerobot", mapping=self.mapping)
        convert(self.robot, rlds, to="rlds")
        builder = tfds.builder_from_directory(str(rlds))
        episode = next(iter(builder.as_dataset(split="train", shuffle_files=False)))
        steps = list(episode["steps"].as_numpy_iterator())
        self.assertEqual(len(steps), 7)
        self.assertEqual([bool(s["is_last"]) for s in steps], [False] * 6 + [True])
        self.assertFalse(steps[-1]["is_terminal"])
        self.assertFalse(episode["has_final_observation"].numpy())

        convert(rlds, rebuilt, to="rosbag2")
        report = verify_conversion(self.source, rebuilt, mapping=self.mapping)
        self.assertTrue(report["verified"])
        self.assertEqual((report["frames"], report["images_checked"]), (6, 12))

        # Read real CDR messages independently of the RoboDataKit sidecar.
        store = get_typestore(Stores.ROS2_HUMBLE)
        clocks = {}
        with Reader(rebuilt) as reader:
            for connection, recorded, payload in reader.messages():
                if connection.msgtype == "sensor_msgs/msg/Image":
                    stamp = store.deserialize_cdr(payload, connection.msgtype).header.stamp
                    clocks[stamp.sec * 10**9 + stamp.nanosec] = recorded
        self.assertEqual(len(clocks), 12)
        for i in range(6):
            self.assertEqual(clocks[(4970 + i * 100) * 10**6], (5012 + i * 100) * 10**6)
            self.assertEqual(clocks[(4995 + i * 100) * 10**6], (4998 + i * 100) * 10**6)

        # A one-nanosecond recorder change must fail even though the RGB and header still match.
        with closing(sqlite3.connect(next(rebuilt.glob("*.db3")))) as db:
            changed = db.execute("UPDATE messages SET timestamp=timestamp+1 WHERE timestamp=5012000000")
            self.assertEqual(changed.rowcount, 1)
            db.commit()
        with self.assertRaises(ValueError):
            verify_conversion(self.source, rebuilt, mapping=self.mapping)
