"""Exercise the public replay API with real Parquet and two local MP4 files."""

from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

if find_spec("av") is None or find_spec("PIL") is None:
    raise unittest.SkipTest("Review tests require PyAV and Pillow")

from examples.make_review_demo import make_review_demo
from robodatakit.replay import build_replay


class ReviewIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "demo"
        make_review_demo(cls.root)
        path = Path(__file__).resolve().parents[1] / "examples/review_demo.json"
        cls.config = json.loads(path.read_text(encoding="utf-8"))
        cls.data = build_replay(cls.root, episode=1, review_config=cls.config)

    def test_seven_events_with_signed_values_and_inclusive_idle_end(self):
        review = self.data["review"]
        self.assertEqual(review["config"], self.config)
        events = review["events"]
        self.assertEqual([e["frame"] for e in events], [2, 5, 6, 6, 9, 12, 14])
        self.assertEqual(len({e["id"] for e in events}), 7)
        # The two events on frame 6 must keep distinct identities and units.
        expected = {
            (2, "action_jump"): (1, 0.8, 0.5, "du"),
            (5, "joint_acceleration"): (0, 60, 25, "a"),
            (6, "joint_speed"): (0, 7, 4, "v"),
            (6, "joint_acceleration"): (0, -60, 25, "a"),
            (9, "action_jump"): (1, -0.8, 0.5, "du"),
            (12, "action_jump"): (1, 0.8, 0.5, "du"),
        }
        for event in events[:-1]:
            frame = event["frame"]
            axis, value, limit, trace = expected.pop((frame, event["rule"]))
            for key in ("slot", "end_slot", "end_frame"):
                self.assertEqual(event[key], frame)
            self.assertEqual(event["axes"], [axis])
            self.assertEqual(event["axis_names"], [["x", "y"][axis]])
            self.assertEqual(event["limits"], [limit])
            self.assertEqual(event["values"], [self.data[trace][frame][axis]])
            self.assertAlmostEqual(event["values"][0], value, delta=1e-4)
        self.assertFalse(expected)
        idle = events[-1]
        self.assertEqual(idle["rule"], "stationary_segment")
        self.assertEqual((idle["slot"], idle["end_slot"], idle["end_frame"]), (14, 19, 19))
        self.assertEqual((idle["axes"], idle["axis_names"]), ([0, 1], ["x", "y"]))
        self.assertEqual((idle["values"], idle["limits"]), ([0, 0], [0.01, 0.01]))
        self.assertAlmostEqual(idle["duration_s"], 0.5)

    def test_raw_command_and_delta_independent_of_position_derivatives(self):
        d = self.data
        self.assertEqual(d["action_axes"], ["x", "y"])
        self.assertIsNone(d["du"][0])
        self.assertIsNone(d["v"][0])
        self.assertIsNone(d["a"][0])
        self.assertIsNone(d["a"][-1])
        self.assertAlmostEqual(d["q"][6][0], 1.2, places=6)
        self.assertAlmostEqual(d["u"][6][0], 0.6, places=6)
        self.assertAlmostEqual(d["du"][6][0], 0.1, places=6)
        self.assertAlmostEqual(d["v"][6][1], 1.0, places=5)
        self.assertAlmostEqual(d["a"][14][0], -10.0, places=3)
        json.dumps(d, allow_nan=False)

    def test_different_action_labels_and_a_gap_before_the_idle_interval(self):
        root = Path(self.root.parent) / "gapped"
        shutil.copytree(self.root, root)
        meta = root / "meta/info.json"
        info = json.loads(meta.read_text(encoding="utf-8"))
        info["features"]["action"]["names"] = ["arm", "gripper"]
        meta.write_text(json.dumps(info), encoding="utf-8")
        path = root / "data/chunk-000/file-000.parquet"
        table = pq.read_table(path)
        rows = table.to_pylist()
        rows.pop(30)  # Episode 1, frame 10. Keep all subsequent frame IDs.
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
        d = build_replay(root, 1, review_config=self.config)
        self.assertEqual(d["action_axes"], ["arm", "gripper"])
        self.assertEqual(d["axes"], ["x", "y"])
        self.assertIsNone(d["du"][10])
        self.assertIsNone(d["v"][10])
        self.assertEqual(d["a"][9:11], [None, None])
        jump, idle = d["review"]["events"][-2:]
        self.assertEqual((jump["frame"], jump["slot"], jump["axis_names"]), (12, 11, ["gripper"]))
        self.assertEqual((idle["slot"], idle["end_slot"], idle["end_frame"]), (13, 18, 19))
        self.assertEqual(idle["axis_names"], ["x", "y"])

    def test_zero_hits_and_unconfigured_replay(self):
        clean = build_replay(self.root, 0, review_config=self.config)
        self.assertEqual(clean["review"]["events"], [])
        self.assertEqual(build_replay(self.root, 1, review_config={})["review"]["events"], [])
        plain = build_replay(self.root, 1)
        for key in ("review", "flags", "action_axes", "du", "u"):
            self.assertNotIn(key, plain)
        for key in ("frames", "times", "axes", "q", "v", "a"):
            self.assertEqual(plain[key], self.data[key])
        for camera, original in zip(plain["cameras"], self.data["cameras"]):
            self.assertEqual(camera["pts"], original["pts"])
            self.assertEqual(camera["images"], original["images"])

    def test_low_limits_do_not_truncate_to_audit_examples(self):
        d = build_replay(self.root, 0, review_config={"max_speed": 0.4})
        events = d["review"]["events"]
        self.assertEqual([e["frame"] for e in events], list(range(1, 20)))
        self.assertEqual(events[0]["axes"], [1])
        self.assertEqual(events[-1]["axes"], [0, 1])
        self.assertEqual(len({e["id"] for e in events}), 19)

    def test_identity_follows_config_but_not_jpeg_width(self):
        smaller = build_replay(self.root, 1, width=160, review_config=self.config)
        self.assertNotEqual(smaller["cameras"][0]["images"][0], self.data["cameras"][0]["images"][0])
        self.assertTrue(self.data["review"]["run_id"])
        self.assertEqual(smaller["review"], self.data["review"])
        changed = build_replay(self.root, 1, review_config=dict(self.config, max_speed=5))
        self.assertNotEqual(changed["review"]["run_id"], self.data["review"]["run_id"])

    def test_invalid_config_is_rejected(self):
        for config in (
            [],
            {"max_speed": -1},
            {"idle_speed": 1},
            {"max_action_step": [0.5]},
            {"max_acceleration": float("nan")},
            {"unknown": 1},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                build_replay(self.root, 1, review_config=config)
