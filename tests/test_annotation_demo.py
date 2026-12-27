"""Check the scripted grasp against decoded images and synchronized telemetry."""

import base64
from importlib.util import find_spec
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if any(find_spec(name) is None for name in ("av", "PIL", "pandas")):
    raise unittest.SkipTest("Annotation demo requires PyAV, Pillow and pandas")

from PIL import Image

from examples.make_annotation_demo import make_annotation_demo
from robodatakit import check
from robodatakit.replay import build_replay


def _cube_y(encoded):
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        red, green, blue = np.asarray(image).transpose(2, 0, 1)
        rows, _ = np.nonzero((red > 210) & (green < 200) & (blue < 100))
        return rows.mean()


class GraspDemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "lab"
        make_annotation_demo(cls.root)
        cls.robot = cls.root / "robot"
        cls.held, cls.slipped = (build_replay(cls.robot, i, review_config={}) for i in (0, 1))

    def test_reference_is_separate_and_matches_the_recorded_motion(self):
        self.assertEqual(check(self.robot)["status"], "PASS")
        self.assertFalse((self.robot / "reference.json").exists())
        reference = json.loads((self.root / "reference.json").read_text())
        self.assertEqual(reference["source"], "scripted_kinematics")
        a, b = reference["episodes"]
        self.assertEqual((a["outcome"], b["outcome"]), ("success", "failure"))
        self.assertEqual(a["phases"], b["phases"])
        self.assertEqual([p["start"] for p in a["phases"]], [0, 10, 16, 26])
        self.assertEqual(a["anomalies"], [])
        self.assertEqual(b["anomalies"], [dict(kind="slip", start=29, end=34)])
        for field in ("q", "u", "times"):
            self.assertEqual(self.held[field], self.slipped[field])
        pose = self.held["q"]
        self.assertEqual(pose[9], [0, 0, 110])
        self.assertEqual(pose[15], [0, 0, 52])
        self.assertEqual(pose[25:], [[0, 100, 52]] * 15)
        self.assertEqual(self.held["u"][:-1], pose[1:])
        with self.assertRaises(FileExistsError):
            make_annotation_demo(self.root)

    def test_both_cameras_show_the_slide_while_the_gripper_holds_still(self):
        self.assertEqual(len(self.held["cameras"]), 2)
        for a, b in zip(self.held["cameras"], self.slipped["cameras"]):
            self.assertEqual(a["key"], b["key"])
            for i, cam in enumerate((a, b)):
                np.testing.assert_allclose(cam["pts"], np.arange(40) / 10 + 4 * i)
            self.assertEqual(a["images"][:29], b["images"][:29])
            self.assertEqual(a["images"][25], a["images"][-1])
            start = _cube_y(a["images"][0])
            slide = [_cube_y(img) for img in b["images"][28:35]]
            self.assertGreater(start - slide[0], 50)
            self.assertTrue(np.all(np.diff(slide) > 0))
            self.assertAlmostEqual(start, slide[-1], delta=3)
            self.assertEqual(b["images"][34], b["images"][-1])
