"""Verify which visible pixels and instruction responses change in the matched clips."""

import json
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.trajectory_render import _activity, gesture_probe


@unittest.skipUnless(find_spec("PIL"), "install the convert extra for the comparison image")
class GestureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.summary = gesture_probe(cls.root)
        with np.load(cls.root / "observations.npz") as sensors:
            cls.inputs = dict(sensors)
        with np.load(cls.root / "evaluator.npz") as truth:
            cls.truth = dict(truth)

    def test_pair_shares_camera_clock_and_prefix(self):
        self.assertEqual(self.summary, json.loads((self.root / "summary.json").read_text()))
        self.assertTrue((self.root / "comparison.png").is_file())
        self.assertEqual(set(self.inputs), {"rgb", "depth_m", "intrinsics", "capture", "hz"})
        np.testing.assert_array_equal(self.inputs["capture"], np.arange(18))
        self.assertEqual(self.inputs["hz"], 10)
        rgb, depth = self.inputs["rgb"], self.inputs["depth_m"]
        self.assertEqual(rgb.shape, (2, 18, 240, 320, 3))
        self.assertEqual(depth.shape, rgb.shape[:-1])
        self.assertTrue(np.isfinite(depth).all() and (depth > 0).all())
        self.assertEqual(self.summary["changed_frames"], list(range(4, 18)))
        actor = self.truth["actor"]
        np.testing.assert_array_equal(self.truth["visible_pixels"], actor.sum(axis=(2, 3)))
        background = ~(actor[0] | actor[1])
        for view in (rgb, depth, actor):
            np.testing.assert_array_equal(view[0, :4], view[1, :4])
            np.testing.assert_array_equal(view[0][background], view[1][background])
        with self.assertRaisesRegex(ValueError, "empty"):
            gesture_probe(self.root)

    def test_depth_and_occlusion_at_the_projected_wrist(self):
        fx, fy, cx, cy = self.inputs["intrinsics"]
        self.assertEqual(self.summary["visible_glove_frames"], [2, 15])
        for clip in (0, 1):
            for tick in (7, 10, 13, 16):
                pose = self.truth["axes"][tick]
                np.testing.assert_allclose(pose.T @ pose, np.eye(3), atol=1e-12)
                center = self.truth["center_m"][tick]
                wrist = self.truth["wrist_m"][clip, tick]
                x, y, z = (wrist - center) @ pose
                u, v = int(cx - fx * y / x), int(cy - fy * z / x)
                self.assertEqual(self.truth["glove"][clip, tick, v, u], clip == 1)
                d = self.inputs["depth_m"][clip, tick, v, u]
                if clip:
                    # The near surface of the glove lies in front of the wrist joint.
                    self.assertAlmostEqual(d, x - 0.08, delta=0.005)
                else:
                    # Reproject the visible partition into world coordinates.
                    ray = pose @ [1, (cx - u - 0.5) / fx, (cy - v - 0.5) / fy]
                    self.assertAlmostEqual((center + d * ray)[0], 2.05, places=5)

    def test_only_an_observed_wave_changes_the_wave_instruction(self):
        tasks = json.loads((self.root / "tasks.json").read_text())
        self.assertEqual(self.summary["differing_decisions"], {"wave": [10, 12, 15], "survey": []})
        self.assertEqual(tasks["wave"]["actions"][0], ["wait"] * 18)
        self.assertEqual(tasks["survey"]["actions"], [["wait"] * 18] * 2)
        clip = self.inputs["rgb"][1, :11].copy()
        self.assertEqual(_activity(clip, "wave"), "approach")
        clip[self.truth["glove"][1, :11]] = 0
        self.assertEqual(_activity(clip, "wave"), "wait")
        self.assertEqual(_activity(clip, "survey"), "wait")
        self.assertEqual(_activity(np.zeros_like(clip), "survey"), "wander")
