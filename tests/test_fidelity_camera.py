"""Verify the shutter, the field of view and the boundary between sensing and control."""

from copy import deepcopy
from importlib.util import find_spec
from math import cos, dist
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise camera replay")

from robodatakit import fidelity_camera as cam, fidelity_plan as plan, reid_engine
from robodatakit.fidelity_report import _verified

ROOT = Path(__file__).resolve().parents[1]
POSE = (0.0, 0.0, 0.0)


class CameraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = plan.load(ROOT / "examples/fidelity.json", ROOT / "reference")
        cls.models = plan.models(cls.design)
        cls.worlds = list(plan.pairs(cls.design))
        cls.case = cls.worlds[0][1][0][0]

    def test_positive_pitch_moves_features_down_and_roll_keeps_center_ray_fixed(self):
        flat = cam._rays(0, 0)
        up = cam._rays(0, 0.045)
        bank = cam._rays(0.04, 0)
        # Sampling a higher source row at the principal point moves a feature down.
        self.assertLess(up[60, 80], flat[60, 80])
        self.assertEqual(bank[60, 80], flat[60, 80])
        self.assertGreater(bank[60, 120], flat[60, 120])
        self.assertLess(bank[60, 40], flat[60, 40])

    def test_zero_tilt_recovers_the_reference_and_tiny_tilt_preserves_the_crop(self):
        for shirt in ("distinct", "similar", "equal"):
            scene = cam.Path(dict(self.case, appearance=shirt), "return")
            for t in (0, 2.4, 4.5):
                baseline = scene.render(POSE, t)
                for a in (0, 1e-7):
                    for expected, actual in zip(baseline, cam.project(scene, POSE, t, a, -a)):
                        np.testing.assert_array_equal(expected, actual)

    def test_range_and_ownership_follow_the_same_ray_as_color(self):
        scene = cam.Path(self.case, "return")
        for a in (-0.08, 0.08):
            rgb, depth, labels = cam.project(scene, POSE, 0, a, a / 2)
            self.assertEqual(rgb.shape, (120, 160, 3))
            np.testing.assert_array_equal(depth > 0, labels > 0)
            for actor, point in enumerate(scene.actors(0), 1):
                self.assertGreater(np.sum(labels == actor), 20)
                self.assertTrue(np.all(depth[labels == actor] == round(dist(point, POSE[:2]) * 1000)))

    def test_new_paths_are_separated_and_futures_do_not_leak_through_the_camera(self):
        for panel, pair in self.worlds:
            if panel != plan.PANELS[1]:
                continue
            a, b = [cam.Path(*w) for w in pair]
            for i in range(750):
                self.assertGreater(dist(*a.actors(i / 50)), 0.55)
            for i in (0, 29, 30, 65):
                for x, y in zip(
                    cam.project(a, POSE, i / 15, 0.03, -0.01), cam.project(b, POSE, i / 15, 0.03, -0.01)
                ):
                    np.testing.assert_array_equal(x, y)
            self.assertIsNone(b.actors(5)[0])

    def test_axial_residual_is_converted_back_to_radial_distance(self):
        d = dict(range_m=3.0, bearing_rad=0.45)
        errors = cam.RangeErrors(self.models["depth"], 35)
        stats = dict(outside=0, invalid=0)
        with patch.object(errors, "sample", side_effect=lambda m, z, q: z + 0.01):
            out = errors.apply(1, [d], stats)
        self.assertAlmostEqual(out[0]["range_m"], 3 + 0.01 / cos(0.45), places=6)
        self.assertEqual(d["range_m"], 3)
        with patch.object(errors, "sample", return_value=None):
            self.assertFalse(errors.apply(2, [dict(d, range_m=0.9)], stats))
        self.assertEqual((stats["invalid"], stats["outside"]), (1, 1))

    def test_unknown_sensors_and_repeated_captures_fail_closed(self):
        optics = cam.Optics(self.case, "return", None)
        with self.assertRaises(ValueError):
            cam.Camera(optics, self.models, "other", 42)
        c = cam.Camera(optics, self.models, "Rigid", 42)
        c.capture(0, POSE)
        with self.assertRaisesRegex(ValueError, "consecutive"):
            c.capture(0, POSE)

    def _run(self, w, sensor="Combined", seed=36):
        optics = cam.Optics(*w, cam.angles(self.models, sensor, seed))
        camera = cam.Camera(optics, self.models, sensor, seed)
        setting = dict(plan.settings(self.design)[1], sensor=sensor, seed=seed)
        run = cam.simulate(camera, setting, plan.policy(self.design))
        optics.expose.cache_clear()
        return run

    def test_symmetric_assignment_cannot_change_a_stochastic_control_decision(self):
        pair = next(pair for panel, pair in self.worlds if panel == plan.PANELS[2])
        a, b = [self._run(w) for w in pair]
        result = reid_engine.compare(a, b)
        self.assertTrue(result["symmetric"])
        self.assertEqual(result["equal_frames"], len(a["frames"]))
        self.assertTrue(any(x["labels"] != y["labels"] for x, y in zip(a["frames"], b["frames"])))

    def test_fixed_pose_render_uses_no_policy_and_verifies_public_detections(self):
        run = self._run(self.worlds[0][1][0])
        with patch.object(reid_engine, "simulate", side_effect=AssertionError):
            for i, packet in enumerate(_verified(run, self.models)):
                self.assertEqual(packet["pose"], run["frames"][i]["pose"])
                self.assertNotIn("actor", packet)
                self.assertNotIn("labels", packet)
            independent = list(cam.render(run, self.models, sensor="Independent"))
        self.assertEqual([p["image"] for p in independent], [f["image"] for f in run["frames"]])
        self.assertTrue(
            any(
                p["sensor"]["measurements"] != f["sensor"]["measurements"]
                for p, f in zip(independent, run["frames"])
            )
        )
        altered = deepcopy(run)
        altered["frames"][1]["sensor"]["measurements"] = "altered"
        with self.assertRaisesRegex(ValueError, "frame 1"):
            list(_verified(altered, self.models))
        altered["frames"][1]["t"] = 0.0
        with self.assertRaisesRegex(ValueError, "pose"):
            list(cam.render(altered, self.models))

    def test_previously_published_rigid_inputs_and_actions_are_unchanged(self):
        w = self.worlds[0][1][0]
        run = self._run(w, "Rigid")
        original = reid_engine.simulate(*w, run["setting"], plan.policy(self.design))
        for f in run["frames"]:
            del f["sensor"]
        self.assertEqual(run, original)
