"""Check causal rendering, identity ambiguity and the effect of turning the camera."""

from importlib.util import find_spec
from itertools import product
from math import dist
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to render identity challenges")

from robodatakit.identity_replay import _actor
from robodatakit.identity_scene import detect_people
from robodatakit.identity_tracker import distance
from robodatakit.reid_scene import APPEARANCES, GEOMETRIES, OFFSETS, Scene
from robodatakit.scenario import SENSOR_HZ

ORIGIN = (0.0, 0.0, 0.0)


def case(**changes):
    base = dict(
        session="arcade",
        side=1,
        shirt="blue",
        appearance="similar",
        distance=3.21,
        geometry="crossing",
        clear_frame=66,
        assignment=1,
        turn=-1,
    )
    return dict(base, **changes)


class SceneTests(unittest.TestCase):
    def test_physical_enrollment_does_not_depend_on_garment_hue(self):
        for geometry, side, hue in product(GEOMETRIES, (-1, 1), ("blue", "orange")):
            with self.subTest(geometry=geometry, side=side, shirt=hue):
                scene = Scene(
                    case(geometry=geometry, side=side, shirt=hue, appearance="equal"), "return"
                )
                rgb, depth, mask = scene.render(ORIGIN, 0)
                boxes = detect_people(rgb, depth)
                self.assertEqual(len(boxes), 2)
                target = boxes[0 if side == 1 else 1]
                self.assertGreater(side * target["bearing_rad"], 0)
                self.assertEqual(_actor(mask, target["box"]), 1)
                r, _, b = rgb[53, sum(target["box"][::2]) // 2]
                self.assertEqual(b > r, hue == "blue")

    def test_stripe_changes_histograms_while_preserving_detection_geometry(self):
        for side, shirt in product((-1, 1), ("blue", "orange")):
            separation = {}
            geometry = []
            for appearance in APPEARANCES:
                scene = Scene(case(side=side, shirt=shirt, appearance=appearance), "return")
                rgb, depth, mask = scene.render(ORIGIN, 0)
                a, b = detect_people(rgb, depth)
                separation[appearance] = distance(a["feature"], b["feature"])
                geometry.append((a["box"], b["box"], depth.tobytes(), mask.tobytes()))
            self.assertLess(separation["equal"], 0.06)
            self.assertTrue(0.15 < separation["similar"] < 0.35)
            self.assertGreater(separation["distinct"], 0.9)
            self.assertTrue(all(item == geometry[0] for item in geometry))

    def test_departure_changes_the_physical_path_before_it_can_change_the_image(self):
        for geometry in ("crossing", "intercept", "edge"):
            trial = case(geometry=geometry)
            left, right = (Scene(trial, future) for future in ("return", "departure"))
            for i in range(67):
                t = i / SENSOR_HZ
                target, other = left.actors(t)
                self.assertEqual(right.actors(t), (target if i < 30 else None, other))
                a, b = left.render(ORIGIN, t), right.render(ORIGIN, t)
                for x, y in zip(a, b):
                    self.assertEqual(np.array_equal(x, y), i < 66)
                if 30 <= i < 66:
                    self.assertFalse(np.any(a[2] == 1))
                    self.assertTrue(np.any(a[2] == 2))

    def test_swapping_hidden_identities_cannot_change_color_or_depth_at_any_pose(self):
        for side in (-1, 1):
            pair = case(geometry="symmetric", side=side, appearance="equal")
            a, b = (Scene(dict(pair, assignment=sign), "return") for sign in (1, -1))
            start = a.actors(0)[0]
            self.assertEqual(start, a.actors(29 / SENSOR_HZ)[0])
            for i in range(90):
                t = i / SENSOR_HZ
                pose = (0.5, 0.04, side * (0.3 - i / 180))
                rgb, depth, owner = a.render(pose, t)
                other_rgb, other_depth, other_owner = b.render(pose, t)
                self.assertTrue(np.array_equal(rgb, other_rgb))
                self.assertTrue(np.array_equal(depth, other_depth))
                if i < 66:
                    self.assertTrue(np.array_equal(owner, other_owner))
                    if i >= 30:
                        self.assertFalse(owner.any())
                else:
                    self.assertEqual(a.actors(t), b.actors(t)[::-1])
                    for pos in a.actors(t):
                        self.assertEqual(pos[0], start[0])
                        self.assertAlmostEqual(abs(pos[1] - start[1]), 0.58)
                    self.assertTrue(np.array_equal(owner == 1, other_owner == 2))
                    self.assertTrue(np.array_equal(owner == 2, other_owner == 1))
                    self.assertEqual(len(detect_people(rgb, depth)), 2)

    def test_an_intercept_matches_lateral_motion_but_changes_depth(self):
        path = Scene(case(geometry="intercept"), "return")
        last = path.actors(29 / SENSOR_HZ)[0]
        previous = path.actors(28 / SENSOR_HZ)[0]
        expected = last[1] + (66 - 29) * (last[1] - previous[1])
        target, other = path.actors(66 / SENSOR_HZ)
        self.assertAlmostEqual(other[1], expected)
        self.assertGreater(abs(target[1] - expected), 1.0)
        self.assertEqual(target[0], last[0])
        self.assertGreater(last[0] - other[0], 0.3)

    def test_the_depth_intervention_is_invisible_until_both_people_can_emerge(self):
        for side in (-1, 1):
            trial = case(geometry="decoy", distance=3.45, side=side)
            worlds = [
                Scene(dict(trial, offset_m=offset), future)
                for offset, future in product(OFFSETS, ("return", "departure"))
            ]
            for i in range(66):
                t = i / SENSOR_HZ
                baseline = worlds[0].render(ORIGIN, t)
                for world in worlds[1:]:
                    for a, b in zip(baseline, world.render(ORIGIN, t)):
                        self.assertTrue(np.array_equal(a, b))
                if i >= 30:
                    _, depth, owner = baseline
                    self.assertFalse(depth.any())
                    self.assertFalse(owner.any())
            for index, world in enumerate(worlds):
                rgb, depth, mask = world.render(ORIGIN, 66 / SENSOR_HZ)
                labels = [_actor(mask, d["box"]) for d in detect_people(rgb, depth)]
                self.assertCountEqual(labels, [2] if index % 2 else [1, 2])

    def test_depth_offsets_preserve_separation_and_the_predicted_intercept(self):
        reference = Scene(case(geometry="intercept", distance=3.45), "return")
        for offset in OFFSETS:
            scene = Scene(case(geometry="decoy", distance=3.45, offset_m=offset), "return")
            previous = scene.actors(0)
            for frame in range(1, 76):
                t = frame / SENSOR_HZ
                target, other = scene.actors(t)
                self.assertGreaterEqual(dist(target, other), 0.56)
                self.assertLess(dist(previous[1], other), 0.10)
                expected, intercept = reference.actors(t)
                self.assertEqual(target, expected)
                self.assertEqual(other[1], intercept[1])
                if frame >= 66:
                    self.assertAlmostEqual(target[0] - other[0], offset)
                previous = target, other

    def test_an_inward_turn_can_reveal_a_person_beyond_the_image_edge(self):
        for side in (-1, 1):
            path = Scene(case(geometry="edge", side=side), "return")
            for heading, count in ((0.25, 1), (0.07, 2)):
                pose = (0.55, 0.13 * side, heading * side)
                rgb, depth, mask = path.render(pose, 66 / SENSOR_HZ)
                objects = detect_people(rgb, depth)
                self.assertEqual(len(objects), count)
                self.assertEqual(
                    {_actor(mask, d["box"]) for d in objects}, {2} if count == 1 else {1, 2}
                )

    def test_occluded_paths_remain_continuous_and_separate(self):
        for geometry in GEOMETRIES:
            for sign in (1, -1) if geometry == "symmetric" else (1,):
                path = Scene(
                    case(geometry=geometry, assignment=sign, appearance="equal", distance=3.15), "return"
                )
                previous = path.actors(0)
                for i in range(1, 90):
                    pair = path.actors(i / SENSOR_HZ)
                    self.assertGreater(dist(*pair), 0.56)
                    for a, b in zip(previous, pair):
                        self.assertLess(dist(a, b), 0.10)
                    previous = pair

    def test_challenge_rejects_unknown_and_inconsistent_conditions(self):
        for fields in (
            dict(unexpected=True),
            dict(clear_frame=30),
            dict(clear_frame=True),
            dict(distance=float("nan")),
            dict(turn=1.0),
            dict(side=False),
            dict(assignment=-1),
            dict(geometry="decoy"),
            dict(geometry="decoy", offset_m=0.15),
            dict(geometry="decoy", offset_m=0.26, distance=3.15),
            dict(geometry="decoy", offset_m=0.14, clear_frame=48),
            dict(geometry="intercept", offset_m=0.14),
            dict(session=" "),
            dict(geometry="symmetric"),
            dict(geometry="invalid"),
            dict(appearance="unknown"),
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                Scene(case(**fields), "return")
        with self.assertRaises(ValueError):
            Scene(case(geometry="symmetric", appearance="equal"), "departure")
        with self.assertRaises(ValueError):
            Scene(case(), "other")
