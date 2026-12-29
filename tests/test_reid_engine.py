"""Test which evidence can change the next identity decision and the next exposure."""

from copy import deepcopy
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the identity camera")

from robodatakit import reid_engine as engine
from tests.test_reid_scene import case


OBSERVE = dict(arm="Observe", method="abstain", observe=True, threshold=0.70, confirmations=3)
EDGE = case(geometry="edge", distance=3.45, appearance="distinct")
APPROACH = dict(action="approach", turn=0, reason="Follow the enrolled person.")


class _Probe:
    """Request forward motion at every policy call, including calls with no evidence."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1
        self.calls = []

    def decide(self, images, states, times, poses, captures):
        self.calls.append((images, states, times, poses, captures))
        return APPROACH.copy()


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.camera = engine.Camera(EDGE, "return")
        cls.left = engine.simulate(EDGE, "return", OBSERVE, _Probe(), camera=cls.camera)
        cls.right = engine.simulate(EDGE, "departure", OBSERVE, _Probe())
        twin = case(geometry="symmetric", distance=3.45, appearance="equal")
        cls.a, cls.b = (
            engine.simulate(dict(twin, assignment=sign), "return", OBSERVE, _Probe()) for sign in (1, -1)
        )

    def test_a_departure_changes_the_hidden_gap_before_the_images_diverge(self):
        self.assertIsNotNone(self.left["frames"][30]["gap_m"])
        self.assertIsNone(self.right["frames"][30]["gap_m"])
        self.assertEqual(
            engine.compare(self.left, self.right),
            dict(equal_frames=66, first_input=66, symmetric=False),
        )

    def test_a_changed_image_prediction_command_or_pose_breaks_the_prefix(self):
        for index, key, value in (
            (65, "image", "other"),
            (29, "candidates", []),
            (45, "proposal", None),
            (45, "turn", 1),
            (46, "control", {}),
            (46, "pose", (0, 0, 0)),
        ):
            broken = deepcopy(self.right)
            broken["frames"][index][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                engine.compare(self.left, broken)

    def test_comparisons_require_the_registered_intervention_and_horizon(self):
        early = dict(EDGE, clear_frame=65)
        for left, right in (
            (self.left, self.left),
            (self.left, dict(self.right, case=dict(EDGE, side=-1))),
            (self.left, dict(self.right, setting=dict(OBSERVE, threshold=0.8))),
            (self.left, dict(self.right, frames=self.right["frames"][:65])),
            (dict(self.left, case=early), dict(self.right, case=early)),
            (self.b, self.b),
            (self.a, dict(self.b, frames=self.b["frames"][:-1])),
        ):
            with self.assertRaises(ValueError):
                engine.compare(left, right)

    def test_swapping_equal_people_preserves_every_input_and_never_resolves_identity(self):
        self.assertEqual(
            engine.compare(self.a, self.b),
            dict(equal_frames=225, first_input=None, symmetric=True),
        )
        for first, second in zip(self.a["frames"][66:], self.b["frames"][66:]):
            self.assertEqual(first["labels"], second["labels"][::-1])
            self.assertEqual(len(first["candidates"]), 2)
            self.assertEqual(first["state"], "unknown")
            self.assertIsNone(first["chosen"])
            self.assertEqual(first["action"], "wait")
        broken = deepcopy(self.b)
        broken["frames"][-1]["chosen"] = 1
        with self.assertRaises(ValueError):
            engine.compare(self.a, broken)

    def test_a_turn_changes_the_next_view_and_allows_three_fresh_confirmations(self):
        hold = dict(OBSERVE, arm="Abstain", observe=False)
        returning = engine.simulate(EDGE, "return", hold, _Probe(), camera=self.camera)
        departed = engine.simulate(EDGE, "departure", hold, _Probe())
        self.assertIsNone(engine.compare(returning, departed)["first_input"])
        static = returning["frames"]
        active = self.left["frames"]
        self.assertEqual(static[45]["image"], active[45]["image"])
        self.assertEqual(static[45]["action"], "wait")
        self.assertEqual((active[45]["action"], active[45]["turn"]), ("wander", -1))
        self.assertLess(active[46]["pose"][2], static[46]["pose"][2])
        self.assertNotEqual(static[46]["image"], active[46]["image"])
        self.assertEqual(active[45]["pose"][:2], active[75]["pose"][:2])
        self.assertEqual(static[66]["labels"], [2])
        self.assertIn(1, active[66]["labels"])
        self.assertEqual([f["actor"] for f in active[66:69]], [None, None, 1])
        self.assertEqual(active[75]["action"], "approach")

    def test_observation_turns_respect_time_angle_and_a_resettable_budget(self):
        observer = engine.Observer(True)
        match = dict(state="unknown", age_s=0.8, bearing_rad=0.12)
        for change in (dict(age_s=0.79), dict(bearing_rad=-0.119)):
            self.assertEqual(observer.decide(APPROACH, dict(match, **change))[:2], ("wait", 0))
        for sign in (1, -1, -1, 1):
            turn = observer.decide(APPROACH, dict(match, bearing_rad=sign * 0.12))
            self.assertEqual(turn[:2], ("wander", sign))
        self.assertEqual(observer.decide(APPROACH, match)[:2], ("wait", 0))
        observer.decide(APPROACH, dict(state="known"))
        self.assertEqual(observer.decide(APPROACH, match)[:2], ("wander", 1))
        self.assertEqual(engine.Observer(None).decide(APPROACH, match)[:2], ("approach", 0))

    def test_loss_of_a_binding_stops_an_existing_approach_between_policy_calls(self):
        never = dict(OBSERVE, arm="Never", method="never", observe=False)
        frames = engine.simulate(EDGE, "return", never, _Probe(), camera=self.camera)["frames"]
        self.assertEqual(frames[0]["action"], "approach")
        for f in frames[1:15]:
            self.assertIsNone(f["proposal"])
            self.assertEqual(f["requested"], "approach")
            self.assertIsNone(f["track"])
            self.assertIsNone(f["range_m"])
            self.assertEqual(f["control"]["action"], "wait")
            self.assertEqual(f["pose"], frames[1]["pose"])

    def test_repeated_policy_calls_never_reuse_detections_from_before_the_screen(self):
        frames = self.a["frames"]
        self.assertEqual(frames[29]["actor"], 1)
        for f in frames[30:66]:
            self.assertEqual(f["state"], "missing")
            self.assertEqual(f["candidates"], [])
            self.assertIsNone(f["held_from"])
            self.assertIsNone(f["track"])
            self.assertIsNone(f["range_m"])
            self.assertEqual((f["requested"], f["action"]), ("approach", "wait"))
            self.assertEqual(f["pose"], frames[30]["pose"])

    def test_policy_windows_restart_and_ignore_private_labels_and_visibility(self):
        probe = _Probe()
        camera = self.camera
        capture = camera.capture

        def relabel(index, pose):
            image, view, detections, labels, visible = capture(index, pose)
            return image, view, detections, [3 - x for x in labels], not visible

        engine.simulate(EDGE, "return", OBSERVE, probe, camera=camera)
        original = probe.calls
        with patch.object(camera, "capture", relabel):
            changed = engine.simulate(EDGE, "return", OBSERVE, probe, camera=camera)
        self.assertEqual(probe.resets, 2)
        self.assertEqual(changed["frames"][0]["actor"], 2)
        self.assertEqual(self.left["outcome"], "verified")
        self.assertEqual(changed["outcome"], "wrong_person")
        self.assertEqual(len(original), len(probe.calls))
        self.assertEqual(
            list(map(engine.public, self.left["frames"])), list(map(engine.public, changed["frames"]))
        )
        for i, (first, second) in enumerate(zip(original, probe.calls)):
            for x, y in zip(first, second):
                np.testing.assert_array_equal(x, y)
            _, states, times, poses, captures = second
            end = i * 15 + 1
            rows = changed["frames"][max(0, end - 31) : end]
            np.testing.assert_array_equal(times, [r["t"] for r in rows])
            np.testing.assert_array_equal(captures, times)
            np.testing.assert_array_equal(poses, [r["pose"] for r in rows])
            for row, state in zip(rows, states):
                if row["chosen"] is None:
                    np.testing.assert_array_equal(state, np.zeros(4))

    def test_cached_exposures_cannot_cross_worlds(self):
        for challenge, future in ((EDGE, "departure"), (dict(EDGE, side=-1), "return")):
            with self.subTest(future=future), self.assertRaises(ValueError):
                engine.simulate(challenge, future, OBSERVE, _Probe(), camera=self.camera)

    def test_the_reference_side_requires_two_people_at_enrollment(self):
        key, view, detections, labels, visible = self.camera.capture(0, (0.0, 0.0, 0.0))
        single = key, view, detections[:1], labels[:1], visible
        with patch.object(self.camera, "capture", return_value=single):
            with self.assertRaisesRegex(ValueError, "enrollment"):
                engine.simulate(EDGE, "return", OBSERVE, _Probe(), camera=self.camera)
