"""Check which observations can establish or change the identity of a person."""

from copy import deepcopy
import json
from math import atan2, hypot, inf, nan, pi
import unittest

from robodatakit.reid_selector import METHODS, Selector, _forecast

ORIGIN = (0.0, 0.0, 0.0)


def person(x=3.5, y=0.0, *, feature=(1, 0), pixel=80, pose=ORIGIN):
    dx, dy = x - pose[0], y - pose[1]
    return dict(
        box=[pixel - 8, 15, pixel + 8, 35],
        feature=list(feature),
        score=0.9,
        range_m=hypot(dx, dy),
        bearing_rad=atan2(dy, dx) - pose[2],
    )


def enrolled(method="abstain", **options):
    policy = Selector(method, **options)
    d = person()
    policy.step(0, [d], ORIGIN, reference_box=d["box"])
    return policy


class IdentityEvidenceTests(unittest.TestCase):
    def test_enrollment_is_a_single_external_binding_for_every_method(self):
        bystander, target = person(2.5, 0.4, pixel=44), person()
        for method in METHODS:
            with self.subTest(method=method):
                selector = Selector(method)
                match = selector.step(0, [bystander, target], ORIGIN, reference_box=target["box"])
                self.assertEqual((match["state"], match["best"], match["chosen"]), ("known", 1, 1))
                self.assertEqual(match["unmatched"], 0)
                self.assertEqual([row["confidence"] for row in match["candidates"]], [0, 1])
                with self.assertRaises(ValueError):
                    selector.step(0.1, [target], ORIGIN, reference_box=target["box"])

    def test_forced_selectors_compare_different_evidence_on_identical_inputs(self):
        people = [
            person(2.5, 0.3, feature=(0, 1), pixel=64),
            person(4.0, 0, feature=(0, 1), pixel=80),
            person(3.5, -0.12, pixel=96),
        ]
        for method, expected in (("nearest", 0), ("motion", 1), ("appearance", 2), ("fused", 2)):
            match = enrolled(method).step(0.1, people, ORIGIN)
            self.assertEqual(match["chosen"], expected)
            self.assertEqual([d["range_m"] for d in match["candidates"]], [d["range_m"] for d in people])
            self.assertEqual(len({d["track"] for d in match["candidates"]}), 3)

    def test_unmatched_mass_prevents_a_lone_impostor_from_scoring_one(self):
        obs = [person(2.75)]
        for method in METHODS:
            row = enrolled(method).step(0.1, obs, ORIGIN)
            weights = [c["confidence"] for c in row["candidates"]]
            self.assertAlmostEqual(sum(weights) + row["unmatched"], 1)
            json.dumps(row, allow_nan=False)
            if method in ("abstain", "fused"):
                self.assertGreater(row["unmatched"], 0.99)
                self.assertEqual(row["chosen"], 0 if method == "fused" else None)

    def test_decay_relaxes_only_the_motion_factor_after_a_gap(self):
        for age in (0.01, 2.4):
            with self.subTest(age=age):
                people = [person(x=3.56, y=0.93, feature=(0.9, 0.1))]
                full, decay = [
                    enrolled(method).step(age, people, ORIGIN)["candidates"][0]
                    for method in ("abstain", "decay")
                ]
                for cue in ("motion", "appearance", "depth"):
                    self.assertEqual(decay[cue], full[cue])
                weight = full["depth"] * full["appearance"] * full["motion"] ** (1 / (1 + age**2))
                self.assertAlmostEqual(decay["confidence"], weight / (weight + 0.06))
                gain = decay["confidence"] - full["confidence"]
                if age < 0.1:
                    self.assertAlmostEqual(gain, 0, places=4)
                else:
                    self.assertGreater(gain, 0.1)

    def test_each_ablation_removes_exactly_one_factor(self):
        for method, distractor in (
            ("no_appearance", person(feature=(0, 1))),
            ("no_depth", person(2.8)),
            ("no_motion", person(y=0.90)),
        ):
            with self.subTest(method=method):
                full = enrolled().step(0.1, [distractor], ORIGIN)
                masked = enrolled(method).step(0.1, [distractor], ORIGIN)
                self.assertEqual(full["state"], "unknown")
                self.assertEqual(masked["state"], "known")
                self.assertAlmostEqual(masked["candidates"][0]["confidence"], 1 / 1.06)
                for cue in ("motion", "appearance", "depth"):
                    self.assertEqual(full["candidates"][0][cue], masked["candidates"][0][cue])

    def test_swapping_equal_candidates_does_not_authorize_a_match(self):
        twins = [person(y=offset, pixel=pixel) for offset, pixel in [(0.58, 60), (-0.58, 100)]]
        for order in (twins, twins[::-1]):
            selector = enrolled(threshold=0.4, confirmations=1)
            row = selector.step(2.5, order, ORIGIN)
            self.assertEqual((row["chosen"], row["state"]), (None, "unknown"))
            self.assertAlmostEqual(
                row["candidates"][0]["confidence"], row["candidates"][1]["confidence"]
            )
            # One candidate leaves the image. The remaining person has supplied no new identity cue.
            self.assertIsNone(selector.step(2.6, order[:1], ORIGIN)["chosen"])

    def test_reference_is_immutable_and_private_labels_are_ignored(self):
        selector = Selector("appearance")
        target = person()
        selector.step(0, [target], ORIGIN, reference_box=target["box"])
        target["feature"].reverse()
        people = [dict(person(), actor=2, track=31, future="departure"), dict(target, actor=1, track=8)]
        before = deepcopy(people)
        result = selector.step(0.1, people, ORIGIN)
        self.assertEqual(result["chosen"], 0)
        self.assertEqual(people, before)
        selector.reset()
        target = person()
        selector.step(0, [target], ORIGIN, reference_box=target["box"])
        people[0].update(actor=1, track=87, future="return")
        self.assertEqual(result, selector.step(0.1, people, ORIGIN))


class IdentityMemoryTests(unittest.TestCase):
    def test_missing_and_ambiguous_frames_leave_the_accepted_position_unchanged(self):
        selector = enrolled()
        gap = selector.step(0.1, [], ORIGIN)
        self.assertEqual((gap["state"], gap["unmatched"], gap["best"]), ("missing", 1, None))
        unknown = selector.step(0.2, [person(2, 0.5, feature=(0, 1))], ORIGIN)
        self.assertEqual(unknown["state"], "unknown")
        self.assertAlmostEqual(unknown["age_s"], 0.2)
        self.assertAlmostEqual(unknown["bearing_rad"], 0)

    def test_reacquisition_requires_uninterrupted_fresh_evidence(self):
        selector = enrolled()
        selector.step(0.1, [], ORIGIN)
        target = person()
        self.assertIsNone(selector.step(0.2, [target], ORIGIN)["chosen"])
        with self.assertRaises(ValueError):
            selector.step(0.2, [target], ORIGIN)
        self.assertIsNone(selector.step(0.3, [target], ORIGIN)["chosen"])
        # A low-confidence proposal breaks the streak on the very same temporary track.
        selector.step(0.4, [person(feature=(0, 1))], ORIGIN)
        frames = [selector.step(i / 10, [target], ORIGIN) for i in (5, 6, 7, 8)]
        self.assertEqual([r["chosen"] for r in frames], [None, None, 0, 0])
        self.assertEqual([r["age_s"] for r in frames], [0.5, 0.6, 0, 0])

    def test_changing_the_track_or_skipping_capture_intervals_restarts_confirmation(self):
        for t, detection in ((0.1, person(pixel=135)), (0.9, person())):
            selector = enrolled()
            rows = [selector.step(t + i / 15, [detection], ORIGIN) for i in range(3)]
            self.assertEqual([r["chosen"] for r in rows], [None, None, 0])
            self.assertEqual(rows[-1]["candidates"][0]["track"], 2)

    def test_camera_translation_and_rotation_do_not_change_the_target_forecast(self):
        selector = enrolled()
        for i in range(1, 9):
            pose = i / 20, -i / 40, i / 30
            detection = person(y=i / 25, pose=pose)
            match = selector.step(i / 10, [detection], pose)
            self.assertEqual(match["state"], "known")
            self.assertAlmostEqual(match["candidates"][0]["depth"], 1)
        missing = selector.step(1.8, [], (0.7, -0.1, 0.4))
        self.assertAlmostEqual(missing["bearing_rad"], atan2(0.72 + 0.1, 3.5 - 0.7) - 0.4)
        self.assertAlmostEqual(missing["age_s"], 1)

    def test_forecast_rejects_pixel_drift_and_limits_an_outlier_and_long_extrapolation(self):
        stationary = [(i / 15, 3.5, i * 0.0035) for i in range(9)]
        self.assertEqual(_forecast(stationary, 3.0), (3.5, stationary[-1][2]))
        moving = [(i / 15, 3.5, i / 30) for i in range(9)]
        moving[3] = (3 / 15, 3.5, -1)
        self.assertAlmostEqual(_forecast(moving, 1)[1], 8 / 30 + 0.5)
        self.assertAlmostEqual(_forecast([(0, 3.5, 0), (0.1, 3.5, -1)], 10)[1], -5.5)

    def test_never_control_has_zero_coverage_after_enrollment(self):
        selector = enrolled("never")
        for i in range(1, 30):
            match = selector.step(i / 15, [person()], ORIGIN)
            self.assertIsNone(match["chosen"])
            self.assertGreater(match["candidates"][0]["confidence"], 0.9)


class IdentityContractTests(unittest.TestCase):
    def test_reject_invalid_settings_and_incomplete_enrollment(self):
        for args in (
            ("invalid",),
            ("fused", nan),
            ("motion", True),
            ("motion", 1.1),
            ("nearest", 0.5, True),
            ("never", 0.5, 0),
        ):
            with self.assertRaises(ValueError):
                Selector(*args)
        s = Selector("abstain")
        d = person()
        for people in ([], [d, d], [person(pixel=120)]):
            with self.assertRaises(ValueError):
                s.step(0, people, ORIGIN, reference_box=d["box"])
        with self.assertRaises(ValueError):
            s.step(0, [d], ORIGIN)
        self.assertEqual(s.step(0, [d], ORIGIN, reference_box=d["box"])["chosen"], 0)

    def test_rejected_inputs_do_not_advance_the_session(self):
        selector = enrolled()
        for t in (True, nan, -1, 0):
            with self.assertRaises(ValueError):
                selector.step(t, [], ORIGIN)
        for pose in (None, [1, 2], (0, nan, 0)):
            with self.assertRaises(ValueError):
                selector.step(0.1, [person()], pose)
        for update in (
            dict(range_m=0),
            dict(bearing_rad=pi + 0.1),
            dict(range_m=inf),
            dict(score=1.1),
            dict(box=[0, 0, 1, 0]),
            dict(feature=[0, 0]),
            dict(feature=[1, 0, 0]),
        ):
            with self.assertRaises(ValueError):
                selector.step(0.1, [dict(person(), **update)], ORIGIN)
        self.assertEqual(selector.step(0.1, [person()], ORIGIN)["chosen"], 0)
