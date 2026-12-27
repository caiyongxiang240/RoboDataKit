"""Check reproducibility and locate behavioral changes on a common sensor clock."""

from copy import deepcopy
import json
import unittest

import numpy as np

from robodatakit.scenario import Scenario, run_scenario, survey
from robodatakit.scenario_control import PursuitConfig
from robodatakit.scenario_diagnostics import first_differences, verify_trace
from robodatakit.scenario_sensor import Camera


def roundtrip(trace):
    return json.loads(json.dumps(trace, allow_nan=False))


class VerificationTests(unittest.TestCase):
    def test_replay_preserves_nondefault_world_settings_and_recorded_motion(self):
        motion = np.arange(120).reshape(24, 5) / 10000
        spec = Scenario(
            hold=0.1,
            duration=1.2,
            waypoints=[(0.8, 3.0, 0.5)],
            outages=[(0.2, 0.6, "both")],
        )
        for options in (
            dict(refresh_heading=False),
            dict(controller="pursuit", tuning=PursuitConfig(alpha=0.5, lead_s=0.08)),
        ):
            trace = roundtrip(
                run_scenario(spec, miss_limit=2, camera=Camera(depth_up=0.1), motion=motion, **options)
            )
            self.assertEqual(
                verify_trace(trace, motion=motion, policy="recover"),
                dict(method="recover", verified=True, frames=19),
            )
            for supplied in (None, motion + 1e-7):
                with self.assertRaisesRegex(ValueError, "motion_sha256"):
                    verify_trace(trace, motion=supplied)
        with self.assertRaisesRegex(ValueError, "motion_sha256"):
            verify_trace(run_scenario(spec), motion=motion)

    def test_recorded_actions_and_recomputed_decisions_are_distinct_checks(self):
        trace = run_scenario(Scenario(duration=0.4), survey)
        self.assertTrue(verify_trace(trace, policy="survey")["verified"])
        with self.assertRaisesRegex(ValueError, r"frame 0.action"):
            verify_trace(trace, policy="recover")
        with self.assertRaisesRegex(ValueError, "recover or survey"):
            verify_trace(trace, policy="unknown")
        # A learned policy can hold its previous decision between inference steps.
        trace["policy"] = dict(instruction="Continue the survey.", decision_stride=2)
        for i, row in enumerate(trace["frames"]):
            row["scores"] = None if i % 2 else [0.97, 0.02, 0.1]
        saved = deepcopy(trace)
        self.assertEqual(verify_trace(trace), dict(method="recorded_actions", verified=True, frames=7))
        self.assertEqual(saved, trace)

    def test_replay_checks_every_stage_even_when_summary_still_matches(self):
        trace = roundtrip(run_scenario(Scenario(duration=0.5)))
        for path, value in (
            (["time"], 0.5),
            (["tick"], 4),
            (["rgb_masked"], True),
            (["rgb"], 1),
            (["depth"], float("nan")),
            (["depth_hits"], 0),
            (["track_id"], 2),
            (["bearing_valid"], False),
            (["range_m"], None),
            (["robot", 0], 0.5),
            (["person", 1], 0.5),
            (["camera", "axes", 0, 0], 0.5),
            (["control", "speed_m_s"], 0.0),
            (["control", "heading_target_rad"], 1.0),
            (["action"], "wait"),
        ):
            bad = deepcopy(trace)
            node = bad["frames"][1]
            for k in path[:-1]:
                node = node[k]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "frame 1"):
                verify_trace(bad)

    def test_terminal_summary_cannot_hide_an_early_stop_or_extra_frame(self):
        trace = run_scenario(Scenario(distance=1.0, duration=1))
        self.assertTrue(trace["summary"]["success"])
        self.assertEqual(verify_trace(trace)["frames"], 6)
        for field in trace["summary"]:
            forged = deepcopy(trace)
            forged["summary"][field] = False if field == "success" else -1
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "summary." + field):
                verify_trace(forged)
        cut = deepcopy(trace)
        cut["frames"].pop()
        cut["summary"].update(frames=5, elapsed_s=4 / 15, success=False)
        with self.assertRaisesRegex(ValueError, "before termination"):
            verify_trace(cut)
        trace["frames"].append(dict(trace["frames"][-1], time=6 / 15, tick=20))
        trace["summary"].update(frames=7, elapsed_s=6 / 15)
        with self.assertRaisesRegex(ValueError, "after termination"):
            verify_trace(trace)

    def test_missing_fields_are_allowed_only_on_older_recordings(self):
        trace = run_scenario(Scenario(duration=0.2))
        for key in ("format", "miss_limit", "refresh_heading", "motion_sha256"):
            bad = deepcopy(trace)
            del bad[key]
            with self.assertRaisesRegex(ValueError, key):
                verify_trace(bad)
        for row in trace["frames"]:
            del row["bearing_valid"]
            del row["control"]["heading_target_rad"]
        with self.assertRaisesRegex(ValueError, "bearing_valid"):
            verify_trace(trace)
        for key in ("format", "miss_limit", "refresh_heading"):
            del trace[key]
        self.assertTrue(verify_trace(trace)["verified"])
        del trace["frames"][0]["control"]
        with self.assertRaisesRegex(ValueError, "control"):
            verify_trace(trace)


class DifferenceTests(unittest.TestCase):
    def test_outage_propagates_at_different_frames(self):
        left = run_scenario(Scenario(duration=1))
        right = run_scenario(Scenario(duration=1, outages=[(0.2, 0.6, "both")]))
        diff = first_differences(left, right)
        self.assertEqual(
            diff["sensor"], dict(frame=3, time_s=0.2, field="rgb_masked", left=False, right=True)
        )
        self.assertEqual((diff["perception"]["frame"], diff["perception"]["field"]), (3, "rgb"))
        self.assertEqual((diff["track"]["frame"], diff["track"]["field"]), (3, "range_m"))
        self.assertIsNone(diff["track"]["right"])
        self.assertEqual(diff["policy"]["frame"], 5)
        self.assertEqual(diff["control"]["frame"], 3)
        self.assertEqual(diff["control"]["field"], "control.speed_m_s")
        self.assertEqual(diff["pose"]["frame"], 4)
        self.assertIsNone(diff["termination"])
        self.assertEqual(diff, roundtrip(diff))

    def test_optional_scores_and_missing_channels_remain_distinct_from_zero(self):
        trace = run_scenario(Scenario(duration=0.2))
        other = roundtrip(trace)
        other["frames"][0]["control"]["steering"] = "track"
        other["frames"][0]["scores"] = [0.0, 1.0, 0.0]
        other["frames"][1]["robot"][1] += 1e-12
        self.assertTrue(all(v is None for v in first_differences(trace, other).values()))
        trace["frames"][0]["scores"] = [0.0, 0.8, 0.0]
        diff = first_differences(trace, other)
        self.assertEqual(diff["policy"]["field"], "scores")
        self.assertIsNone(diff["control"])

    def test_common_prefix_does_not_extend_a_shorter_run(self):
        short = run_scenario(Scenario(duration=0.2), lambda obs, history: "wait")
        long = run_scenario(Scenario(duration=0.4), lambda obs, history: "wait")
        diff = first_differences(short, long)
        self.assertEqual(
            diff.pop("termination"),
            dict(frame=4, time_s=4 / 15, field="frame_present", left=False, right=True),
        )
        self.assertTrue(all(v is None for v in diff.values()))
        other = deepcopy(short)
        other["summary"]["success"] = True
        self.assertEqual(first_differences(short, other)["termination"]["field"], "summary.success")
        for key in ("time", "tick"):
            invalid = deepcopy(long)
            invalid["frames"][-1][key] = 0
            with self.assertRaisesRegex(ValueError, key):
                first_differences(short, invalid)
