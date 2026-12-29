"""Test the common observation boundary, decision clock and controller intervention."""

from hashlib import sha256
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow for closed-loop activity replay")

from robodatakit.memory_replay import Rule, rollout
from robodatakit.vla_scenario import APPROACH, SURVEY


def column(run, name):
    return [row[name] for row in run["frames"]]


class RecordingRule(Rule):
    def reset(self):
        self.observations = []

    def predict(self, images, states, times, instruction):
        self.observations.append((images, states, times, instruction))
        return super().predict(images, states, times, instruction)


class ObservationTests(unittest.TestCase):
    def test_policy_receives_only_the_trailing_two_seconds_at_sensor_rate(self):
        policy = RecordingRule()
        for scene in ("brief", "clear"):
            run = rollout(scene, "pursuit", policy)
            decisions = [i for i, r in enumerate(run["frames"]) if r["proposal"] is not None]
            self.assertEqual(decisions, list(range(0, len(run["frames"]), 15)))
            self.assertEqual(len(policy.observations), len(decisions))
            for tick, (images, states, times, instruction) in zip(decisions, policy.observations):
                rows = run["frames"][max(0, tick - 30) : tick + 1]
                self.assertEqual(instruction, APPROACH)
                self.assertEqual(images.shape, (len(rows), 48, 48, 3))
                self.assertEqual(images.dtype, np.uint8)
                self.assertEqual(states.shape, (len(rows), 4))
                self.assertEqual(states.dtype, np.float32)
                np.testing.assert_allclose(times, [r["t"] for r in rows])
                np.testing.assert_array_equal(states, [r["state"] for r in rows])
                self.assertEqual(
                    [sha256(image.tobytes()).hexdigest() for image in images],
                    [r["view_sha256"] for r in rows],
                )

    def test_relabeling_the_scoring_mask_cannot_change_steering_or_decisions(self):
        original = rollout("brief", "pursuit", Rule())
        with patch("robodatakit.memory_replay._actor", return_value=2):
            changed = rollout("brief", "pursuit", Rule())
        for key in ("view_sha256", "state", "proposal", "action", "control", "pose"):
            self.assertEqual(column(original, key), column(changed, key))
        self.assertEqual(original["outcome"], "verified")
        self.assertEqual(changed["outcome"], "wrong_person")

    def test_survey_ignores_even_a_current_track(self):
        states = np.array([[1, 1, 3, 0]])
        self.assertEqual(Rule().predict(None, states, None, SURVEY), "wander")
        self.assertEqual(Rule().predict(None, states, None, APPROACH), "approach")
        with self.assertRaises(ValueError):
            Rule().predict(None, states, None, "unknown")


class ClockTests(unittest.TestCase):
    def test_arrival_precedes_a_simultaneous_call_and_a_later_arrival_skips_it(self):
        on_time = rollout("clear", "pursuit", Rule(), delay_ms=1000)
        late = rollout("clear", "pursuit", Rule(), delay_ms=1001)
        self.assertEqual(on_time["summary"]["skipped"], 0)
        self.assertEqual(on_time["frames"][15]["action"], "approach")
        self.assertEqual(on_time["frames"][15]["due_frame"], 30)
        frames = late["frames"]
        self.assertEqual(frames[0]["due_frame"], 16)
        self.assertTrue(frames[15]["busy"])
        self.assertIsNone(frames[15]["proposal"])
        self.assertTrue(all(r["action"] == "wait" and r["age_ms"] is None for r in frames[:16]))
        self.assertEqual(frames[16]["action"], "approach")
        self.assertAlmostEqual(frames[16]["age_ms"], 16000 / 15, places=3)
        self.assertEqual(frames[16]["pose"], frames[0]["pose"])
        self.assertNotEqual(frames[17]["pose"], frames[0]["pose"])
        self.assertEqual(frames[30]["due_frame"], 46)
        self.assertEqual(late["summary"]["skipped"], len(range(15, len(frames), 30)))

    def test_completion_at_the_horizon_never_reaches_the_controller(self):
        run = rollout("clear", "pursuit", Rule(), delay_ms=12000)
        summary = run["summary"]
        self.assertEqual(summary["outcome"], "timeout")
        self.assertEqual((summary["calls"], summary["skipped"], summary["pending"]), (1, 11, 1))
        self.assertIsNone(summary["age_ms"])
        self.assertEqual(run["frames"][0]["due_frame"], len(run["frames"]))
        self.assertEqual(set(column(run, "action")), {"wait"})
        self.assertEqual(len(set(column(run, "pose"))), 1)

    def test_replay_cannot_mix_an_applied_tape_with_proposals_or_latency(self):
        for delay in (-1, 0.1, True):
            with self.assertRaises(ValueError):
                rollout("clear", "fixed", Rule(), delay_ms=delay)
        for tape, policy, delay in [
            ([], None, 0),
            (["bad"], None, 0),
            (["wait"], Rule(), 0),
            (["wait"], None, 1),
        ]:
            with self.assertRaises(ValueError):
                rollout("clear", "fixed", policy, tape=tape, delay_ms=delay)


class InterventionTests(unittest.TestCase):
    def test_replay_freezes_applied_activities_and_recomputes_controller_feedback(self):
        source = rollout("brief", "pursuit", Rule(), delay_ms=32)
        tape = column(source, "action")
        self.assertNotEqual(tape[0], source["frames"][0]["proposal"])
        same = rollout("brief", "pursuit", None, tape=tape)
        other = rollout("brief", "fixed", None, tape=tape)
        for run in (same, other):
            self.assertEqual(column(run, "action"), tape)
            self.assertEqual(run["summary"]["calls"], 0)
            self.assertEqual(set(column(run, "proposal")), {None})
            self.assertIsNone(run["summary"]["age_ms"])
        self.assertEqual(same["outcome"], "verified")
        self.assertEqual(other["outcome"], "censored")
        for key in ("control", "pose", "view_sha256"):
            self.assertEqual(column(same, key), column(source, key))
            self.assertNotEqual(column(other, key), column(source, key))

    def test_short_tape_is_censored_and_full_horizon_without_a_stop_times_out(self):
        short = rollout("clear", "fixed", None, tape=["wait"] * 179)
        full = rollout("clear", "fixed", None, tape=["wait"] * 180)
        self.assertEqual(short["outcome"], "censored")
        self.assertEqual(full["outcome"], "timeout")

    def test_single_target_outage_separates_measurement_loss_from_track_expiry(self):
        clean = rollout("clear", "pursuit", Rule())
        outage = rollout("outage", "pursuit", Rule())
        for key in ("view_sha256", "state", "pose"):
            self.assertEqual(column(clean, key)[:30], column(outage, key)[:30])
        self.assertFalse(clean["events"])
        self.assertEqual(outage["events"], [dict(lost=32, recovered=45, within_three_s=True)])
        frames = outage["frames"]
        self.assertEqual(frames[30]["state"][:2], [1, 0])
        self.assertEqual(frames[32]["state"][:2], [0, 0])
        self.assertNotEqual(frames[29]["track"], frames[45]["track"])
        self.assertEqual(frames[32]["teacher"], "wait")
        self.assertEqual(frames[32]["action"], "approach")
        self.assertEqual(outage["summary"]["disagree_frames"], 13)
        self.assertEqual(outage["summary"]["wrong_switches"], 0)

    def test_return_and_departure_share_a_prefix_but_only_one_recovers(self):
        returning = rollout("extended", "pursuit", Rule())
        gone = rollout("departure", "pursuit", Rule())
        for run in (returning, gone):
            self.assertEqual(run["frames"][30]["action"], "wait")
            self.assertEqual(run["frames"][45]["action"], "wait")
            self.assertEqual(run["frames"][60]["action"], "wander")
        self.assertEqual(column(returning, "state")[:66], column(gone, "state")[:66])
        self.assertEqual(returning["events"], [dict(lost=30, recovered=66, within_three_s=True)])
        self.assertEqual(returning["frames"][75]["action"], "approach")
        self.assertEqual(returning["outcome"], "verified")
        self.assertEqual(gone["summary"]["unresolved"], 1)
        self.assertIsNone(gone["summary"]["final_gap_m"])
        self.assertEqual(set(column(gone, "actor")[30:]), {None})
        self.assertEqual(gone["outcome"], "timeout")
