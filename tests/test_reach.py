"""Closed-loop evaluation, temporal alignment and LeRobot split integrity."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.reach import (
    ACTION_NAMES,
    DEMO_SEED,
    HORIZON,
    ROBOT_TYPE,
    STATE_NAMES,
    demonstrations,
    evaluate_reach,
    expert_policy,
    step_reach,
)


class Reach(unittest.TestCase):
    def test_teacher_zero_and_reproducible_initial_conditions(self):
        def zero(history):
            return np.zeros((len(history), 2), np.float32)

        expert = evaluate_reach(expert_policy, history=4)
        stopped = evaluate_reach(zero, history=1)
        self.assertEqual(expert, evaluate_reach(expert_policy, history=4))
        for name in ("in_domain", "shifted"):
            good, bad = expert[name], stopped[name]
            self.assertEqual((good["successes"], good["trials"], good["rate"]), (64, 64, 1.0))
            self.assertEqual(bad["rate"], 0)
            self.assertGreaterEqual(bad["mean_final_distance"], 0.35)
            self.assertEqual(good["example"]["goal"], bad["example"]["goal"])
            path = good["example"]["path"]
            self.assertEqual(len(path), HORIZON + 1)
            self.assertEqual(bad["example"]["path"], [path[0]] * (HORIZON + 1))
        json.dumps(expert, allow_nan=False)

    def test_demonstration_alignment_and_independent_goal_streams(self):
        states, actions = demonstrations()
        self.assertEqual(states.shape, (80, HORIZON, 6))
        self.assertEqual(actions.shape, (80, HORIZON, 2))
        self.assertTrue(np.max(np.abs(actions)) <= 1)
        before = states[:, :-1].reshape(-1, 6)
        after = step_reach(before, actions[:, :-1].reshape(-1, 2))
        np.testing.assert_array_equal(after, states[:, 1:].reshape(-1, 6))
        batches = []

        def capture(history):
            self.assertEqual(history.shape, (11, 3, 6))
            self.assertEqual(history.dtype, np.float32)
            batches.append(history)
            return expert_policy(history)

        evaluate_reach(capture, history=3, seed=DEMO_SEED, trials=11)
        self.assertEqual(len(batches), 2 * HORIZON)
        for offset in (0, HORIZON):
            first, second = batches[offset : offset + 2]
            np.testing.assert_array_equal(first[:, 0], first[:, 2])
            np.testing.assert_array_equal(second[:, :2], first[:, 1:])
            np.testing.assert_array_equal(second[:, -1], step_reach(first[:, -1], expert_policy(first)))
        goals = np.vstack((states[:, 0, 4:], batches[0][:, 0, 4:], batches[HORIZON][:, 0, 4:]))
        self.assertEqual(len(np.unique(goals, axis=0)), 102)
        radius = np.max(np.abs(goals), axis=1)
        self.assertTrue((radius[:-11] <= 0.60).all())
        self.assertTrue(((radius[-11:] >= 0.75) & (radius[-11:] <= 0.90)).all())

    def test_saturation_wall_contact_and_invalid_predictions(self):
        state = np.array([[0.98, 0.0, 0.0, 0.0, 0.25, -0.25]], np.float32)
        actual = step_reach(state, [[2, -2]])
        np.testing.assert_allclose(actual, [[1, -0.035, 0, -0.35, 0.25, -0.25]])
        np.testing.assert_allclose(step_reach(actual, [[-1, 0]])[0, :1], [0.965])
        for command in ([[np.nan, 0]], [[np.inf, 0]], [[0, 0, 0]], [1, 2]):
            with self.assertRaises(ValueError):
                step_reach(state, command)
        for kwargs in ({"history": 0}, {"history": 1, "trials": 0}, {"history": 1, "seed": -1}):
            with self.assertRaises(ValueError):
                evaluate_reach(expert_policy, **kwargs)

    def test_final_position_alone_does_not_pass(self):
        # A late impulse violates the speed criterion three steps before the end.
        # Even after settling for the last two steps, the hold streak is too short.
        t = 0

        def pulse(history):
            nonlocal t
            phase = t % HORIZON
            t += 1
            if phase < HORIZON - 3:
                return expert_policy(history)
            command = np.zeros((len(history), 2), np.float32)
            if phase == HORIZON - 3:
                command[:, 0] = 0.5
            return command

        for result in evaluate_reach(pulse, history=1).values():
            self.assertLess(result["mean_final_distance"], 0.06)
            self.assertEqual(result["rate"], 0)

    @unittest.skipUnless(find_spec("pandas") and find_spec("sklearn"), "requires curation extras")
    def test_export_preserves_robot_metadata_and_fixed_holdout(self):
        from examples.make_reach_demo import make_demo

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "reach"
            report = make_demo(path)
            with self.assertRaises(FileExistsError):
                make_demo(path)
            self.assertTrue(report["leakage"]["passed"])
            self.assertTrue(report["partition"]["fixed"])
            self.assertEqual(sorted(report["train_ids"]), list(range(64)))
            self.assertEqual(sorted(report["validation_ids"]), list(range(64, 80)))
            for name, count in (("train", 64), ("validation", 16)):
                info = json.loads((path / "subsets" / name / "meta/info.json").read_text())
                self.assertEqual(info["robot_type"], ROBOT_TYPE)
                self.assertEqual(info["total_frames"], count * HORIZON)
                self.assertEqual(info["features"]["observation.state"]["names"], list(STATE_NAMES))
                self.assertEqual(info["features"]["action"]["names"], list(ACTION_NAMES))
                self.assertEqual(report["export"][name]["table_audit"], "PASS")
