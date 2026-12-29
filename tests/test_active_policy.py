"""Isolate timing, direction and the memory used by the public recovery policies."""

from importlib.util import find_spec
from math import atan2, hypot, pi
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to load the mobile policy checkpoints")

from robodatakit.active_policy import ARMS, build, command
from robodatakit.batch_store import digest
from robodatakit.bench_plan import load_plan

ROOT = Path(__file__).resolve().parents[1]
TIMERS = dict(
    legacy=dict(wait_calls=0, scan_calls=3, pause_calls=3),
    revised=dict(wait_calls=0, scan_calls=1, pause_calls=3),
)
# Keep the probability unchanged during the gap. Only geometry can trigger an early scan.
MODEL = dict(prior=0.5, survival=[1.0] * 6, weights=[0.0] * 6 + [0.5, 0.0], samples=28, gaps=2)


def _window(second, sign=1, return_at=None):
    """A mirrored walk at 0.4 m/s. The last visible exposure is at one second."""
    end = second * 15
    times = np.arange(max(0, end - 30), end + 1) / 15
    images = np.zeros((len(times), 48, 48, 3), dtype=np.uint8)
    states = np.zeros((len(times), 4), dtype=np.float32)
    for i, t in enumerate(times):
        if t <= 1 or (return_at is not None and t >= return_at):
            y = sign * (0.65 + 0.4 * t)
            states[i] = 1, 1, hypot(3.3, y), atan2(y, 3.3)
    return images, states, times, np.zeros((len(times), 3)), times.copy()


def _rollout(policy, *, sign=1, return_at=None):
    policy.reset()
    return [policy.decide(*_window(t, sign, return_at)) for t in range(10)]


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = load_plan(ROOT / "examples/benchmark.json", all_seeds=True)["policies"]

    def build(self, arm):
        return build(arm, self.models, 29, timers=TIMERS, model=MODEL)

    def test_checkpoint_controls_and_both_timer_cadences(self):
        for arm, searches in (
            ("History", [4, 5, 6, 7, 8, 9]),
            ("Wait once", [5, 6, 7, 8, 9]),
            ("Hold", []),
            ("Legacy timer", [4, 5, 6]),
            ("Selected timer", [4, 8]),
        ):
            with self.subTest(arm=arm):
                spec, policy = self.build(arm)
                self.assertEqual(spec["seed"], 29)
                rows = _rollout(policy)
                self.assertEqual([r["action"] for r in rows[:2]], ["approach", "approach"])
                self.assertEqual([i for i, r in enumerate(rows) if r["action"] == "wander"], searches)
                self.assertTrue(all(r["turn"] == 0 and r["memory"] is None for r in rows))
                if arm == "Hold":
                    self.assertTrue(all(r["action"] == "wait" for r in rows[2:]))
                    self.assertEqual(_rollout(policy, return_at=5)[5]["action"], "approach")

    def test_wait_limit_and_uncertainty_trigger_are_inclusive(self):
        def requested(age, probability, bearing=0.0, sigma=0.0, arm="Active"):
            state = dict(age_s=age, return_probability=probability, bearing_rad=bearing, sigma_rad=sigma)
            return command(arm, state, "wander", None)[0]

        self.assertEqual(requested(2.59, 0.9), "wait")
        self.assertEqual(requested(2.60, 0.9), "wander")
        self.assertEqual(requested(1.74, 0.25), "wait")
        self.assertEqual(requested(1.75, 0.25), "wander")
        for sign in (-1, 1):
            self.assertEqual(requested(0.99, 0.5, sign * 0.36, 0.02), "wait")
            self.assertEqual(requested(1.0, 0.5, sign * 0.36, 0.009), "wait")
            self.assertEqual(requested(1.0, 0.5, sign * 0.36, 0.01), "wander")
        self.assertEqual(requested(1.0, 0.5, 0, pi, "Masked"), "wait")

    def test_signed_turn_deadband_and_pause(self):
        for bearing, expected in [(-0.04, -1), (-0.039, 0), (0.039, 0), (0.04, 1)]:
            _, policy = self.build("Active")
            policy.reset()
            policy.decide(*_window(0))
            memory = dict(age_s=2.6, return_probability=0.5, bearing_rad=bearing, sigma_rad=0)
            with patch.object(policy.memory, "update", return_value=memory):
                first = policy.decide(*_window(3))
                pause = policy.decide(*_window(4))
            self.assertEqual((first["action"], first["turn"]), ("wander", expected))
            self.assertEqual((pause["action"], pause["turn"]), ("wait", 0))

    def test_timing_and_direction_interventions_change_separate_outputs(self):
        for sign in (-1, 1):
            for arm, starts, direction in (
                ("Timing only", [2, 6], 0),
                ("Direction only", [4, 8], sign),
                ("Masked", [4, 8], 0),
                ("Active", [2, 6], sign),
                ("GRU", [2, 6], sign),
            ):
                with self.subTest(arm=arm, sign=sign):
                    spec, policy = self.build(arm)
                    self.assertEqual(spec["model"], digest(MODEL))
                    self.assertEqual(spec["timer"], TIMERS["revised"])
                    rows = _rollout(policy, sign=sign)
                    self.assertEqual([i for i, r in enumerate(rows) if r["action"] == "wander"], starts)
                    self.assertEqual(
                        [r["turn"] for r in rows], [direction if i in starts else 0 for i in range(10)]
                    )
                    estimate = rows[2]["memory"]
                    if arm == "Masked":
                        self.assertEqual((estimate["bearing_rad"], estimate["velocity_m_s"]), (0.0, 0.0))
                        self.assertEqual(estimate["return_probability"], 0.5)
                    elif arm == "GRU":
                        self.assertAlmostEqual(estimate["velocity_m_s"], sign * 0.198, places=3)
                    else:
                        self.assertAlmostEqual(estimate["velocity_m_s"], sign * 0.4, places=6)

    def test_identical_public_prefixes_survive_reset_and_diverge_on_new_evidence(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                _, policy = self.build(arm)
                absent = _rollout(policy)
                returned = _rollout(policy, return_at=5)
                self.assertEqual(absent[:5], returned[:5])
                self.assertEqual(returned[5]["action"], "approach")
                self.assertNotEqual(absent[5]["action"], "approach")
                self.assertEqual(_rollout(policy), absent)

    def test_reject_unknown_arms_and_invalid_cadences(self):
        with self.assertRaises(ValueError):
            self.build("Future-aware")
        with self.assertRaises(ValueError):
            build(
                "Active",
                self.models,
                29,
                timers=dict(TIMERS, revised=dict(TIMERS["revised"], pause_calls=0)),
                model=MODEL,
            )
