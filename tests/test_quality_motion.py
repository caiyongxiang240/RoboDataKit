"""The quality module reuses v0.2 event semantics, plus a four-point jerk."""

from copy import deepcopy
import json
import unittest

import numpy as np

from robodatakit.quality_motion import inspect_motion


INFO = {"fps": 10, "features": {"observation.state": {"shape": [2]}, "action": {"shape": [1]}}}
IDLE = dict(idle_speed=0.01, idle_range=0.01, idle_seconds=0.2)


def sample(i, x, t=None):
    return {
        "episode_index": 0,
        "frame_index": i,
        "timestamp": i / 10 if t is None else t,
        "observation.state": [x, -2 * x],
        "action": [x],
    }


class QualityMotion(unittest.TestCase):
    def test_nonuniform_cubic_and_mask(self):
        rows = [sample(i, t**3, t) for i, t in enumerate([0.0, 0.09, 0.2, 0.28, 0.39, 0.50])]
        cfg = dict(max_jerk=[6.1, None], max_action_step=10)
        saved = deepcopy((rows, cfg))
        m = inspect_motion(rows, INFO, cfg)
        self.assertEqual((rows, cfg), saved)
        self.assertEqual(
            [m[k]["total"] for k in ("speed", "acceleration", "jerk", "action")], [5, 4, 3, 5]
        )
        np.testing.assert_allclose(m["jerk"]["peak_abs"], [6.0, 12.0])
        self.assertEqual(m["jerk"]["bad"], 0)
        self.assertAlmostEqual(m["jerk"]["peak_ratio"], 6 / 6.1)
        j = inspect_motion(rows, INFO, {"max_jerk": 5.9})["jerk"]
        self.assertEqual(j["bad"], 3)
        self.assertEqual(j["examples"], [2, 3, 4])
        self.assertAlmostEqual(j["peak_ratio"], 12 / 5.9)

    def test_no_windows_across_missing_frames_or_time_gaps(self):
        for interruption in ("hole", "bad_dt", "skip_frame", "clock_reset", "other_episode"):
            with self.subTest(interruption=interruption):
                a = [sample(i, 0) for i in range(4)]
                b = [sample(i, 100) for i in range(4, 8)]
                for entry in b:
                    if interruption == "bad_dt":
                        entry["timestamp"] += 1
                    if interruption == "clock_reset":
                        entry["timestamp"] -= 0.4
                    if interruption == "skip_frame":
                        entry["frame_index"] += 1
                    if interruption == "other_episode":
                        entry["episode_index"] += 1
                if interruption == "hole":
                    a.append(None)
                m = inspect_motion(
                    a + b,
                    INFO,
                    dict(max_speed=1, max_acceleration=1, max_jerk=1, max_action_step=1, **IDLE),
                )
                for k, n in (("speed", 6), ("action", 6), ("acceleration", 4), ("jerk", 2)):
                    self.assertEqual((m[k]["bad"], m[k]["total"]), (0, n))
                self.assertAlmostEqual(m["idle"]["bad"], 0.6)
                self.assertAlmostEqual(m["idle"]["total"], 0.6)
                self.assertEqual(m["idle"]["segments"], 2)

    def test_axis_hit_once_per_window_and_per_step_action(self):
        rows = [sample(i, x) for i, x in enumerate([0, 0, 2, 2, 2])]
        m = inspect_motion(rows, INFO, dict(max_speed=10, max_acceleration=10, max_action_step=3))
        self.assertEqual(m["speed"]["examples"], [2])
        self.assertEqual(m["speed"]["bad"], 1)
        self.assertEqual(m["speed"]["peak_ratio"], 4)
        self.assertEqual(m["acceleration"]["examples"], [1, 2])
        self.assertEqual(m["action"]["bad"], 0)
        self.assertEqual(m["action"]["peak_abs"], [2])
        self.assertFalse(m["jerk"]["enabled"])
        self.assertFalse(m["idle"]["enabled"])

    def test_no_measurement_or_no_limit(self):
        m = inspect_motion([None, sample(1, 0)], INFO, dict(max_jerk=2, **IDLE))
        self.assertTrue(m["jerk"]["enabled"])
        self.assertEqual(m["jerk"]["total"], 0)
        self.assertIsNone(m["jerk"]["peak_ratio"])
        self.assertIsNone(m["jerk"]["peak_abs"])
        self.assertEqual(m["idle"]["total"], 0)
        self.assertFalse(m["speed"]["enabled"])
        self.assertIsNone(m["action"]["peak_ratio"])
        self.assertEqual(set(m), {"speed", "action", "acceleration", "jerk", "idle"})

    def test_counts_are_uncapped_but_examples_are_bounded(self):
        m = inspect_motion([sample(i, i**3) for i in range(100)], INFO, dict(max_speed=0, max_jerk=0))
        self.assertEqual(m["jerk"]["bad"], 97)
        self.assertEqual(m["speed"]["bad"], 99)
        self.assertIsNone(m["speed"]["peak_ratio"])
        self.assertLessEqual(len(m["jerk"]["examples"]), 10)
        json.dumps(m, allow_nan=False)

    def test_invalid_limits_or_tolerance(self):
        for v in (-1, True, [None, None], [2], float("inf")):
            with self.subTest(v=v), self.assertRaises(ValueError):
                inspect_motion([], INFO, {"max_jerk": v})
        with self.assertRaises(ValueError):
            inspect_motion([], INFO, {"max_jerks": 5})
        with self.assertRaises(ValueError):
            inspect_motion([], INFO, {}, tolerance=float("nan"))
