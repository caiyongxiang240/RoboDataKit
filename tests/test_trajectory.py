"""Deterministic checks of the v0.2 CLI, numerical results and interval semantics."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from examples.make_motion_demo import make_motion_demo
from robodatakit import check
from robodatakit.cli import main
from robodatakit.trajectory import TrajectoryMonitor


LIMITS = Path(__file__).resolve().parents[1] / "examples/motion.json"
STATIC = dict(idle_speed=0.5, idle_range=0.03, idle_seconds=0.5)


def simulate(positions, config, commands=None):
    """Scalar state and two command channels, 10 Hz."""
    events = []

    def record(rule, detail, **payload):
        events.append({"rule": rule, **payload})

    info = {"fps": 10, "features": {"observation.state": {"shape": [1]}, "action": {"shape": [2]}}}
    monitor = TrajectoryMonitor(config, info, 0.2, record)
    for k, q in enumerate(positions):
        loc = dict(file="test", row=k, episode=0, frame=k)
        u = [0, 0] if commands is None else commands[k]
        monitor.push({"observation.state": [q], "action": u, "timestamp": k / 10}, loc)
    monitor.reset()
    return events, monitor.summary()


class TrajectoryTests(unittest.TestCase):
    def test_cli_round_trip_and_legacy_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            root, out = Path(temp) / "data", Path(temp) / "report.json"
            make_motion_demo(root)
            self.assertNotIn("trajectory", check(root))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(
                    main(["check", str(root), "--trajectory", str(LIMITS), "--json", str(out)]), 0
                )
            actual = json.loads(out.read_text())
            self.assertEqual((actual["errors"], actual["warnings"]), (0, 4))
            self.assertEqual(actual["status"], "WARN")
            hits = {h["rule"]: h for h in actual["examples"]}
            for rule, ep, frame, value in (
                ("joint_speed", 0, 5, 4),
                ("joint_acceleration", 0, 4, 30),
                ("action_jump", 1, 3, 0.7),
            ):
                h = hits[rule]
                self.assertEqual((h["episode"], h["frame"], h["axes"]), (ep, frame, [0]))
                self.assertAlmostEqual(h["values"][0], value, places=4)
            idle = hits["stationary_segment"]
            self.assertEqual((idle["episode"], idle["frame"], idle["end_frame"]), (2, 0, 5))
            self.assertEqual(actual["trajectory"]["stationary_seconds"], 0.5)

    def test_no_thresholds_collect_only_stats(self):
        hits, stats = simulate([0, -1, -1], {})
        self.assertEqual(hits, [])
        self.assertEqual(stats["peak_abs"]["joint_speed"], [10.0])
        self.assertEqual(stats["peak_abs"]["joint_acceleration"], [100.0])
        self.assertIsNone(stats["stationary_seconds"])

    def test_action_mask_sign_and_state_error_are_independent(self):
        hits, _ = simulate([None, 2], {"max_action_step": [None, 0.5]}, [[0, 1], [10, 0]])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["axes"], [1])
        self.assertEqual(hits[0]["values"], [-1])
        hits, _ = simulate([1, 0], {"max_speed": 1}, [None, [99, 99]])
        self.assertEqual([e["rule"] for e in hits], ["joint_speed"])
        self.assertEqual(hits[0]["values"], [-10])

    def test_report_multiple_axes_once(self):
        hits, _ = simulate([1, 1], {"max_action_step": 0.5}, [[1, 5], [2, 4]])
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["axes"], [0, 1])
        self.assertEqual(hits[0]["values"], [1, -1])

    def test_slow_drift_is_not_a_stop(self):
        # Speed is only 0.2 but over half a second the range would be 0.1.
        hits, _ = simulate([i * 0.02 for i in range(30)], STATIC)
        self.assertEqual(hits, [])

    def test_rolling_candidate_keeps_real_stop_after_drift(self):
        hits, _ = simulate([0, 0.02, 0.04, 0.06, 0.06, 0.06, 0.06, 0.06], STATIC)
        self.assertEqual([(h["frame"], h["end_frame"]) for h in hits], [(2, 7)])

    def test_two_stops_with_one_jump(self):
        hits, stats = simulate([0] * 10 + [1] * 6, STATIC)
        self.assertEqual([(h["frame"], h["end_frame"]) for h in hits], [(0, 9), (10, 15)])
        self.assertAlmostEqual(stats["stationary_seconds"], 1.4)

    def test_static_end_by_range(self):
        hits, _ = simulate([0] * 6 + [0.04] * 6, STATIC)
        self.assertEqual([(h["frame"], h["end_frame"]) for h in hits], [(0, 5), (6, 11)])

    def test_too_short_or_interrupted(self):
        for values in ([0] * 5, [0] * 4 + [None] + [0] * 4):
            hits, _ = simulate(values, STATIC)
            self.assertEqual(hits, [])

    def test_invalid_settings(self):
        for bad in (
            {"idle_speed": 1},
            {"max_speed": -1},
            {"max_speed": True},
            {"max_speed": [None]},
            {"max_acceleration": float("nan")},
            {"max_speed_typo": 1},
            {**STATIC, "idle_seconds": 0},
        ):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                simulate([1], bad)
