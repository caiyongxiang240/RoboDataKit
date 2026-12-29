"""Check signed motion, exposure-aligned odometry and shared-request controller replays."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the active camera")

from robodatakit import active_engine as engine, bench_events, pair_world
from robodatakit.batch_store import _encode, digest
from robodatakit.bench_engine import policy_for
from robodatakit.bench_plan import load_plan
from robodatakit.search_policy import make_policy
from robodatakit.vla_scenario import APPROACH
from tests.test_pair_world import case

SPEC = dict(mode="single-scan", seed=29)


class _Scan:
    """Hold still and then issue one scan opposite to the default direction."""

    def reset(self):
        self.calls = []

    def decide(self, images, states, times, odometry, captures):
        self.calls.append((states, times, odometry, captures))
        if len(self.calls) == 5:
            return dict(action="wander", turn=-1, estimate=-0.13)
        return dict(action="wait", turn=0)


class _History:
    def __init__(self, spec, turn):
        self.policy = policy_for(spec)
        self.turn = turn

    def reset(self):
        self.policy.reset()

    def decide(self, images, states, times, odometry, captures):
        action = self.policy.predict(images, states, times, APPROACH)
        return dict(action=action, turn=self.turn if action == "wander" else 0)


class ActiveEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trial = case(delay_ms=60)
        cls.probe = _Scan()
        cls.left, cls.right = (
            engine.simulate(cls.trial, f, SPEC, cls.probe, inference_ms=20)
            for f in ("return", "departure")
        )
        path = Path(__file__).resolve().parents[1] / "examples/benchmark.json"
        cls.spec = make_policy("History", load_plan(path, all_seeds=True)["policies"], 29)[0]

    def test_legacy_fixed_steering_matches_every_original_frame_and_score(self):
        previous = pair_world.simulate(self.trial, "return", self.spec)
        run = engine.simulate(self.trial, "return", self.spec, _History(self.spec, 0))
        self.assertEqual(run["views"], previous["views"])
        for frame in run["frames"]:
            self.assertEqual(frame["turn"], 0)
        self.assertEqual(
            [{k: v for k, v in f.items() if k not in ("decision", "turn")} for f in run["frames"]],
            previous["frames"],
        )
        score, _ = bench_events.analyze(previous, sensor=pair_world.rig(self.trial, "return"))
        self.assertEqual(score, engine.audit(run))
        for name, data in engine.inputs(previous).items():
            np.testing.assert_array_equal(data, engine.inputs(run)[name])

    def test_delayed_odometry_matches_the_exposure_and_live_calls(self):
        public = engine.inputs(self.right)
        self.assertTrue(np.isnan(public["captures"][0]))
        self.assertEqual(public["captures"][63], 62 / 15)
        frames = self.right["frames"]
        self.assertNotEqual(frames[63]["pose"], frames[62]["pose"])
        np.testing.assert_array_equal(public["odometry"][63], frames[62]["pose"])
        for j, call in enumerate(self.probe.calls):
            end = j * 15 + 1
            for k, values in zip(("states", "times", "odometry", "captures"), call):
                np.testing.assert_array_equal(values, public[k][max(end - 31, 0) : end])

    def test_delivery_latches_both_action_and_direction_before_motion(self):
        pursuit = engine.simulate(
            self.trial, "departure", SPEC, _Scan(), controller="pursuit", inference_ms=20
        )
        for run in (self.right, pursuit):
            frames = run["frames"]
            self.assertEqual(frames[60]["decision"]["turn"], -1)
            self.assertEqual([frames[i]["turn"] for i in (60, 61, 75, 76)], [0, -1, -1, 0])
            self.assertEqual(frames[61]["pose"][2], 0)
            self.assertLess(frames[62]["pose"][2], 0)
            self.assertAlmostEqual(frames[76]["pose"][2], -0.09)
            self.assertEqual(engine.audit(run)["applied_frame"], 61)
            self.assertEqual(engine.audit(run)["swept_frame"], 70)

    def test_requested_sign_overrides_pursuit_memory_at_the_same_speed(self):
        original, signed = (
            engine.simulate(
                case(), "departure", self.spec, _History(self.spec, turn), controller="pursuit"
            )
            for turn in (0, 1)
        )
        a, b = (r["frames"][60]["control"] for r in (original, signed))
        self.assertEqual(a["steering"], "search")
        self.assertEqual(a["target_yaw_rate_rad_s"], -0.09)
        self.assertEqual(dict(a, target_yaw_rate_rad_s=0.09), b)
        self.assertEqual(engine.audit(original)["swept_frame"], engine.audit(signed)["swept_frame"])

    def test_busy_slots_and_expired_commands_cannot_turn_the_robot(self):
        probe = _Scan()
        run = engine.simulate(self.trial, "departure", SPEC, probe, inference_ms=1501)
        self.assertEqual(run["frames"][15]["status"], "busy")
        self.assertEqual(run["frames"][120]["decision"]["turn"], -1)
        self.assertTrue(all(f["turn"] == 0 for f in run["frames"]))
        score = engine.audit(run)
        self.assertEqual(score["expired"], len(probe.calls))
        self.assertIsNone(score["swept_frame"])

    def test_invalid_policy_outputs_cannot_bypass_steering(self):
        for action, turn in (
            ("approach", 1),
            ("wait", -1),
            ("wander", True),
            ("wander", 1.0),
            ("wander", 2),
        ):
            probe = _Scan()
            probe.decide = lambda *args: dict(action=action, turn=turn)
            with self.subTest(action=action, turn=turn), self.assertRaises(ValueError):
                engine.simulate(self.trial, "return", SPEC, probe)

    def test_shared_prefix_includes_the_prediction_before_a_turn(self):
        observed = engine.compare(self.left, self.right)
        self.assertEqual(observed["decision_frame"], 75)
        for key, value in (("estimate", 0.1), ("turn", 1)):
            broken = deepcopy(self.left)
            broken["frames"][60]["decision"][key] = value
            with self.assertRaisesRegex(ValueError, "common prefix"):
                engine.compare(broken, self.right)

    def test_reject_changed_command_pose_or_clock_with_a_resealed_header(self):
        run = json.loads(_encode(self.right))
        engine.audit(run)
        for index, key, value in (
            (61, "turn", 1),
            (61, "action", "wait"),
            (62, "pose", [0, 0, 0]),
            (61, "control", {}),
            (60, "decision", None),
            (1, "source", {}),
        ):
            bad = deepcopy(run)
            bad["frames"][index][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                engine.audit(bad)
        run["job"]["timing"]["rgb_delay_ms"] = 0
        run["key"] = digest(run["job"])
        with self.assertRaises(ValueError):
            engine.audit(run)

    def test_shared_requests_follow_the_shorter_trajectory_and_idle_afterwards(self):
        for ctrl, other, side in (("pursuit", "fixed", 1), ("fixed", "pursuit", -1)):
            live = engine.simulate(
                case(side=side),
                "return",
                self.spec,
                _History(self.spec, 1),
                controller=ctrl,
                inference_ms=20,
            )
            replay = engine.replay(live, other)
            engine.audit(replay, source=live)
            a, b = live["frames"], replay["frames"]
            self.assertEqual(len(a) < len(b), ctrl == "pursuit")
            self.assertEqual(len(a) > len(b), ctrl == "fixed")
            for f, g in zip(a, b):
                self.assertEqual((f["proposal"], f["turn"]), (g["proposal"], g["turn"]))
            for f in b[len(a) :]:
                if f["decision"] is not None:
                    self.assertEqual(f["decision"], dict(action="wait", turn=0))
            replay["replay"]["frames"] -= 1
            with self.assertRaisesRegex(ValueError, "source"):
                engine.audit(replay, source=live)
            with self.assertRaises(ValueError):
                engine.replay(replay, ctrl)
