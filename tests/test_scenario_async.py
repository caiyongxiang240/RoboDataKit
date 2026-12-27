"""Exercise closed-loop behavior at exposure, inference and command boundaries."""

from copy import deepcopy
import json
import unittest

from robodatakit.scenario import CASES, Scenario, run_scenario
from robodatakit.scenario_async import run_latency, verify_latency
from robodatakit.scenario_control import PursuitConfig
from robodatakit.scenario_eval import score_trace
from robodatakit.scenario_sensor import motion_csv
from robodatakit.scenario_timing import Timing


def clock(**kwargs):
    return Timing(rgb_hz=10, depth_hz=10, decision_hz=10, **kwargs)


def save(trace):
    return json.loads(json.dumps(trace, allow_nan=False))


class AsyncTests(unittest.TestCase):
    def test_zero_delay_matches_synchronous_decisions_and_poses(self):
        for case in CASES:
            for controller in ("fixed", "pursuit"):
                with self.subTest(case=case, controller=controller):
                    spec = Scenario(case)
                    old = run_scenario(spec, controller=controller)
                    new = run_latency(spec, controller=controller)
                    self.assertEqual(new["skipped"], [])
                    self.assertEqual(len(old["frames"]), len(new["decisions"]))
                    for i, (a, b) in enumerate(zip(old["frames"], new["decisions"])):
                        self.assertEqual(b["apply"] / new["hz"], a["time"])
                        self.assertEqual((b["rgb"], b["depth"]), (i, i))
                        self.assertEqual(a["rgb"], b["detected"])
                        for key in ("robot", "person", "track_id", "range_m", "bearing", "action"):
                            self.assertEqual(a[key], b[key])
                    summary = new["summary"]
                    self.assertEqual(summary["sensor_arrival"], old["summary"]["success"])
                    self.assertEqual(summary["verified"], score_trace(old)["verified_arrival"])
                    self.assertEqual(summary["final_gap_m"], old["summary"]["distance_m"])
                    for key in ("losses", "recoveries"):
                        self.assertEqual(summary[key], old["summary"][key])

    def test_horizon_includes_exact_boundary_and_final_command_delivery(self):
        spec = Scenario(duration=0.58, speed=1, turn=0)
        # 0.58 * 50 rounds below 29. The integer clock still contains the 29th tick.
        timing = Timing(rgb_hz=50, depth_hz=50, decision_hz=50)
        fast = run_latency(spec, timing, policy="survey")
        self.assertEqual(len(fast["decisions"]), 30)
        self.assertEqual(fast["decisions"][-1]["start"], timing.ticks(580))
        self.assertAlmostEqual(fast["summary"]["robot"][0], 0.58)
        tail = run_latency(spec, clock(command_ms=60), policy="survey")
        self.assertEqual(tail["decisions"][-1]["apply"], timing.ticks(560))
        self.assertAlmostEqual(tail["summary"]["robot"][0], 0.52)
        default = run_latency(spec, policy="survey")
        self.assertEqual(default["summary"]["end"] / default["hz"], 8 / 15)

    def test_only_inference_occupies_the_policy_worker(self):
        spec = Scenario(duration=0.5)
        busy = run_latency(spec, clock(inference_ms=200))
        queued = run_latency(spec, clock(command_ms=200))
        self.assertEqual([d["rgb"] for d in busy["decisions"]], [0, 2, 4])
        self.assertEqual([e["reason"] for e in busy["skipped"]], ["busy"] * 3)
        self.assertEqual([d["rgb"] for d in queued["decisions"]], list(range(6)))
        self.assertEqual(queued["skipped"], [])
        self.assertEqual(busy["decisions"][0]["apply"], queued["decisions"][0]["apply"])

    def test_previous_activity_remains_active_until_the_next_delivery(self):
        calls = []

        def policy(obs, history):
            self.assertFalse(hasattr(obs, "person"))
            self.assertEqual(history, tuple(calls))
            action = "wait" if history else "wander"
            calls.append((obs, action))
            return action

        spec = Scenario(duration=0.3, speed=1, turn=0)
        trace = save(run_latency(spec, clock(inference_ms=40, command_ms=20), policy=policy))
        first, second = trace["decisions"][:2]
        self.assertEqual((first["apply"], second["apply"]), (180, 480))
        # The stop request starts at 100 ms. Motion continues until it arrives at 160 ms.
        self.assertAlmostEqual(second["robot"][0], 0.1)
        self.assertAlmostEqual(trace["summary"]["robot"][0], 0.1)
        self.assertEqual(verify_latency(trace), dict(verified=True, policy="recorded", decisions=4))
        self.assertEqual(len(calls), 4)

    def test_late_commands_expire_by_age_and_pending_commands_never_move_the_robot(self):
        spec = Scenario(duration=0.3, speed=1, turn=0)
        for ttl, status, travel in ((100, "expired", 0), (180, "applied", 0.12)):
            timing = clock(inference_ms=70, command_ms=50, deadline_ms=90, ttl_ms=ttl)
            trace = run_latency(spec, timing, policy="survey")
            rows = trace["decisions"]
            self.assertGreater(rows[0]["due"], timing.ticks(timing.deadline_ms))
            self.assertEqual([r["status"] for r in rows], [status, status, "pending", "pending"])
            self.assertTrue(all(r["apply"] is None for r in rows if r["status"] != "applied"))
            self.assertAlmostEqual(trace["summary"]["robot"][0], travel)
            self.assertTrue(verify_latency(save(trace))["verified"])

    def test_confirmation_requires_distinct_sources_for_the_range_measurement(self):
        spec = Scenario(duration=0.5, distance=1.05, sway=0)
        timing = Timing(rgb_hz=1, depth_hz=30, decision_hz=30, max_age_ms=1000, max_skew_ms=1000)
        repeated = run_latency(spec, timing)
        self.assertEqual(len(repeated["decisions"]), 16)
        self.assertTrue(all(r["rgb"] == 0 and r["detected"] for r in repeated["decisions"]))
        self.assertFalse(repeated["summary"]["sensor_arrival"])
        # Switching back to depth after each color interruption still reuses packet zero.
        masked = Scenario(
            "approach_center",
            duration=0.3,
            distance=1.05,
            outages=((0.05, 0.10, "rgb"), (0.15, 0.20, "rgb"), (0.25, 0.30, "rgb")),
        )
        alternating = Timing(rgb_hz=20, depth_hz=1, decision_hz=20, max_age_ms=800, max_skew_ms=800)
        self.assertFalse(run_latency(masked, alternating)["summary"]["sensor_arrival"])
        fresh = run_latency(spec, Timing(rgb_hz=10, depth_hz=10, decision_hz=120))
        self.assertEqual(len(fresh["decisions"]), 6)
        self.assertEqual([s["reason"] for s in fresh["skipped"]], ["no_new_input"] * 55)
        self.assertTrue(fresh["summary"]["verified"])

    def test_reusing_an_image_does_not_refresh_the_pursuit_estimate(self):
        timing = Timing(rgb_hz=5, depth_hz=20, decision_hz=20, max_skew_ms=200)
        rows = run_latency(Scenario(duration=0.2), timing, controller="pursuit")["decisions"]
        self.assertEqual([r["rgb"] for r in rows], [0, 0, 0, 0, 1])
        self.assertTrue(all(r["detected"] for r in rows))
        self.assertEqual(
            [r["control"]["steering"] for r in rows], ["track", "predict", "predict", "predict", "track"]
        )
        self.assertAlmostEqual(rows[3]["control"]["estimate_age_s"], 0.15)
        self.assertEqual(rows[4]["control"]["estimate_age_s"], 0)

    def test_replay_rejects_lookahead_and_tampering(self):
        timing = clock(
            arrival_overrides=[["rgb", 0, 250]], depth_delay_ms=10, inference_ms=40, command_ms=20
        )
        trace = save(run_latency(Scenario(duration=0.5), timing))
        self.assertFalse(trace["packets"]["rgb"][0]["accepted"])
        self.assertEqual(trace["decisions"][0]["depth"], 0)
        self.assertTrue(verify_latency(trace)["verified"])
        for path, value in (
            (("decisions", 0, "depth"), 1),  # The next depth capture is still in flight.
            (("decisions", 0, "apply"), 301),  # The worker has not finished.
            (("decisions", 0, "action"), "wait"),
            (("packets", "rgb", 0, "accepted"), True),
            (("packets", "depth", 0, "depth"), 0),
            (("skipped", 0, "reason"), "busy"),
            (("summary", "verified"), True),
        ):
            bad = deepcopy(trace)
            node = bad
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify_latency(bad)

    def test_replay_compares_clock_ticks_exactly_even_on_a_high_frequency_clock(self):
        timing = Timing(rgb_hz=229, depth_hz=233, decision_hz=239)
        trace = save(run_latency(Scenario(duration=0.04), timing))
        self.assertTrue(verify_latency(trace)["verified"])
        self.assertGreater(trace["summary"]["end"], 10**9)
        trace["summary"]["end"] += 0.25
        with self.assertRaises(ValueError):
            verify_latency(trace)

    def test_recorded_motion_and_tuned_pursuit_survive_json_replay(self):
        csv = "gx,gy,gz,nj1,nj2,head_joint\n" + "".join(f"0,0,-1,{i / 1000},0,0\n" for i in range(30))
        motion = motion_csv(csv.encode())
        trace = run_latency(
            Scenario(duration=0.7),
            Timing(depth_hz=11, rgb_delay_ms=12, gait_phase_ticks=-3, mount_pitch_rad=0.02),
            controller="pursuit",
            tuning=PursuitConfig(alpha=0.8),
            motion=motion,
        )
        self.assertTrue(verify_latency(save(trace), motion=motion)["verified"])
        for supplied in (None, motion + 0.001):
            with self.assertRaises(ValueError):
                verify_latency(trace, motion=supplied)
