"""Regression checks for measured activities, clock lineage and recovery denominators."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import unittest

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the benchmark audit")

from robodatakit.bench_engine import execute
from robodatakit.bench_events import analyze, searches
from robodatakit.bench_plan import jobs_for, load_plan
from robodatakit.bench_score import evaluate
from tests.test_bench_engine import Probe, episode


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = load_plan(Path(__file__).resolve().parents[1] / "examples/benchmark.json", all_seeds=True)
        cls.cases = {j["id"]: j for j in jobs_for(plan, arms=("baseline",)) if j["policy"]["seed"] == 29}

    def test_expired_departure_has_requests_without_applied_activity_or_motion(self):
        job = dict(
            self.cases["departure-1"],
            split="development",
            timing=dict(inference_ms=1100, command_ms=20, deadline_ms=1000),
        )
        run = execute(job)
        metrics, events = analyze(run)
        for field, value in evaluate(run).items():
            self.assertEqual(metrics[field], value)
        self.assertEqual((metrics["requested_frame"], metrics["expired"], metrics["busy"]), (60, 8, 7))
        self.assertEqual(len(events), 8)
        self.assertTrue(all(e["status"] == "expired" and e["applied_frame"] is None for e in events))
        self.assertEqual(metrics["search_intervals"], 0)
        self.assertIsNone(metrics["applied_frame"])
        self.assertIsNone(metrics["swept_frame"])
        self.assertIsNone(metrics["max_sweep_rad"])

    def test_command_renewal_preserves_a_scan_but_only_motion_crosses_the_threshold(self):
        job = episode(2, command_ms=20)
        scene = job["world"]["scene"]
        scene.update(outages=[[0, 2, "both"]], speed=0, turn=0)
        stationary, events = analyze(execute(job, policy=Probe("wander")))
        self.assertEqual((stationary["requested_frame"], stationary["applied_frame"]), (0, 1))
        self.assertEqual(events[0]["sweep_rad"], 0)
        self.assertIsNone(stationary["swept_frame"])

        scene.update(turn=0.04)
        run = execute(job, policy=Probe("wander"))
        saved = deepcopy(run)
        moving, events = analyze(run)
        self.assertEqual((moving, events), analyze(json.loads(json.dumps(run))))
        self.assertEqual(run, saved)
        self.assertEqual(moving["search_intervals"], 1)
        self.assertGreater(moving["swept_frame"], events[1]["applied_frame"])
        self.assertEqual(events[0]["swept_frame"], moving["swept_frame"])
        self.assertEqual(events[0]["search_end"], 29)
        self.assertAlmostEqual(events[0]["sweep_rad"], run["frames"][-1]["pose"][2])
        self.assertIsNone(analyze(run, sweep_rad=0.1)[0]["swept_frame"])

    def test_reacquisition_resets_the_heading_reference_even_if_the_command_does_not_change(self):
        job = episode(2)
        job["world"]["scene"].update(outages=[[0, 0.2, "both"], [1, 1.4, "both"]], speed=0, turn=0.12)
        score, events = analyze(execute(job, policy=Probe("wander")))
        self.assertEqual(score["search_intervals"], 2)
        self.assertEqual([(e["search_start"], e["search_end"]) for e in events], [(0, 3), (17, 21)])
        self.assertGreater(sum(e["sweep_rad"] for e in events), 0.05)
        self.assertLess(score["max_sweep_rad"], 0.05)
        self.assertIsNone(score["swept_frame"])

    def test_one_call_can_own_multiple_searches(self):
        job = episode(1)
        job["world"]["scene"].update(outages=[[0, 0.2, "both"], [0.4, 0.9, "both"]], speed=0, turn=0.2)
        run = execute(job, policy=Probe("wander"))
        score, events = analyze(run)
        first, second = searches(run)
        self.assertEqual(score["search_intervals"], 2)
        self.assertEqual(len(events), 1)
        self.assertEqual((first["frame"], second["frame"]), (0, 0))
        self.assertEqual((first["search_start"], second["search_start"]), (0, 8))
        self.assertIsNone(first["swept_frame"])
        self.assertIsNotNone(second["swept_frame"])
        self.assertEqual(second["swept_frame"], events[0]["swept_frame"])
        for threshold in (0, -1, float("inf"), True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                searches(run, threshold)

    def test_clock_distinguishes_a_busy_slot_from_pending_work_and_checks_the_latched_command(self):
        run = execute(episode(3, inference_ms=1100, command_ms=20))
        metrics, events = analyze(run)
        self.assertEqual([e["frame"] for e in events], [0, 30])
        self.assertEqual([e["applied_frame"] for e in events], [17, None])
        self.assertEqual((metrics["busy"], metrics["pending"], metrics["applied"]), (1, 1, 1))
        for i, field, bad in (
            (0, "complete", 0),
            (0, "due", 0),
            (15, "status", None),
            (30, "status", "applied"),
            (1, "proposal", "wait"),
            (16, "action", "approach"),
            (18, "issued_frame", None),
            (19, "tick", 0),
            (19, "age_ms", 0.0),
            (21, "gap_m", 5),
            (22, "pose", (0, 0, 0)),
        ):
            trial = deepcopy(run)
            trial["frames"][i][field] = bad
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"frame {i}"):
                analyze(trial)

    def test_controller_replay_detects_changes_before_the_next_pose(self):
        for controller, field, value in (("fixed", "moving", False), ("pursuit", "speed_m_s", 0.0)):
            run = execute(dict(episode(1), controller=controller))
            analyze(run)
            run["frames"][-1]["control"][field] = value
            with self.subTest(controller=controller), self.assertRaisesRegex(ValueError, "control"):
                analyze(run)

    def test_a_held_sample_cannot_change_and_a_discarded_capture_cannot_reappear(self):
        job = episode(1, rgb_hz=5, depth_hz=5, arrival_overrides=[["rgb", 1, 500]])
        run = execute(job)
        analyze(run)
        frames = run["frames"]
        self.assertEqual(frames[2]["held_from"], 0)
        self.assertIsNone(frames[3]["source"]["rgb"])
        for i, field, value in ((2, "held_from", 1), (2, "view_sha256", "changed")):
            trial = deepcopy(run)
            trial["frames"][i][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                analyze(trial)
        for field, value in (("index", 1), ("capture", 0), ("available", 999999)):
            trial = deepcopy(run)
            trial["frames"][6]["source"]["rgb"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "sensor lineage"):
                analyze(trial)

    def test_wrong_ticks_include_terminal_observation_but_duration_ends_at_the_last_pose(self):
        run = execute(self.cases["nearest-test"])
        score, _ = analyze(run)
        self.assertTrue(score["wrong_episode"])
        self.assertEqual((score["wrong_commands"], score["wrong_intervals"]), (74, 1))
        self.assertAlmostEqual(score["wrong_seconds"], 73 / 15)
        self.assertEqual(score["min_gap_m"], min(f["gap_m"] for f in run["frames"]))

    def test_full_recovery_window_late_return_and_right_censoring(self):
        job = episode(2)
        job["world"]["scene"].update(outages=[[1, 1.6, "both"]])
        run = execute(job, policy=Probe())
        score, _ = analyze(run, recovery_s=7 / 15)
        self.assertEqual((score["complete_losses"], score["complete_recovered"]), (1, 1))
        late, _ = analyze(run, recovery_s=0.4)
        self.assertEqual(
            (late["late_recovered"], late["recovered"], late["unresolved_losses"]), (1, 0, 0)
        )
        short, _ = analyze(run)
        self.assertEqual(
            (short["recovered"], short["complete_losses"], short["censored_losses"]), (1, 0, 0)
        )

        job["world"]["scene"].update(outages=[[1, 2, "both"]])
        run = execute(job, policy=Probe())
        short, _ = analyze(run)
        self.assertEqual((short["censored_losses"], short["unresolved_losses"]), (1, 1))
        long, _ = analyze(run, recovery_s=0.5)
        self.assertEqual((long["censored_losses"], long["unresolved_losses"]), (0, 1))
