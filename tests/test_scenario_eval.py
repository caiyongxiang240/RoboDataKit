"""Check the simulation clock, observation boundary and paired policy comparisons."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from robodatakit.cli import main
from robodatakit.scenario import ACTIONS, SENSOR_HZ, Scenario, World, recover, run_scenario
from robodatakit.scenario_control import PursuitConfig
from robodatakit.scenario_eval import evaluate, score_trace


class WorldTests(unittest.TestCase):
    def test_manual_decisions_match_policy_rollout(self):
        spec = Scenario(duration=1, outages=[(0.2, 0.6, "both")])
        for controller in ("fixed", "pursuit"):
            with self.subTest(controller=controller):
                world = World(spec, controller=controller)
                with self.assertRaises(RuntimeError):
                    world.trace()
                initial = world.observation
                with self.assertRaises(ValueError):
                    world.step("invalid")
                self.assertIs(world.observation, initial)
                history = []
                while not world.done:
                    obs = world.observation
                    self.assertEqual(obs.time, len(history) / SENSOR_HZ)
                    action = recover(obs, tuple(history))
                    history.append((obs, action))
                    self.assertIs(world.step(action), world.observation)
                self.assertIsNone(world.observation)
                with self.assertRaises(RuntimeError):
                    world.step("wait")
                self.assertEqual(world.trace(), run_scenario(spec, controller=controller))
                self.assertEqual(len(history), SENSOR_HZ + 1)
                self.assertEqual(world.trace()["frames"][-1]["control"]["speed_m_s"], 0)

    def test_waypoints_replace_default_motion_and_hold_the_final_position(self):
        path = [[1, 4, 1], [3, 2, -1]]
        spec = Scenario("approach_side", waypoints=path, move_after=0)
        path[0][1] = 100
        for time, x, y in ((0, 3, 0), (0.5, 3.5, 0.5), (1, 4, 1), (2, 3, 0), (3, 2, -1), (4, 2, -1)):
            self.assertEqual(spec.person(time), (x, y, spec.height))

    def test_overlapping_outages_end_on_the_first_unmasked_sample(self):
        spec = Scenario(
            duration=1, sway=0, outages=[[0, 0.2, "rgb"], [0.2, 0.6, "depth"], [0.4, 0.8, "rgb"]]
        )
        world = World(spec)
        samples = []
        while not world.done:
            samples.append(world.observation)
            world.step("wait")
        for i, obs in enumerate(samples):
            color = 3 <= i < 6 or i >= 12
            self.assertEqual(obs.rgb, color)
            self.assertEqual(any(p is not None for p in obs.pixels), color)
            self.assertEqual(obs.depth is None, 3 <= i < 9)
        # Depth alone cannot start a track. The third missing measurement retires the old one.
        self.assertEqual([s.track_id for s in samples], [None] * 3 + [1] * 5 + [None] * 4 + [2] * 4)
        self.assertEqual(score_trace(world.trace())["losses"], 1)

    def test_invalid_world_settings(self):
        for options in (
            dict(waypoints=[[0, 2, 0]]),
            dict(waypoints=[[1, 2, 3], [1, 3, 2]]),
            dict(waypoints=[[1, float("nan"), 0]]),
            dict(waypoints=[[1, 2]]),
            dict(outages=[[0, 1, "color"]]),
            dict(outages=[[0, 0, "rgb"]]),
            dict(outages=[[-1, 1, "depth"]]),
            dict(outages=[[False, 1, "both"]]),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Scenario(**options)
        with self.assertRaises(ValueError):
            World(Scenario(), controller="other")
        with self.assertRaises(ValueError):
            World(Scenario(), controller="fixed", tuning=PursuitConfig())


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "evaluation"
        self.scene = dict(name="Center", case="approach_center", duration=0.4)

    def test_verification_requires_six_consecutive_distances_and_a_sensor_stop(self):
        trace = run_scenario(Scenario("approach_center", distance=1.05))
        score = score_trace(trace)
        self.assertTrue(score["verified_arrival"])
        self.assertIsNone(score["recovery_rate"])
        self.assertIsNone(score["mean_recovery_s"])
        trace["summary"]["success"] = False
        self.assertFalse(score_trace(trace)["verified_arrival"])
        trace["summary"]["success"] = True
        trace["frames"][0]["person"] = (1.4, 0, 1.7)
        self.assertFalse(score_trace(trace)["verified_arrival"])
        with self.assertRaises(ValueError):
            score_trace({"frames": []})

    def test_paired_arrivals_exclude_false_stops_and_count_unresolved_losses(self):
        scenes = [
            dict(name="Near", case="approach_center", distance=1.25),
            dict(name="Side", case="approach_side", lateral=0.7),
            dict(
                name="Occluded",
                case="approach_center",
                duration=2,
                outages=[[0.2, 0.6, "both"], [1, 3, "both"]],
            ),
        ]
        report = evaluate({"scenes": scenes}, self.output)
        saved = json.loads((self.output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved, json.loads(json.dumps(report, allow_nan=False)))
        for case in saved["scenes"]:
            self.assertTrue((self.output / case["viewer"]).is_file())
            for run in case["runs"].values():
                trace = json.loads((self.output / run["file"]).read_text(encoding="utf-8"))
                self.assertEqual(trace["scene_name"], case["name"])
                self.assertEqual(trace["scenario"], case["scenario"])
                self.assertEqual(run, dict(file=run["file"], **score_trace(trace)))
        near, side, occluded = (case["runs"] for case in saved["scenes"])
        rule = saved["rule"]
        self.assertEqual(rule["paired_arrivals"], dict(both=1, fixed_only=0, pursuit_only=1, neither=1))
        delta = near["rule-pursuit"]["end_s"] - near["rule-fixed"]["end_s"]
        self.assertAlmostEqual(rule["mean_pursuit_minus_fixed_s"], delta)
        self.assertTrue(side["rule-fixed"]["sensor_arrival"])
        self.assertFalse(side["rule-fixed"]["verified_arrival"])
        self.assertGreater(
            side["rule-fixed"]["final_distance_m"], report["goal_m"] + report["tolerance_m"]
        )
        self.assertEqual(rule["controllers"]["fixed"]["unverified_stops"], 1)
        for controller, total in rule["controllers"].items():
            run = occluded["rule-" + controller]
            recovered, lost = run["events"]
            self.assertEqual(recovered["new_track"], 2)
            self.assertAlmostEqual(recovered["lost_s"], 5 / SENSOR_HZ)
            self.assertAlmostEqual(run["mean_recovery_s"], 4 / SENSOR_HZ)
            self.assertAlmostEqual(lost["lost_s"], 17 / SENSOR_HZ)
            self.assertIsNone(lost["recovered_s"])
            self.assertIsNone(lost["delay_s"])
            self.assertEqual((total["recoveries"], total["losses"], total["recovery_rate"]), (1, 2, 0.5))

    def test_invalid_plans_and_failed_publication_leave_no_results(self):
        for plan in (
            {"scenes": []},
            {"scenes": [self.scene], "extra": True},
            {"scenes": [{"name": "Missing case"}]},
            {"scenes": [self.scene, dict(self.scene, name=" Center ")]},
            {"scenes": [self.scene], "pursuit": {"alpha": 0}},
        ):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                evaluate(plan, self.output)
        for stride in (0, 1.5, True, 2):
            with self.subTest(stride=stride), self.assertRaises(ValueError):
                evaluate({"scenes": [self.scene]}, self.output, decision_stride=stride)
        with patch.object(Path, "rename", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                evaluate({"scenes": [self.scene]}, self.output)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cli_reports_paths_and_protects_existing_results(self):
        source = self.root / "plan.json"
        source.write_text(
            json.dumps({"scenes": [self.scene], "pursuit": {"alpha": 0.5}}), encoding="utf-8"
        )
        args = ["scenario-eval", str(source), "--output", str(self.output)]
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(args), 0)
        result = json.loads(stdout.getvalue())
        path = Path(result["report"])
        original = path.read_bytes()
        report = json.loads(original)
        self.assertEqual(result["rule"], report["rule"])
        self.assertIsNone(report["rule"]["mean_pursuit_minus_fixed_s"])
        self.assertEqual(report["pursuit"]["alpha"], 0.5)
        with redirect_stderr(StringIO()):
            self.assertEqual(main(args), 2)
        self.assertEqual(path.read_bytes(), original)

    @unittest.skipUnless(find_spec("PIL"), "Mobile image preprocessing requires Pillow")
    def test_activity_stride_holds_the_decision_while_steering_observes_every_frame(self):
        from robodatakit.vla_scenario import APPROACH, CAMERA, STATES, SURVEY

        class Adapter:
            spec = dict(
                kind="scenario",
                cameras=[CAMERA],
                states=STATES,
                actions=list(ACTIONS),
                fps=SENSOR_HZ,
                size=16,
            )
            report = dict(backend="fixture", version="1", seed=11)

            def __init__(self):
                self.episodes = []

            def reset(self):
                self.episodes.append([])

            def predict(self, images, state, instruction):
                self.episodes[-1].append((instruction, images.shape, state.shape))
                return [[0, 1, 0]] if instruction == APPROACH else [[1, 0, 0]]

        adapter = Adapter()
        scene = dict(self.scene, outages=[[1 / SENSOR_HZ, 3 / SENSOR_HZ, "both"]])
        report = evaluate({"scenes": [scene]}, self.output, policy=adapter, decision_stride=3)
        self.assertCountEqual(
            adapter.episodes, [[(t, (1, 16, 16, 3), (5,))] * 3 for t in (APPROACH, SURVEY)] * 2
        )
        for result in report["instruction_control"].values():
            self.assertEqual(result["changed_first_action"], 1)
            self.assertEqual(result["mean_survey_wander_fraction"], 1)
        run = report["scenes"][0]["runs"]["approach-pursuit"]
        self.assertEqual((run["policy_calls"], run["measurements"]), (3, 7))
        rows = json.loads((self.output / run["file"]).read_text(encoding="utf-8"))["frames"]
        self.assertEqual([i for i, row in enumerate(rows) if row["scores"] is not None], [0, 3, 6])
        self.assertTrue(all(row["action"] == "approach" for row in rows))
        self.assertGreater(rows[0]["control"]["speed_m_s"], 0)
        for row in rows[1:3]:
            self.assertEqual(row["control"]["speed_m_s"], 0)
        self.assertGreater(rows[3]["control"]["speed_m_s"], 0)
