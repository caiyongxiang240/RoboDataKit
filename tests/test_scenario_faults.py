"""Separate sensor loss, track expiry and heading updates in paired simulations."""

import unittest

from robodatakit.scenario import SENSOR_HZ, Scenario, Tracker, World, detect, run_scenario
from robodatakit.scenario_eval import score_trace
from robodatakit.scenario_faults import inject_outages


class SensorFaultTests(unittest.TestCase):
    def test_exact_indices_preserve_existing_outages_and_include_terminal_frame(self):
        scene = Scenario("approach_center", duration=1, outages=((0.5, 0.6, "rgb"),))
        indices = [15, 2, 0, 3]
        masked = inject_outages(scene, iter(indices), "depth")
        self.assertEqual(masked, inject_outages(scene, set(indices), "depth"))
        self.assertEqual(scene.outages, ((0.5, 0.6, "rgb"),))
        self.assertEqual(masked.outages[0], scene.outages[0])
        self.assertEqual(len(masked.outages), 4)
        rows = run_scenario(masked)["frames"]
        self.assertEqual([i for i, row in enumerate(rows) if row["depth_masked"]], sorted(indices))
        self.assertEqual([i for i, row in enumerate(rows) if row["rgb_masked"]], [8])
        self.assertTrue(all(rows[i]["depth"] is None and rows[i]["bearing_valid"] for i in indices))
        self.assertFalse(rows[8]["bearing_valid"])
        self.assertIsNotNone(rows[8]["range_m"])

    def test_invalid_faults_and_ablation_options(self):
        scene = Scenario(duration=1)
        for frames in (None, 1, "", b"0", {0: "rgb"}, [True], [2.0], ["3"], [-1], [16], iter([2, 2])):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                inject_outages(scene, frames)
        with self.assertRaises(ValueError):
            inject_outages(scene, [], "camera")
        for limit in (True, -1, 0, 3.0, "3", None):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                Tracker(miss_limit=limit)
            with self.assertRaises(ValueError):
                run_scenario(scene, miss_limit=limit)
        for flag in (1, 0, None, "yes"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                World(scene, refresh_heading=flag)
        with self.assertRaises(ValueError):
            World(scene, controller="pursuit", refresh_heading=False)

    def test_capture_and_detection_do_not_advance_the_tracker(self):
        world = World(inject_outages(Scenario(), [0], "rgb"))
        sample, diagnostics = world._capture()
        self.assertEqual(set(vars(sample)), {"time", "pixels", "pan", "depth"})
        self.assertTrue(all(point is None for point in sample.pixels))
        self.assertIsNotNone(sample.depth)
        self.assertEqual(detect(world.camera, sample), (False, diagnostics["depth"], None))
        self.assertEqual(world.tracker.tracks, 0)
        self.assertIsNone(world.observation.range_m)
        self.assertEqual(world.step("wait").track_id, 1)

    def test_default_run_matches_the_original_clock_and_stop(self):
        scene = Scenario("approach_center")
        baseline = run_scenario(scene)
        self.assertEqual(
            baseline, run_scenario(inject_outages(scene, ()), miss_limit=3, refresh_heading=True)
        )
        self.assertEqual(baseline["format"], "robodatakit.scenario/2")
        self.assertEqual(baseline["miss_limit"], 3)
        self.assertIs(baseline["refresh_heading"], True)
        summary = baseline["summary"]
        self.assertTrue(summary["success"])
        self.assertEqual((summary["frames"], summary["elapsed_s"]), (102, 101 / SENSOR_HZ))
        self.assertAlmostEqual(summary["distance_m"], 1.08)
        self.assertTrue(baseline["frames"][0]["bearing_valid"])  # Zero is a valid bearing.

    def test_heading_refresh_explains_the_change_in_arrival(self):
        scene = Scenario(distance=3.2, lateral=0.7)
        outage = inject_outages(scene, [80, 81, 82])
        normal = run_scenario(scene)
        refreshed = run_scenario(outage)
        retained = run_scenario(outage, refresh_heading=False)
        tolerant = run_scenario(outage, miss_limit=4)
        rows = refreshed["frames"]
        manual = Scenario(distance=3.2, lateral=0.7, outages=((80 / 15, 83 / 15, "both"),))
        self.assertEqual(refreshed, run_scenario(manual))
        self.assertEqual(rows[:80], normal["frames"][:80])
        self.assertEqual(rows[:83], retained["frames"][:83])
        self.assertEqual([r["track_id"] for r in rows[80:84]], [1, 1, None, 2])
        self.assertTrue(all(r["control"]["speed_m_s"] == 0 for r in rows[80:83]))
        self.assertEqual(retained["frames"][83]["track_id"], 2)
        self.assertEqual(tolerant["frames"][83]["track_id"], 1)
        self.assertAlmostEqual(rows[83]["control"]["heading_target_rad"], 0.23910335)
        self.assertTrue(score_trace(refreshed)["verified_arrival"])
        self.assertAlmostEqual(refreshed["summary"]["distance_m"], 1.05960882)
        for trace in (normal, retained, tolerant):
            self.assertEqual(trace["frames"][83]["control"]["heading_target_rad"], 0)
            self.assertTrue(trace["summary"]["success"])
            self.assertFalse(score_trace(trace)["verified_arrival"])
            self.assertAlmostEqual(trace["summary"]["distance_m"], 1.39097232)

    def test_retained_heading_is_dormant_during_wait_and_search(self):
        scene = Scenario(distance=3.2, duration=9)
        a = run_scenario(scene)["frames"]
        b = run_scenario(scene, refresh_heading=False)["frames"]
        restart = next(i for i, row in enumerate(a) if row["track_id"] == 2)
        self.assertEqual(a[:restart], b[:restart])
        gap = [row for row in b[:restart] if row["track_id"] is None]
        self.assertEqual({row["action"] for row in gap}, {"wait", "wander"})
        self.assertTrue(all(row["control"]["heading_target_rad"] is None for row in gap))
        self.assertEqual(b[restart]["control"]["heading_target_rad"], 0)
        self.assertGreater(a[restart]["control"]["heading_target_rad"], 0)

    def test_pursuit_uses_the_same_miss_limit(self):
        scene = inject_outages(Scenario(duration=0.2), [1])
        rows = run_scenario(scene, controller="pursuit", miss_limit=1)["frames"]
        self.assertEqual([row["track_id"] for row in rows], [1, None, 2, 2])
        self.assertEqual(rows[1]["control"]["steering"], "hold")
