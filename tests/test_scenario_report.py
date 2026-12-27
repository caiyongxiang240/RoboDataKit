"""Check the offline comparison against the recorded camera, depth and control clocks."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.scenario import Scenario, run_scenario
from robodatakit.scenario_replay import render_depth
from robodatakit.scenario_report import write_trace_report
from robodatakit.scenario_sensor import Camera


def payload(path):
    page = path.read_text(encoding="utf-8")
    block = page.split('<script id="trace-data" type="application/json">', 1)[1]
    return json.loads(block.split("</script>", 1)[0])


class ScenarioReportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "viewer.html"

    def test_sensor_gaps_and_transitions_on_the_shared_clock(self):
        outages = [(0, 0.12, "rgb"), (0.4, 0.75, "both"), (0.9, 1.1, "depth")]
        a = run_scenario(Scenario(duration=1, outages=outages), controller="pursuit")
        b = run_scenario(Scenario(duration=0.2))
        write_trace_report({"Pursuit": a, "Fixed heading": b}, self.path)
        data = payload(self.path)
        self.assertEqual((data["motionHz"], data["hz"]), (50, 15))
        left, right = data["runs"]
        self.assertEqual([left["name"], right["name"]], ["Pursuit", "Fixed heading"])
        frames = left["frames"]
        self.assertEqual((len(frames), len(right["frames"])), (16, 4))
        # The first acquisition is not a recovery. The third missing range ends the track.
        self.assertEqual((left["losses"], left["recoveries"]), ([8], [12]))
        self.assertEqual((right["losses"], right["recoveries"]), ([], []))
        self.assertTrue(frames[0]["colorOff"])
        self.assertFalse(frames[0]["points"])
        self.assertTrue(frames[0]["grid"])
        self.assertIsNone(frames[0]["track"])
        self.assertEqual(frames[7]["track"], 1)
        self.assertIsNone(frames[8]["track"])
        self.assertEqual(frames[12]["track"], 2)
        self.assertTrue(frames[-1]["depthOff"])
        self.assertEqual(frames[-1]["grid"], [])
        self.assertTrue(frames[-1]["rgb"])
        self.assertEqual(len(frames[-1]["points"]), 17)
        self.assertEqual(frames[-1]["speed"], a["frames"][-1]["control"]["speed_m_s"])

    def test_report_preserves_calibrated_pixel_indices_and_metric_scale(self):
        camera = Camera(depth_yaw=0.06, depth_up=0.1, correction=0.12)
        trace = run_scenario(Scenario(duration=0.3), camera=camera)
        write_trace_report({"Trial": trace}, self.path)
        rows = payload(self.path)["runs"][0]["frames"]
        self.assertEqual(len(rows), len(trace["frames"]))
        for row, grid in zip(rows, render_depth(trace)):
            flat = np.full(grid.size, np.nan)
            for first, *values in row["grid"]:
                flat[first : first + len(values)] = np.array(values) / 1000
            np.testing.assert_allclose(flat.reshape(grid.shape), grid, atol=0.0005, rtol=0)
            self.assertEqual(row["depth"], np.nanmin(grid))

    def test_escaped_text_and_policy_decisions(self):
        trace = run_scenario(Scenario(duration=0.2))
        text = 'A & B </script><img src="x">'
        trace["policy"] = {"instruction": text, "version": "unrelated-metadata"}
        trace["frames"][0]["scores"] = [0.0, 0.8, 0.2]
        trace["frames"][1]["scores"] = None
        write_trace_report({text: trace}, self.path)
        page = self.path.read_text(encoding="utf-8")
        self.assertNotIn("<img", page)
        self.assertNotIn("unrelated-metadata", page)
        run = payload(self.path)["runs"][0]
        self.assertEqual((run["name"], run["instruction"]), (text, text))
        self.assertEqual(run["frames"][0]["scores"], [0.0, 0.8, 0.2])
        self.assertIsNone(run["frames"][1]["scores"])
        with self.assertRaises(ValueError):
            write_trace_report({"Other": trace}, self.path)
        self.assertEqual(self.path.read_text(encoding="utf-8"), page)

    def test_legacy_trace_does_not_invent_controls_or_depth_grids(self):
        trace = run_scenario(Scenario(duration=0.01))
        for field in ("control", "rgb_masked", "depth_masked", "depth_hits", "depth_coverage"):
            del trace["frames"][0][field]
        write_trace_report({"Legacy": trace}, self.path)
        row = payload(self.path)["runs"][0]["frames"][0]
        self.assertIsNone(row["speed"])
        self.assertIsNone(row["yaw"])
        self.assertIsNone(row["grid"])
        self.assertGreater(row["depth"], 0)

    def test_sensor_only_stop_is_distinct_from_verified_arrival(self):
        trace = run_scenario(Scenario(distance=3.2, lateral=0.7))
        trace["scene_name"] = "Small displacement"
        write_trace_report({"Fixed": trace}, self.path)
        run = payload(self.path)["runs"][0]
        self.assertEqual(run["scene"], "Small displacement")
        self.assertTrue(run["arrived"])
        self.assertFalse(run["verified"])

    def test_invalid_trace_does_not_write_partial_output(self):
        for field, value in (
            ("time", 0.5),
            ("robot", [1, 0, float("nan")]),
            ("depth_hits", 0),
            ("depth", float("inf")),
            ("scores", [1, 2]),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                trace = run_scenario(Scenario(duration=0.2))
                trace["frames"][-1][field] = value
                write_trace_report({"Trial": trace}, self.path)
            self.assertFalse(self.path.exists())
