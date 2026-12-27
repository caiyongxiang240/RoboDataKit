"""Exercise the full path from an intervention plan to a recorded explanation."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from robodatakit.cli import main
from robodatakit.failure_report import write_failure_report
from robodatakit.failure_study import failure_study

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "examples" / "failure_smoke.json"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class FailureStudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "study"

    def cli(self, *args, error=None):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(list(map(str, args)))
        self.assertEqual(status, 0 if error is None else 2, stderr.getvalue())
        if error is not None:
            self.assertIn(error, stderr.getvalue())
            return
        return json.loads(stdout.getvalue())

    def test_matches_the_six_original_trials_and_separates_the_three_interventions(self):
        result = self.cli("failure-study", SMOKE, "--output", self.output)
        report = load(self.output / "report.json")
        self.assertEqual(load(self.output / "summary.json"), report["summary"])
        self.assertEqual(result["baseline_runs"], 6)
        self.assertEqual(result["intervention_runs"], 3)
        self.assertEqual(result["replay_checks"], 9)
        with (ROOT / "reference/outage-results.csv").open(encoding="utf-8") as reference:
            expected = [
                r
                for r in csv.DictReader(reference)
                if r["distance_m"] == "3.2" and r["lateral_m"] == "0.7" and r["center_s"] in ("", "5.4")
            ]
        with (self.output / "outage-results.csv").open(encoding="utf-8") as actual:
            self.assertEqual(list(csv.DictReader(actual)), expected)
        runs = {r["id"]: r for r in report["runs"]}
        self.assertEqual(len(runs), 9)
        self.assertEqual(len(report["comparisons"]), 8)
        self.assertEqual(len(list((self.output / "traces").glob("*.json"))), 9)
        pair = report["comparisons"][0]
        self.assertEqual(pair["replay"], "replay.html")
        self.assertEqual(runs[pair["left"]]["mask_frames"], [80, 81, 82])
        self.assertEqual(runs[pair["right"]]["mask_frames"], [78, 81, 84])
        self.assertEqual(pair["differences"]["policy"]["frame"], 82)
        self.assertEqual(pair["differences"]["control"]["frame"], 78)
        self.assertEqual(result["paired_arrivals"]["heading"]["left_only"], 1)
        self.assertEqual(result["paired_arrivals"]["threshold"]["left_only"], 1)
        self.assertEqual(result["paired_arrivals"]["actions"]["both"], 1)
        self.assertEqual(result["changed_pairs_by_stage"]["actions"]["control"], 0)
        self.cli("failure-study", SMOKE, "--output", self.output, error="new study directory")
        self.assertEqual(load(self.output / "report.json"), report)

    def test_action_intervention_copies_only_the_prefix_and_uses_local_observations(self):
        report = failure_study(load(SMOKE), self.output)
        runs = {r["id"]: r for r in report["runs"]}
        pair = next(p for p in report["comparisons"] if p["kind"] == "actions")
        frozen = runs[pair["right"]]
        self.assertEqual(frozen["frozen_through"], 82)
        self.assertEqual(frozen["source"], report["comparisons"][0]["right"])

        def frames(run):
            return load(self.output / run["trace"])["frames"]

        a, b, source = frames(runs[pair["left"]]), frames(frozen), frames(runs[frozen["source"]])
        self.assertEqual([r["action"] for r in b[:83]], [r["action"] for r in source[:83]])
        self.assertEqual([a[82]["action"], b[82]["action"]], ["wait", "approach"])
        self.assertIsNone(b[82]["track_id"])
        self.assertIsNotNone(source[82]["track_id"])
        self.assertEqual(a[83:], b[83:])
        self.assertTrue(source[84]["rgb_masked"])
        self.assertFalse(b[84]["rgb_masked"])
        self.assertEqual([k for k, v in pair["differences"].items() if v], ["policy"])

    def test_save_traces_and_depth_only_faults(self):
        plan = dict(load(SMOKE), sensor="depth", center_frames=[75, 81], focus=[3.2, 0.7, 81])
        report = failure_study(plan, self.output, save_traces=True)
        self.assertEqual(report["comparisons"][0]["left"], "s01-f81-fixed-burst")
        for run in report["runs"]:
            frames = load(self.output / run["trace"])["frames"]
            self.assertFalse(any(f["rgb_masked"] for f in frames))
            self.assertEqual([i for i, f in enumerate(frames) if f["depth_masked"]], run["mask_frames"])
        second = failure_study(plan, self.root / "other")
        self.assertEqual(second["summary"], report["summary"])
        self.assertEqual(sum("trace" in r for r in second["runs"]), 9)
        self.assertEqual(sum("replay" in p for p in second["comparisons"]), 8)

    def test_invalid_plans_and_incomplete_outages_leave_no_study(self):
        for change in (
            {"distances_m": [True]},
            {"center_frames": [2]},
            {"center_frames": [81.0]},
            {"lateral_m": [0.7, 0.7]},
            {"center_frames": [250]},
            {"lateral_m": [float("nan")]},
            {"sensor": "unknown"},
            {"focus": [3.2, 0.7, 75]},
            {"extra": False},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                failure_study(dict(load(SMOKE), **change), self.output)
            self.assertEqual(list(self.root.iterdir()), [])
        with patch("robodatakit.failure_study.write_failure_report", side_effect=OSError("disk")):
            with self.assertRaisesRegex(OSError, "disk"):
                failure_study(load(SMOKE), self.output)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cli_replays_decisions_rejects_tampering_and_locates_the_change(self):
        settings = self.root / "params.json"
        settings.write_text('{"distance":3.2,"lateral":0.7}', encoding="utf-8")
        common = [
            "scenario",
            "approach_side",
            "--parameters",
            settings,
            "--sensor",
            "both",
            "--mask-frames",
            80,
            81,
            82,
        ]
        a, b = self.root / "burst.json", self.root / "retain.json"
        self.cli(*common, "--output", a)
        self.cli(*common, "--retain-heading", "--miss-limit", 3, "--output", b)
        self.assertEqual(self.cli("scenario-verify", a, "--policy", "recover")["frames"], 127)
        diff = self.cli("scenario-diff", a, b)
        self.assertIsNone(diff["policy"])
        self.assertEqual(diff["control"]["frame"], 83)
        self.assertEqual(diff["pose"]["frame"], 84)
        data = load(a)
        data["frames"][84]["depth"] = 0.0
        a.write_text(json.dumps(data), encoding="utf-8")
        self.cli("scenario-diff", a, b, error="frame 84.depth")
        out = self.root / "late.json"
        self.cli("scenario", "approach_center", "--mask-frames", 250, "--output", out, error="stopped")
        self.assertFalse(out.exists())

    def test_viewer_rejects_dangling_ids_and_excludes_external_links(self):
        pair = dict(left="a", right="b", replay="../other.html")
        data = dict(runs=[dict(id="a")], comparisons=[pair])
        with self.assertRaisesRegex(ValueError, "recorded runs"):
            write_failure_report(data, self.output.with_suffix(".html"))
        data["runs"].append(dict(id="b"))
        html = write_failure_report(data, self.output.with_suffix(".html")).read_text(encoding="utf-8")
        self.assertNotIn("../other.html", html)
        self.assertNotIn("___FAILURE_JSON___", html)
        self.assertEqual(pair["replay"], "../other.html")
