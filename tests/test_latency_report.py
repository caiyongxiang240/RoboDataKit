"""Protect the offline timing report and its reference timelines."""

from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from robodatakit.latency_report import write_latency_report
from robodatakit.scenario_timing import Timing


class LatencyReportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "viewer" / "report.html"
        self.names = ("Baseline", "</script><img src=x> & delay")
        self.report = dict(profiles={}, summary=[], focus=[], runs=["raw trial logs"])
        for name in self.names:
            self.report["profiles"][name] = asdict(Timing())
            self.report["summary"].append(
                dict(
                    profile=name,
                    controller="fixed",
                    trials=1,
                    verified=0,
                    unverified_stops=0,
                    losses=0,
                    late_commands=0,
                    expired_commands=0,
                    applied_commands=0,
                    skipped_decisions=1,
                    out_of_order=0,
                    p95_latency_ms=None,
                    p95_age_ms=None,
                    verified_gain=0,
                    verified_loss=0,
                )
            )
            self.report["focus"].append(
                dict(
                    profile=name,
                    controller="fixed",
                    pattern="clean",
                    distance_m=3.2,
                    lateral_m=0.7,
                    center_s=None,
                    verified=False,
                    unverified_stops=0,
                    final_gap_m=3.2,
                    decisions=[],
                )
            )

    def test_empty_timelines_keep_outcomes_and_escape_profile_names(self):
        self.assertEqual(write_latency_report(self.report, self.output), self.output)
        page = self.output.read_text(encoding="utf-8")
        self.assertNotIn("raw trial logs", page)
        self.assertNotIn("<img src=x>", page)
        body = page.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
        data = json.loads(body)
        self.assertEqual(data["focus"], self.report["focus"])
        self.assertEqual(data["summary"], self.report["summary"])
        with self.assertRaises(ValueError):
            write_latency_report(self.report, self.output)
        self.assertEqual(self.output.read_text(encoding="utf-8"), page)

    def test_unmatched_duplicate_and_unordered_timelines_are_rejected(self):
        baseline, delayed = self.report["focus"]
        for rows in (
            [delayed],
            [baseline, delayed, delayed],
            [baseline, dict(delayed, pattern="burst")],
            [baseline, dict(delayed, decisions=[{"start_ms": 30}, {"start_ms": 20}])],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                write_latency_report(dict(self.report, focus=rows), self.output)
            self.assertFalse(self.output.exists())
