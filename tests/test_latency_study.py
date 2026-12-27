"""Check the timing experiment through the installed commands and the study interface."""

from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from robodatakit.cli import main
from robodatakit.latency_study import latency_study, _p95

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / "examples" / "failure_smoke.json"
PROFILES = ROOT / "examples" / "latency_profiles.json"
TIMING = ROOT / "examples" / "latency_timing.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class LatencyStudyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "study"

    def cli(self, *args, error=None):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(list(map(str, args)))
        self.assertEqual(code, 0 if error is None else 2, stderr.getvalue())
        if error is not None:
            self.assertIn(error, stderr.getvalue())
            return
        return json.loads(stdout.getvalue())

    def test_sweep_preserves_baseline_and_explains_the_same_nominal_latency(self):
        result = self.cli("latency-study", GRID, "--profiles", PROFILES, "--output", self.output)
        self.assertEqual((result["profiles"], result["trials"]), (15, 90))
        self.assertTrue(Path(result["viewer"]).is_file())
        report = read(self.output / "report.json")
        self.assertEqual(report["summary"], read(Path(result["summary"])))
        self.assertEqual(read(TIMING), read(PROFILES)["Mixed pipeline"])
        with (ROOT / "reference" / "outage-results.csv").open(encoding="utf-8") as file:
            expected = [
                row
                for row in csv.DictReader(file)
                if row["distance_m"] == "3.2"
                and row["lateral_m"] == "0.7"
                and row["center_s"] in ("", "5.4")
            ]
        with (self.output / "baseline.csv").open(encoding="utf-8") as file:
            self.assertEqual(list(csv.DictReader(file)), expected)
        runs = {
            r["profile"]: r
            for r in report["focus"]
            if r["controller"] == "fixed" and r["pattern"] == "burst"
        }
        slow = runs["Inference 100 ms"]
        transport = runs["Command 100 ms"]
        self.assertEqual((slow["p95_age_ms"], transport["p95_age_ms"]), (100, 100))
        self.assertEqual((slow["busy_skips"], transport["busy_skips"]), (59, 0))
        self.assertEqual((slow["losses"], transport["losses"]), (0, 1))
        self.assertEqual((slow["verified"], transport["verified"]), (0, 1))
        self.assertEqual((slow["verified_loss"], transport["verified_loss"]), (1, 0))
        self.assertEqual(slow["late_commands"], 0)
        self.assertEqual(
            runs["Command 200 ms"]["late_commands"], runs["Command 200 ms"]["applied_commands"]
        )
        mixed = runs["Mixed pipeline"]
        self.assertEqual(mixed["out_of_order"], 1)
        instant = next(d for d in mixed["decisions"] if d["start_ms"] == 5400)
        self.assertEqual(instant["rgb"]["status"], "masked")
        self.assertEqual(instant["depth"]["capture_ms"], 5300)
        self.assertEqual(
            (instant["complete_ms"], instant["apply_ms"], instant["age_ms"]), (5440, 5455, 155)
        )
        self.assertTrue(self.cli("latency-verify", self.output / mixed["trace"])["verified"])

    def test_single_trace_preserves_physical_outage_windows_and_rejects_early_application(self):
        path = self.root / "trace.json"
        self.cli(
            "latency-run",
            "approach_side",
            "--timing",
            TIMING,
            "--mask-frames",
            80,
            81,
            82,
            "--output",
            path,
        )
        trace = read(path)
        for channel, indices in [("rgb", range(160, 166)), ("depth", [54, 55])]:
            self.assertEqual(
                [i for i, p in enumerate(trace["packets"][channel]) if p["masked"]], list(indices)
            )
        self.assertTrue(self.cli("latency-verify", path)["verified"])
        d = trace["decisions"][0]
        d["apply"] = d["complete"] - 1
        path.write_text(json.dumps(trace), encoding="utf-8")
        self.cli("latency-verify", path, error="before completion")
        self.cli("latency-run", "approach_side", "--output", path, error="File exists")
        self.assertEqual(read(path), trace)

    def test_empty_measurements_expiry_and_nearest_rank(self):
        self.assertEqual(_p95(range(20)), 18)
        self.assertIsNone(_p95([]))
        profiles = {
            "Stale": {"max_age_ms": 0, "rgb_delay_ms": 1, "depth_delay_ms": 1},
            "Expired": {"command_ms": 125, "ttl_ms": 120},
        }
        report = latency_study(read(GRID), profiles, self.output)
        for group in report["summary"]:
            if group["profile"] == "Baseline":
                continue
            self.assertEqual(group["applied_commands"], 0)
            self.assertEqual(group["late_commands"], 0)
            self.assertIsNone(group["p95_latency_ms"])
            self.assertIsNone(group["p95_age_ms"])
            self.assertEqual(group["expired_commands"] > 0, group["profile"] == "Expired")
            self.assertEqual(group["verified"], 0)

    def test_measured_gait_is_preserved_and_replay_requires_the_matching_signal(self):
        path = self.root / "gait.csv"
        raw = b"gx,gy,gz,nj1,nj2,head_joint\r\n" + b"0,0,-1,0,0,0\r\n" * 25
        path.write_bytes(raw)
        plan = dict(read(GRID), center_frames=[69, 81])
        report = latency_study(plan, {}, self.output, motion_path=path, save_traces=True)
        self.assertEqual(report["motion"]["source"], "csv")
        self.assertEqual((self.output / "motion.csv").read_bytes(), raw)
        self.assertEqual(len(report["focus"]), 6)
        self.assertEqual(len(list((self.output / "traces").glob("*.json"))), 10)
        trace = self.output / report["runs"][0]["trace"]
        self.cli("latency-verify", trace, error="motion_sha256")
        self.assertTrue(
            self.cli("latency-verify", trace, "--motion", self.output / "motion.csv")["verified"]
        )
        self.assertNotIn(str(self.root), (self.output / "report.json").read_text(encoding="utf-8"))

    def test_failed_studies_do_not_replace_or_publish_a_directory(self):
        for profiles in (
            {"Baseline": {}},
            {" ": {}},
            {"Invalid": {"missing": 42}},
            {"Zero": {"rgb_hz": 0}},
        ):
            with self.assertRaises(ValueError):
                latency_study(read(GRID), profiles, self.output)
        with patch("robodatakit.latency_study.write_latency_report", side_effect=OSError("disk")):
            with self.assertRaisesRegex(OSError, "disk"):
                latency_study(read(GRID), {}, self.output)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            latency_study(read(GRID), {}, self.output)
        self.assertEqual(list(self.output.iterdir()), [])
