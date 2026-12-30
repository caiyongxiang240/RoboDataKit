"""Verify sensor interventions, session contrasts and reproducible fixed-route exports."""

from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from importlib.util import find_spec
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the sensor study")

from robodatakit import cli, fidelity_analysis as analysis, fidelity_plan as plan
from robodatakit import fidelity_report as report, fidelity_runs as runs
from robodatakit.batch_store import digest

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "examples/fidelity.json"
REFERENCE = ROOT / "reference"


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.study = plan.load(DESIGN, REFERENCE)

    def test_new_paths_balance_both_sides_and_shirts_without_reusing_the_depth_probe(self):
        pairs = list(plan.pairs(self.study))
        self.assertEqual(Counter(p for p, _ in pairs), dict(zip(plan.PANELS, (36, 16, 4))))
        new = []
        for panel, ((case, first), (other, second)) in pairs:
            self.assertNotEqual(case["geometry"], "decoy")
            if panel == "New paths":
                self.assertEqual((first, second), ("return", "departure"))
                self.assertEqual(case, other)
                new.append(tuple(case[k] for k in ("geometry", "appearance", "side", "shirt")))
        self.assertCountEqual(
            new, product(("brake", "swerve"), ("similar", "equal"), (-1, 1), ("blue", "orange"))
        )

    def test_deterministic_control_and_shared_noise_across_assignments_and_clothing(self):
        pairs = list(plan.pairs(self.study))
        twin = next(w for p, w in pairs if p == "Symmetric pairs")
        case, other = twin[0][0], twin[1][0]
        settings = list(plan.conditions(self.study, case))
        self.assertEqual(settings[0], ("Rigid", 0, 0))
        self.assertEqual(settings, list(plan.conditions(self.study, other)))
        self.assertEqual(settings, list(plan.conditions(self.study, dict(case, appearance="similar"))))
        self.assertEqual(len(settings), 11)
        seeds = []
        for repeat in (0, 1):
            cells = [(s, seed) for s, r, seed in settings[1:] if r == repeat]
            self.assertCountEqual([s for s, _ in cells], plan.SENSORS[1:])
            self.assertEqual(len({seed for _, seed in cells}), 1)
            seeds.append(cells[0][1])
        self.assertNotEqual(seeds[0], seeds[1])

    def test_reject_repeated_noise_seeds_old_sessions_and_a_modified_selector(self):
        for seeds in ([1], [2, 2], [True, 3], [0, 2**32]):
            with self.assertRaises(ValueError):
                plan.validate(dict(self.study, design=dict(self.study["design"], seeds=seeds)))
        old = self.study["identity"]["design"]["sessions"][0]
        for key in ("session", "distance"):
            changed = deepcopy(self.study)
            changed["design"]["sessions"][0][key] = old[key]
            with self.assertRaisesRegex(ValueError, "repeated"):
                plan.validate(changed)
        self.study["identity"]["design"]["threshold"] = 0.55
        with self.assertRaisesRegex(ValueError, "v3.5"):
            plan.validate(self.study)

    def test_evaluation_rows_are_required_for_the_report_but_excluded_from_the_camera(self):
        before = digest(plan.models(self.study))
        for name in plan.PROFILES:
            changed = deepcopy(self.study)
            changed["profiles"][name]["evaluation"].pop("rows")
            self.assertEqual(before, digest(plan.models(changed)))
            with self.assertRaises(ValueError):
                plan.validate(changed)

    def test_reject_incompatible_profile_versions_and_invalid_detector_comparisons(self):
        for value in (True, float("nan"), float("inf")):
            changed = deepcopy(self.study)
            changed["profiles"]["detector"]["evaluation"]["rows"][0]["independent"] = value
            with self.assertRaisesRegex(ValueError, "finite"):
                plan.validate(changed)
        self.study["profiles"]["depth"]["format"] = "unknown"
        with self.assertRaises(ValueError):
            plan.validate(self.study)

    def test_published_protocol_covers_all_settings_and_separates_recovery_from_arrival(self):
        summary = json.loads((REFERENCE / "fidelity.json").read_bytes())
        self.assertEqual(summary["protocol"], digest(self.study))
        self.assertEqual(
            (summary["episodes"], summary["comparisons"], summary["swaps"]), (4928, 2464, 176)
        )
        for setting in plan.settings(self.study):
            self.assertEqual(
                (setting["policy"], setting["threshold"], setting["confirmations"]), ("History", 0.70, 3)
            )
        results = summary["results"]
        self.assertEqual(
            sum(r["episodes"] for p in results.values() for g in p.values() for r in g.values()), 4928
        )
        for panel, returns, arrivals, recovered in (
            ("Familiar paths", 36, 24, 12),
            ("New paths", 16, 9, 9),
        ):
            scores = results[panel]
            rigid, combined = [scores[s]["Observe"] for s in ("Rigid", "Combined")]
            self.assertEqual((rigid["returns"], rigid["clean"]), (returns, arrivals))
            self.assertEqual(
                (combined["returns"], combined["clean"], combined["recovered"]),
                (2 * returns, 0, recovered),
            )


class ContrastTests(unittest.TestCase):
    @staticmethod
    def rows():
        rows = []
        # The first session loses one return on each draw. The second gains one on one draw.
        for session, future, sensor, arm in product(
            ("a", "b"), ("return", "departure"), plan.SENSORS, plan.ARMS
        ):
            for repeat in range(1 if sensor == "Rigid" else 2):
                case = dict(session=session, geometry="edge", appearance="equal", assignment=1)
                clean = future == "return" and (
                    (session == "a" and sensor == "Rigid")
                    or (session == "b" and sensor == "Combined" and arm == "Observe" and repeat == 1)
                )
                run = dict(
                    frames=[],
                    future=future,
                    case=case,
                    outcome="verified" if clean else "timeout",
                    setting=dict(
                        sensor=sensor,
                        arm=arm,
                        repeat=repeat,
                        seed=0 if sensor == "Rigid" else 36 + 100 * repeat,
                    ),
                )
                rows.append(analysis.measure(run, len(rows), "Familiar paths"))
        return rows

    def test_recovery_excludes_hidden_frames_and_does_not_extend_motion_past_the_last_sample(self):
        approach = dict(labels=[1], chosen=0, correct=True, action="approach")
        declined = dict(approach, chosen=None, correct=False, action="wait")
        wrong = dict(approach, labels=[2, 1], correct=False)
        wait = dict(approach, action="wait")
        hidden = dict(approach, labels=[], chosen=None, correct=False, action="wait")
        tail = [hidden, declined, wait, approach, wrong, approach, approach, approach]
        counts = analysis.recovery(dict(frames=[approach] * 66 + tail))
        self.assertEqual(
            counts,
            dict(
                target_frames=7,
                declined_frames=1,
                matched_frames=5,
                approach_intervals=3,
                longest_approach=2,
            ),
        )

    def test_compare_each_repeat_with_one_rigid_control_and_pool_by_session(self):
        result = analysis.panel(self.rows()[::-1], "Familiar paths", 0.2)
        contrast = result["versus_rigid"]["Combined"]["Observe"]
        self.assertEqual([s["returns"] for s in contrast["sessions"]], [2, 2])
        self.assertEqual([s["delta"] for s in contrast["sessions"]], [-1, 0.5])
        self.assertEqual(contrast["mean_delta"], -0.25)
        self.assertEqual(contrast["leave_one_out"], [0.5, -1])
        effects = result["effects"]["Combined"]
        self.assertEqual(
            [(s["episodes"], s["gains"], s["losses"]) for s in effects], [(4, 0, 0), (4, 1, 0)]
        )

    def test_unpaired_control_draw_cannot_disappear_from_the_session_comparison(self):
        rows = [r for r in self.rows() if r["sensor"] == "Combined"]
        groups = {
            "Observe": [r for r in rows if r["arm"] == "Observe" and r["repeat"] == 0],
            "Abstain": [r for r in rows if r["arm"] == "Abstain"],
        }
        with self.assertRaisesRegex(ValueError, "same noise repeats"):
            analysis._effects(groups)

    def test_duplicate_world_missing_repeat_and_mismatched_noise_are_rejected(self):
        rows = self.rows()
        selected = [
            r for r in rows if r["sensor"] == "Combined" and r["arm"] == "No motion" and r["repeat"] == 1
        ]
        for changed in (rows + [selected[0]], [r for r in rows if r not in selected], rows[:-1]):
            with self.assertRaises(ValueError):
                analysis.panel(changed, "Familiar paths", 0.2)
        selected[0]["seed"] += 1
        with self.assertRaises(ValueError):
            analysis.panel(rows, "Familiar paths", 0.2)


class SensorReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = plan.load(DESIGN, REFERENCE)

    def execute(self, record):
        pair = next(plan.pairs(self.study))
        combined = next(c for c in plan.conditions(self.study, pair[1][0][0]) if c[0] == "Combined")
        observe = next(s for s in plan.settings(self.study) if s["arm"] == "Observe")
        with (
            patch.object(plan, "conditions", return_value=[combined]),
            patch.object(plan, "settings", return_value=[observe]),
        ):
            return runs._pair((0, pair), plan=self.study, folder=self.root, record=record)

    def test_replay_rejects_changed_measurements_despite_identical_outcomes(self):
        (self.root / "traces").mkdir()
        rows, pairs = self.execute(True)
        self.assertEqual((rows, pairs), self.execute(False))
        self.assertEqual(pairs[0]["equal_frames"], 66)
        path = runs.trace_path(self.root, 1)
        trace = json.loads(gzip.decompress(path.read_bytes()))
        for key in ("inputs", "missed", "extra", "outside", "invalid"):
            self.assertEqual(rows[1]["sensor_" + key], sum(f["sensor"][key] for f in trace["frames"]))
        trace["frames"][42]["sensor"]["measurements"] = "altered"
        path.write_bytes(gzip.compress(runs._encode(trace)))
        with self.assertRaisesRegex(ValueError, "trajectory 1 differs"):
            self.execute(False)

    def test_export_checks_receipts_and_distinguishes_replay_from_sensor_overrides(self):
        (self.root / "traces").mkdir()
        self.execute(True)
        runs.write(self.root / "plan.json", self.study)
        path = runs.trace_path(self.root, 0)
        trace = json.loads(gzip.decompress(path.read_bytes()))
        runs.write(self.root / "receipt.json", dict(format=plan.FORMAT, files=runs._files(self.root)))
        with TemporaryDirectory() as tmp:
            for sensor in (None, "Rigid"):
                out = Path(tmp) / str(sensor)
                header = report.export(self.root, 0, out, sensor=sensor)
                self.assertEqual((header["source"], header["verified"]), ("Combined", sensor is None))
                data = json.loads((out / "measurements.json").read_bytes())
                self.assertEqual(
                    [p["pose"] for p in data["exposures"]], [f["pose"] for f in trace["frames"]]
                )
                self.assertEqual(data["sensor"], sensor or "Combined")
                stored = [f["sensor"]["measurements"] for f in trace["frames"]]
                exported = [e["sensor"]["measurements"] for e in data["exposures"]]
                self.assertEqual(stored == exported, sensor is None)
                with np.load(out / "images.npz", allow_pickle=False) as images:
                    self.assertEqual(images["rgb"].shape, (header["frames"], 120, 160, 3))
                    self.assertEqual(images["range_mm"].dtype, np.uint16)
        path.write_bytes(path.read_bytes() + b"tampered")
        with self.assertRaisesRegex(ValueError, "changed"):
            report.export(self.root, 0, self.root / "bad", sensor="Rigid")
        self.assertFalse((self.root / "bad").exists())
        with self.assertRaisesRegex(ValueError, "receipt.json"):
            runs.verify(self.root)

    def test_invalid_parallelism_leaves_no_partial_study(self):
        dest = self.root / "new"
        for n in (True, 0, 9):
            with self.assertRaisesRegex(ValueError, "workers"):
                runs.run(DESIGN, REFERENCE, dest, workers=n)
            self.assertFalse(dest.exists())
        with self.assertRaises(FileExistsError):
            runs.run(DESIGN, REFERENCE, self.root)

    def test_commands_pass_through_inputs_workers_and_sensor_override(self):
        with redirect_stdout(StringIO()), patch.object(runs, "run", return_value={}) as start:
            args = ["fidelity-study", str(DESIGN), "--profiles", str(REFERENCE)]
            cli.main([*args, "--workers", "3", "--output", str(self.root)])
        start.assert_called_once_with(DESIGN, REFERENCE, self.root, workers=3)
        with redirect_stdout(StringIO()), patch.object(runs, "verify", return_value={}) as verify:
            cli.main(["fidelity-verify", str(self.root), "--reference", "summary.json"])
        verify.assert_called_once_with(self.root, workers=1, reference=Path("summary.json"))
        with redirect_stdout(StringIO()), patch.object(report, "export", return_value={}) as export:
            args = ["fidelity-render", str(self.root), "--episode", "32"]
            cli.main([*args, "--sensor", "Rigid", "--output", "frames"])
        export.assert_called_once_with(self.root, 32, Path("frames"), sensor="Rigid")
