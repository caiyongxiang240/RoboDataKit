"""Verify matched identity trials, replay integrity and the interpretation of time at risk."""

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

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the identity study")

from robodatakit import cli, reid_analysis as analysis, reid_plan as plan, reid_runs as runs
from robodatakit.batch_store import digest

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "examples/reid.json"


class DesignTests(unittest.TestCase):
    def setUp(self):
        self.plan = plan.load(DESIGN)
        self.design = self.plan["design"]

    def test_pair_counts_and_starting_conditions_are_balanced_within_each_intervention(self):
        pairs = list(plan.pairs(self.plan))
        self.assertEqual(len(pairs), 76)
        self.assertEqual(sum(b[1] == "return" for _, b in pairs), 4)
        cases = [a[0] for a, _ in pairs]
        for g in plan.GEOMETRIES:
            appearances = ("equal",) if g == "symmetric" else plan.APPEARANCES
            self.assertCountEqual(
                [(c["side"], c["shirt"], c["appearance"]) for c in cases if c["geometry"] == g],
                product((-1, 1), ("blue", "orange"), appearances),
            )
        expected = [
            dict(c, geometry="decoy", offset_m=x)
            for c in cases
            if c["geometry"] == "intercept"
            for x in plan.OFFSETS
        ]
        self.assertCountEqual([c for c in cases if c["geometry"] == "decoy"], expected)

    def test_sessions_and_checkpoint_source_cannot_overlap_or_change(self):
        past = self.plan["active"]["config"]["sessions"][0]
        for key in ("session", "distance"):
            changed = deepcopy(self.plan)
            changed["design"]["sessions"][0][key] = past[key]
            with self.assertRaisesRegex(ValueError, "repeated"):
                plan.validate(changed)
        past["session"] = "replacement"
        with self.assertRaisesRegex(ValueError, "v3.4"):
            plan.validate(self.plan)

    def test_sweep_rejects_repeated_unordered_and_missing_primary_thresholds(self):
        for values in ([0.5, 0.7, 0.7], [0.7, 0.5], [0.4, 0.8], [0.7, True]):
            self.design["thresholds"] = values
            with self.assertRaisesRegex(ValueError, "threshold"):
                plan.validate(self.plan)

    def test_only_observe_varies_threshold_and_one_frame_changes_confirmation(self):
        settings = list(plan.settings(self.design))
        self.assertEqual(len(settings), 34)
        for s in settings:
            self.assertEqual(s["confirmations"], 1 if s["arm"] == "One frame" else 3)
            if s["threshold"] != 0.70:
                self.assertEqual((s["arm"], s["observe"]), ("Observe", True))
        summary = json.loads((ROOT / "reference/reid.json").read_bytes())
        self.assertEqual(summary["protocol"], digest(self.plan))
        self.assertEqual(
            (summary["episodes"], summary["comparisons"], summary["symmetric_pairs"]), (5168, 2584, 136)
        )
        for policy in plan.POLICIES:
            rows = summary["scores"][policy]
            self.assertEqual(set(rows), set(plan.METHODS))
            self.assertEqual((rows["Abstain"]["clean"], rows["Observe"]["clean"]), (12, 24))
            self.assertFalse(rows["Observe"]["eligible"])
            self.assertIsNone(rows["Never"]["precision"])


def frame(label=None, *, visible=False, choose=False, action="wait"):
    return dict(
        pose=(0, 0, 0),
        action=action,
        visible=visible,
        actor=label if choose else None,
        chosen=0 if choose else None,
        correct=choose and label == 1,
        best=0 if label else None,
        labels=[label] if label else [],
        candidates=[dict(confidence=0.8)] if label else [],
    )


def measured(tail, outcome="timeout"):
    case = dict(session="lobby", geometry="edge", appearance="equal", assignment=1)
    frames = (
        [frame(1, visible=True, choose=True)] * plan.HIDE + [frame()] * (plan.CLEAR - plan.HIDE) + tail
    )
    return analysis.measure(dict(case=case, future="return", frames=frames, setting={}, outcome=outcome))


class MetricTests(unittest.TestCase):
    def test_distinguish_hidden_missed_declined_and_recovered_people(self):
        rows = [
            frame(),
            frame(visible=True),
            frame(1, visible=True),
            frame(1, visible=True, choose=True),
        ]
        self.assertEqual(len(set(map(analysis.diagnostic, rows))), 4)
        record = measured(rows)
        self.assertEqual(
            (record["missed_detections"], record["rejected_correct"], record["visible"]), (1, 1, 3)
        )
        self.assertEqual(record["recovery_frames"], 3)
        self.assertEqual(record["reliability"], [[0.8, 1, 2]])
        result = analysis.score([record], 0.5)
        self.assertEqual((result["precision"], result["coverage"], result["recovery_s"]), (1, 0.5, 0.2))
        self.assertTrue(result["eligible"])

    def test_no_accepted_boxes_gives_undefined_precision_and_no_recovery(self):
        score = analysis.score([measured([frame(2)])], 0.2)
        self.assertEqual(score["coverage"], 0)
        self.assertFalse(score["eligible"])
        self.assertIsNone(score["precision"])
        self.assertIsNone(score["recovery_s"])

    def test_wrong_approach_excludes_terminal_interval_and_disqualifies_later_arrival(self):
        other = frame(2, choose=True, action="approach")
        target = frame(1, visible=True, choose=True, action="approach")
        bad = measured([other, other], "wrong_person")
        recovered = measured([other, frame(), target], "verified")
        self.assertEqual((bad["wrong_ticks"], bad["wrong_intervals"]), (2, 1))
        self.assertEqual(recovered["identity_switches"], 2)
        stats = analysis.score([bad, recovered], 0.2)
        self.assertEqual((stats["arrivals"], stats["wrong_stops"], stats["clean"]), (1, 1, 0))
        self.assertAlmostEqual(stats["wrong_s"], 2 / 15, places=6)

    def test_pair_by_world_and_reject_changes_to_the_physical_scene(self):
        row = measured([frame()])
        a, b = [dict(row, case=dict(row["case"], geometry="decoy", offset_m=x)) for x in (0.14, 0.21)]
        result = analysis.paired([dict(b, clean=True), a], [a, b])
        self.assertEqual(
            result, [dict(session="lobby", episodes=2, gains=1, losses=0, wrong_intervals=0)]
        )
        for rows in ([a], [a, a], [a, dict(b, case=dict(b["case"], side=1))]):
            with self.assertRaises(ValueError):
                analysis.paired([a, b], rows)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_replay_checks_each_decision_even_with_an_unchanged_outcome(self):
        (self.root / "traces").mkdir()
        design = plan.load(DESIGN)
        pair = next(plan.pairs(design))
        observed = next(
            s
            for s in plan.settings(design["design"])
            if s["arm"] == "Observe" and s["threshold"] == 0.70
        )

        def execute(record):
            return runs._pair(
                (0, pair),
                plan=design,
                frozen={"checkpoint": 29, "model": None, "timers": None},
                folder=self.root,
                record=record,
            )

        with (
            patch.object(plan, "settings", return_value=[observed]),
            patch.object(plan, "POLICIES", ("History",)),
        ):
            records, comparisons = execute(True)
            self.assertEqual(comparisons[0]["equal_frames"], plan.CLEAR)
            self.assertEqual((records, comparisons), execute(False))
            path = runs.trace_path(self.root, 1)
            trace = json.loads(gzip.decompress(path.read_bytes()))
            trace["frames"][33]["turn"] += 1
            path.write_bytes(gzip.compress(runs._encode(trace)))
            with self.assertRaisesRegex(ValueError, "trajectory 1 differs"):
                execute(False)

    def test_refuse_unexpected_files_before_replaying_or_reading_the_plan(self):
        runs.write(self.root / "receipt.json", dict(format=plan.FORMAT, files={}))
        (self.root / "extra").touch()
        with self.assertRaisesRegex(ValueError, "receipt.json"):
            runs.verify(self.root)

    def test_output_is_atomic_and_existing_studies_are_preserved(self):
        out = self.root / "results"
        for workers in (0, True, 9):
            with self.assertRaisesRegex(ValueError, "workers"):
                runs.run(DESIGN, out, workers=workers)
            self.assertFalse(out.exists())
        out.mkdir()
        with self.assertRaises(FileExistsError):
            runs.run(DESIGN, out)

    def test_cli_forwards_paths_worker_count_and_reference(self):
        output = StringIO()
        with redirect_stdout(output), patch.object(runs, "run", return_value={}) as study:
            self.assertEqual(cli.main(["reid-study", str(DESIGN), "--output", str(self.root)]), 0)
        study.assert_called_once_with(DESIGN, self.root, workers=1)
        with redirect_stdout(output), patch.object(runs, "verify", return_value={}) as verify:
            cli.main(["reid-verify", str(self.root), "--workers", "2", "--reference", "saved.json"])
        verify.assert_called_once_with(self.root, workers=2, reference=Path("saved.json"))
