"""Exercise public evidence reconstruction and the one-use evaluator boundary."""

from contextlib import redirect_stdout
import gzip
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the observability study")

from robodatakit.batch_store import _encode, digest
from robodatakit.bench_audit import _files
from robodatakit.cli import main
from robodatakit.pair_analysis import coverage, overlap
from robodatakit.pair_confirm import HISTORY, _release, _trusted_windows, confirm
from robodatakit.pair_plan import load, read
from robodatakit.pair_report import Viewer
from robodatakit.pair_runs import run, verify

ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    output = StringIO()
    with redirect_stdout(output):
        if main(list(map(str, args))) != 0:
            raise AssertionError(output.getvalue())
    return json.loads(output.getvalue())


def replace(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def reseal(folder):
    receipt = folder / "receipt.json"
    replace(receipt, dict(read(receipt), files=_files(folder)))


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.plan, cls.vault = cls.root / "plan", cls.root / "vault"
        cls.dev, cls.val = cls.root / "development", cls.root / "validation"
        cls.benchmark = cls.root / "benchmark.json"
        b = read(ROOT / "examples/benchmark.json")
        b["policies"] = {
            arm: dict(name=name, models=[dict(mode=name, seed=29)])
            for arm, name in (("baseline", "idle"), ("candidate", "rule"))
        }
        replace(cls.benchmark, b)
        design = read(ROOT / "examples/paired.json")
        design["sources"].pop(1)
        design["sources"][0]["session"] = "</script>aisle"
        design.update(clear_frames=[60, 66], delays_ms=[60], test_groups=1)
        path = cls.root / "design.json"
        replace(path, design)
        info = cli("pair-plan", path, "--output", cls.plan, "--reserve", cls.vault)
        cls.pin = info["commitment"]
        for split, dest in (("development", cls.dev), ("validation", cls.val)):
            cli("pair-run", cls.plan, "--benchmark", cls.benchmark, "--split", split, "--output", dest)

    def test_public_pair_has_a_cue_but_idle_makes_no_new_decision(self):
        summary = read(self.dev / "summary.json")
        self.assertEqual((summary["visible"], summary["calls"], summary["changed"]), (8, 8, 0))
        self.assertEqual(summary["median_lag_frames"], 14)
        html = (self.dev / "report.html").read_text(encoding="utf-8")
        self.assertNotIn("___PAIR_JSON___", html)
        self.assertNotIn("</script>aisle", html)
        self.assertNotIn(read(self.vault / "reservation.json")["nonce"], html)
        self.assertIn("\\u003c/script\\u003eaisle", html)
        check = cli("pair-verify", self.dev, "--reference", self.dev / "summary.json")
        self.assertTrue(check["verified"])
        with self.assertRaisesRegex(ValueError, "locked"):
            verify(self.dev, reference=self.val / "summary.json")

    def test_coverage_preserves_omitted_missing_and_completed_cases(self):
        plan = load(self.plan)
        cases = [c for c in plan["cases"] if c["split"] == "development"]
        records = read(self.dev / "pairs.json")
        support = coverage(plan["design"], cases, records[:-1])
        self.assertEqual(
            [support[k] for k in ("possible", "planned", "observed", "omitted_cells")], [16, 8, 7, 8]
        )
        self.assertEqual(support["missing"], [records[-1]["id"]])
        self.assertEqual(sum(1 for c in support["cells"] if c["planned"] and not c["observed"]), 1)
        for invalid in (records + [records[0]], [dict(records[0], side=0)]):
            with self.assertRaises(ValueError):
                coverage(plan["design"], cases, invalid)

    def test_changed_and_resealed_pair_evidence_is_rejected(self):
        root = copytree(self.dev, self.root / "changed")
        path = root / "pairs.json"
        rows = read(path)
        rows[0]["public_frame"] = 60
        replace(path, rows)
        with self.assertRaisesRegex(ValueError, "changed paired"):
            verify(root)
        reseal(root)
        with self.assertRaisesRegex(ValueError, "mismatch with recorded"):
            verify(root)

    def test_resealed_jobs_from_a_different_renderer_cannot_enter_one_study(self):
        root = copytree(self.dev, self.root / "mixed")
        key = read(root / "pairs.json")[0]["id"]
        for path in (root / "traces").glob(key + "-*.json.gz"):
            trace = json.loads(gzip.decompress(path.read_bytes()))
            trace["job"]["renderer"] = "f" * 64
            trace["key"] = digest(trace["job"])
            path.write_bytes(gzip.compress(_encode(trace)))
        reseal(root)
        with self.assertRaisesRegex(ValueError, "mixed simulation"):
            verify(root, reference=self.dev / "summary.json")

    def test_replay_detects_edits_outside_the_scorecard(self):
        root = copytree(self.dev, self.root / "edited")
        path = next((root / "traces").glob("*.json.gz"))
        run = json.loads(gzip.decompress(path.read_bytes()))
        run["frames"][0]["teacher"] = "changed"
        path.write_bytes(gzip.compress(_encode(run)))
        reseal(root)
        with self.assertRaisesRegex(ValueError, "replay differs"):
            verify(root, replay=True)

    def test_test_cases_cannot_be_exposed_in_public_runs(self):
        for kwargs in (dict(split="test"), dict(split="validation", depth=True), dict(seed=-1)):
            with self.assertRaises(ValueError):
                run(self.plan, self.benchmark, self.root / "invalid", **kwargs)
            self.assertFalse((self.root / "invalid").exists())
        with self.assertRaises(ValueError):
            Viewer().add(dict(split="test"), None, None)
        with self.assertRaises(ValueError):
            confirm(self.dev / "private", self.pin, self.dev, self.val)

    def test_selection_and_history_are_checked_before_using_the_reservation(self):
        dev, val = [read(folder / "config.json") for folder in (self.dev, self.val)]
        changed = dict(val, selection=dict(val["selection"], arm="candidate"))
        for a, b, pin in ((dev, val, "0" * 64), (dev, changed, self.pin), (val, dev, self.pin)):
            with patch(
                "robodatakit.pair_confirm.inspect", side_effect=[(a, [], None, {}), (b, [], None, {})]
            ):
                with self.assertRaisesRegex(ValueError, "committed design"):
                    confirm(self.vault, pin, self.dev, self.val)
        dev["selection"]["policy"]["corpus"] = "1" * 64
        val["selection"] = dev["selection"]
        with patch(
            "robodatakit.pair_confirm.inspect", side_effect=[(dev, [], None, {}), (val, [], None, {})]
        ):
            with self.assertRaisesRegex(ValueError, "training history"):
                confirm(self.vault, self.pin, self.dev, self.val)

    @unittest.skipUnless(os.name == "posix", "requires directory permissions")
    def test_shared_vault_is_rejected_before_simulation(self):
        directory = self.root / "shared"
        directory.mkdir()
        directory.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "only the evaluator"):
            confirm(directory, self.pin, self.dev, self.val)

    def test_locked_history_matches_the_portable_development_scorecard(self):
        self.assertEqual(HISTORY, digest(read(ROOT / "reference/integrity.json")))
        self.assertEqual(HISTORY, read(ROOT / "reference/observability.json")["history"])

    def test_portable_history_preserves_exact_keys_at_confirmation(self):
        # A renderer difference can change an unrelated historical image without changing
        # any measured overlaps. Confirmation still requires the original, exact windows.
        first = dict(source=HISTORY, corpus="test", windows=[dict(window="a")])
        other = dict(first, windows=[dict(window="b")])
        model = dict(corpus="test")
        with self.assertRaisesRegex(ValueError, "original v3.1 audit"):
            _trusted_windows(model, first, None, None)
        with patch("robodatakit.pair_confirm.historical", return_value=first):
            self.assertEqual(_trusted_windows(model, first, None, self.root), first["windows"])
            for dev, val in ((other, None), (first, other)):
                with self.assertRaisesRegex(ValueError, "evaluator's audit"):
                    _trusted_windows(model, dev, val, self.root)
        with patch("robodatakit.pair_confirm.historical", return_value=dict(first, source="0" * 64)):
            with self.assertRaisesRegex(ValueError, "evaluator's audit"):
                _trusted_windows(model, first, None, self.root)

    def test_portable_scores_identify_the_specific_difference(self):
        path = self.root / "reference.json"
        summary = read(self.dev / "summary.json")
        replace(path, dict(summary, arrivals=99, visible=12))
        with self.assertRaisesRegex(ValueError, "reference in arrivals, visible"):
            verify(self.dev, reference=path)

    def test_one_separate_confirmation_releases_only_aggregates(self):
        vault = self.root / "held"
        vault.mkdir(mode=0o700)
        (vault / "reservation.json").write_bytes((self.vault / "reservation.json").read_bytes())
        result = cli(
            "pair-confirm",
            vault,
            "--commitment",
            self.pin,
            "--development",
            self.dev,
            "--validation",
            self.val,
        )
        self.assertEqual(
            result,
            dict(
                eligible=True,
                observed=8,
                visible=8,
                censored=0,
                calls=8,
                changed=0,
                arrivals=0,
                searches=0,
            ),
        )
        self.assertFalse((vault / "result/report.html").exists())
        self.assertEqual(
            {x["split"] for x in read(vault / "result/overlap.json")}, {"development", "validation"}
        )
        with self.assertRaisesRegex(ValueError, "already"):
            confirm(vault, self.pin, self.dev, self.val)
        with self.assertRaises(ValueError):
            verify(vault / "result")

    def test_cross_partition_hits_are_counted_once_and_block_release(self):
        call = dict(
            dataset="corpus",
            split="train",
            window="w",
            instruction="go",
            relative="r",
            length=31,
            low_information=False,
        )
        queries = [
            call,
            dict(call, window="shift"),
            dict(call, low_information=True),
            dict(call, length=1),
        ]
        rows = overlap(queries, [call, call])
        self.assertEqual(
            rows,
            [dict(dataset="corpus", split="train", queries=4, exact=3, shifted=1, informative_full=2)],
        )
        result = _release({"arrivals": 8}, rows)
        self.assertFalse(result["eligible"])
        self.assertNotIn("arrivals", result)
