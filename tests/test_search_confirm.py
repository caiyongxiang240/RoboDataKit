"""Verify the blind evaluator with a disposable reservation and a small test batch."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise search confirmation")

from robodatakit import search_plan as plan
from robodatakit.batch_store import digest
from robodatakit.bench_engine import unpack
from robodatakit.memory_replay import WINDOW
from robodatakit.mining_runs import write
from robodatakit.pair_confirm import HISTORY
from robodatakit.pair_plan import read
from robodatakit.search_confirm import _release, confirm
from robodatakit.search_policy import CONTROLS

ROOT = Path(__file__).resolve().parents[1]
CALL = dict(dataset="corpus", split="train", instruction="go", window="public", relative="past")


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.root, self.vault = base / "study", base / "private"
        self.root.mkdir()
        plan.prepare(
            ROOT / "examples/search.json",
            ROOT / "examples/benchmark.json",
            base / "plan",
            reserve=self.vault,
        )
        record = plan.load(base / "plan")
        entries = [[name, name] for name in CONTROLS] + [["grid", "History"]]
        frozen = dict(entries=entries, ledger="a" * 64)
        validation = dict(
            selected="grid", results=[dict(name=name, candidate=policy) for name, policy in entries]
        )
        self.report = dict(
            status="selected", selection=digest(validation), frozen=digest(frozen), validation=validation
        )
        write(self.root / "finalists.json", frozen)
        write(self.root / "report.json", self.report)
        self.options = dict(
            commitment=plan.pin(record), selection=self.report["selection"], audit=base / "audit"
        )
        source = Mock()
        source.calls.return_value = [
            dict(CALL, dataset="search", split=s) for s in ("development", "validation")
        ]
        receipts = [dict(key=k) for k in ("first", "first", "second")]
        history = dict(
            source=HISTORY, corpus=read(ROOT / "reference/integrity.json")["corpus"], windows=[CALL]
        )
        replay = patch(
            "robodatakit.search_confirm.inspect", return_value=(record, self.report, source, receipts)
        )
        audit = patch("robodatakit.search_confirm.historical", return_value=history)
        self.replay = replay.start()
        self.audit = audit.start()
        self.addCleanup(replay.stop)
        self.addCleanup(audit.stop)

    def test_preserves_validation_choice_and_counts_shared_test_jobs_once(self):
        # Keep one complete pair per entry. The grid alias ties History on every test outcome.
        panel = plan.panel
        with patch.object(
            plan, "panel", side_effect=lambda cases, split: panel(cases, split)[:1]
        ) as select:
            result = confirm(self.root, self.vault, **self.options)
            select.assert_called_once()
            self.assertEqual(select.call_args.args[1], "test")
        self.replay.assert_called_once_with(self.root, replay=True)
        self.audit.assert_called_once_with(self.options["audit"])
        source = self.replay.return_value[2]
        self.assertEqual(len(source.calls.call_args.args[0]), 2)
        self.assertTrue(result["eligible"])
        self.assertEqual(
            (result["selected"], result["search_calls"], result["history_records"]), ("grid", 2, 1)
        )
        self.assertEqual([r["name"] for r in result["results"]], [*CONTROLS, "grid"])
        self.assertEqual(result["results"][0]["score"], result["results"][-1]["score"])
        private = self.vault / "result"
        report = read(private / "report.json")
        self.assertEqual(report["release"], result)
        self.assertEqual(report["scores"]["computed"], 6)
        self.assertEqual(len(report["receipts"]), 8)
        traces = list((private / "traces").glob("*/trace.json.gz"))
        self.assertEqual(len(traces), 6)
        count = sum(
            f["proposal"] is not None for path in traces for f in unpack(path.read_bytes())["frames"]
        )
        self.assertEqual(result["calls_audited"], count)
        for field in ("candidate", "families", "session", "receipts", "case", "seed", "records"):
            self.assertNotIn(f'"{field}"', json.dumps(result))
        self.assertNotIn(report["records"][0][0]["session"], json.dumps(result))
        with self.assertRaisesRegex(ValueError, "already been used"):
            confirm(self.root, self.vault, **self.options)

    def test_preconditions_fail_before_opening_the_reservation(self):
        with patch("robodatakit.search_confirm.open_reservation") as opening:
            for key in ("selection", "commitment"):
                with self.assertRaisesRegex(ValueError, "pinned"):
                    confirm(self.root, self.vault, **dict(self.options, **{key: "0" * 64}))
            history = self.audit.return_value
            for key in ("source", "corpus"):
                self.audit.return_value = dict(history, **{key: "0" * 64})
                with self.assertRaisesRegex(ValueError, "audit"):
                    confirm(self.root, self.vault, **self.options)
            self.report["status"] = "frozen"
            with self.assertRaisesRegex(ValueError, "validation"):
                confirm(self.root, self.vault, **self.options)
            self.report["status"] = "selected"
            self.report["validation"]["results"].pop()
            (self.root / "report.json").write_text(json.dumps(self.report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "frozen"):
                confirm(self.root, self.vault, **self.options)
            opening.assert_not_called()
        self.assertFalse((self.vault / "selection.json").exists())

    def test_failed_test_batch_still_consumes_the_reservation(self):
        with patch("robodatakit.search_confirm.batch", side_effect=RuntimeError("worker exit")):
            with self.assertRaisesRegex(RuntimeError, "worker exit"):
                confirm(self.root, self.vault, **self.options)
        self.assertFalse((self.vault / "result").exists())
        with self.assertRaisesRegex(ValueError, "already been used"):
            confirm(self.root, self.vault, **self.options)

    @unittest.skipUnless(os.name == "posix", "requires directory permissions")
    def test_vault_must_be_private_and_separate(self):
        self.vault.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "only the evaluator"):
            confirm(self.root, self.vault, **self.options)
        with self.assertRaisesRegex(ValueError, "separate"):
            confirm(self.root, self.root / "private", **self.options)
        self.replay.assert_not_called()

    def test_exact_and_shifted_informative_windows_withhold_every_score(self):
        for window in ("public", "shifted"):
            query = dict(CALL, split="test", window=window, length=WINDOW, low_information=False)
            for search, history in (([], [CALL]), ([CALL], [])):
                result = _release("grid", [{"name": "grid"}], [query], search, history)
                self.assertFalse(result["eligible"])
                self.assertNotIn("results", result)
                self.assertEqual(result["calls_audited"], 1)
                self.assertEqual(result["overlap"][0]["informative_full"], 1)
