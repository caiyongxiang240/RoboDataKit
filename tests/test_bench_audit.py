"""Exercise an integrity report from the original benchmark through the saved evidence."""

from contextlib import redirect_stdout
from hashlib import sha256
from importlib.util import find_spec
from io import StringIO
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import pyarrow.parquet as pq

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow for the integrity audit")

from robodatakit import bench_audit, bench_probe, bench_runs
from robodatakit.batch_store import digest
from robodatakit.bench_engine import unpack
from robodatakit.bench_events import analyze
from robodatakit.bench_plan import load_plan
from robodatakit.cli import main
from robodatakit.mining_runs import read

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "examples/benchmark.json"


def subset(*cases):
    plan = load_plan(PLAN)
    plan["cases"] = [c for c in plan["cases"] if c["id"] in cases]
    return plan


def command(*args):
    output = StringIO()
    with redirect_stdout(output):
        status = main([str(a) for a in args])
    if status:
        raise AssertionError(args)
    return json.loads(output.getvalue())


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.source = cls.root / "source"
        cls.corpus = cls.root / "corpus"
        with ZipFile(ROOT / "reference/memory-activities.zip") as data:
            data.extractall(cls.corpus)
        plan = subset(
            "screen-1",
            "extended-1",
            "extended-test-1",
            "extended-test-3",
            "lateral-test",
            "delayed-test",
        )
        bench_runs.run(plan, cls.source)

    def test_lineage_matches_review_and_training_without_changing_the_source(self):
        before = bench_audit._files(self.source)
        dest = self.root / "full"
        report = command("benchmark-audit", self.source, "--output", dest, "--corpus", self.corpus)
        self.assertEqual(report["episodes"], 12)
        self.assertEqual(report["examples"], 1529)
        self.assertTrue(command("benchmark-audit-verify", dest)["verified"])
        self.assertEqual(bench_audit._files(self.source), before)
        summary = read(dest / "summary.json")
        matches = summary["matches"]
        self.assertEqual(
            [(m["session"], m["source_split"], m["frame"]) for m in matches],
            [("person-1", "validation", 60), ("person-3", "development", 60)],
        )
        self.assertEqual([m["window"][:10] for m in matches], ["c39184961c", "0ad7b22f49"])
        self.assertEqual(
            [r["excluded"] for r in summary["sensitivities"]],
            [[], ["person-3"], ["person-1", "person-3"]],
        )
        calls = pq.read_table(dest / "decisions.parquet").to_pylist()
        self.assertEqual(len({r["decision"] for r in calls}), report["calls"])
        self.assertEqual({r["corpus"] for r in calls}, {summary["corpus"]})
        rows = [r for r in calls if r["review"]]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["window"], matches[1]["window"])
        self.assertEqual(rows[0]["review"], read(self.source / "batch.json")["events"][0]["id"])
        labels = pq.read_table(dest / "examples.parquet").to_pylist()
        training = next(r for r in labels if r["episode"] == "3.1-recover" and r["frame"] == 0)
        self.assertEqual(training["label"], "approach")
        self.assertEqual(
            {r["episode"] for r in calls if r["window"] == training["window"]}, {"lateral-test"}
        )
        delayed = next(
            r
            for r in calls
            if r["episode"] == "delayed-test" and r["frame"] == 60 and r["arm"] == "baseline"
        )
        self.assertGreater(delayed["applied_frame"], delayed["frame"])
        trace = unpack((dest / "traces/reference" / (delayed["trace_key"] + ".json.gz")).read_bytes())
        delivery = trace["frames"][delayed["applied_frame"]]
        self.assertEqual(delivery["issued_frame"], delayed["frame"])
        self.assertEqual(json.loads(delayed["applied_control"]), delivery["control"])
        html = (dest / "report.html").read_text(encoding="utf-8")
        self.assertNotIn("___BENCH_AUDIT_JSON___", html)
        self.assertIn(matches[0]["window"], html)
        with self.assertRaises(FileExistsError):
            bench_audit.build(self.source, dest)

    def test_comparison_reuses_trace_keys_but_never_doubles_test_counts(self):
        dest = self.root / "comparison"
        bench_audit.build(self.source, dest, compare_run=self.source)
        bench_audit.verify(dest)
        report = read(dest / "summary.json")
        self.assertEqual(report["episodes"], 24)
        self.assertEqual(report["sensitivities"][0]["baseline"]["trials"], 4)
        edge = next(
            r for r in report["comparisons"] if r["dataset"] == "comparison" and r["split"] == "test"
        )
        self.assertEqual(edge["exact"], report["windows"]["distinct_test_windows"])
        rows = pq.read_table(dest / "decisions.parquet").to_pylist()
        self.assertEqual(len({r["decision"] for r in rows}), len(rows))
        self.assertEqual(pq.read_table(dest / "examples.parquet").num_rows, 0)

    def test_changed_receipts_and_resealed_decisions_are_detected(self):
        dest = self.root / "altered"
        bench_audit.build(self.source, dest)
        file = dest / "decisions.parquet"
        table = pq.read_table(file)
        calls = table.to_pylist()
        calls[0]["window"] = "0" * 64
        pq.write_table(table.from_pylist(calls, schema=table.schema), file)
        with self.assertRaisesRegex(ValueError, "changed integrity"):
            bench_audit.verify(dest)
        receipt = read(dest / "receipt.json")
        receipt["files"][file.name] = sha256(file.read_bytes()).hexdigest()
        (dest / "receipt.json").write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "decision disagrees"):
            bench_audit.verify(dest)

    def test_publication_is_atomic_and_rejects_an_incompatible_study(self):
        dest = self.root / "incomplete"
        with self.assertRaisesRegex(ValueError, "all-seeds"):
            bench_audit.build(self.source, dest, probes=True)
        with self.assertRaisesRegex(ValueError, "locked reference"):
            bench_audit.build(self.source, dest, reference=ROOT / "reference/integrity.json")
        self.assertFalse(dest.exists())
        with self.assertRaisesRegex(ValueError, "outside"):
            bench_audit.build(self.source, self.source / "audit")

    def test_no_search_and_no_earlier_partition_still_produce_typed_tables(self):
        source = self.root / "single"
        dest = self.root / "empty"
        plan = subset("lateral-test")
        plan["cases"][0]["id"] = "</script><script>alert(1)</script>"
        bench_runs.run(plan, source, scope="test")
        bench_audit.build(source, dest)
        self.assertTrue(bench_audit.verify(dest)["verified"])
        self.assertNotIn(plan["cases"][0]["id"], (dest / "report.html").read_text(encoding="utf-8"))
        for name, column in (("search_events", "swept_frame"), ("matches", "pairs")):
            table = pq.read_table(dest / (name + ".parquet"))
            self.assertEqual(table.num_rows, 0)
            self.assertEqual(str(table.schema.field(column).type), "int64")


class PilotTests(unittest.TestCase):
    def test_screen_changes_are_local_and_causal(self):
        plan = load_plan(PLAN, all_seeds=True)
        self.assertEqual(digest(plan), bench_probe.PLAN)
        rows = []
        for run in islice(bench_probe.trials(plan), 5):
            score, _ = analyze(run)
            rows.append(bench_probe.record(run, score))
        result = bench_probe.summarize(rows)
        self.assertEqual(result["matched_pairs"], 2)
        self.assertEqual(result["different_4s_inputs_with_short_screen"], 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bench_probe.summarize(rows + rows)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bench_probe.summarize(rows[:-1])
        rows[0]["prefix_before_clear"] = "changed"
        with self.assertRaisesRegex(ValueError, "diverged"):
            bench_probe.summarize(rows)

    def test_portable_study_covers_the_archived_experiments(self):
        result = read(ROOT / "reference/integrity.json")
        self.assertEqual(result["benchmark"], digest(read(ROOT / "reference/benchmark-full.json")))
        self.assertEqual((result["episodes"], result["calls"], result["examples"]), (510, 7016, 1529))
        self.assertEqual(result["windows"]["test_calls"], 1173)
        self.assertEqual(
            result["probe"]["records"],
            "eb079d5b0925439bef55627bf891ec7544512fc6a00352d293f1db6e271d938e",
        )
        self.assertEqual(result["probe"]["matched_pairs"], 144)
        self.assertEqual(result["groups"]["count"], 7)
        self.assertEqual(result["groups"]["sign_p"], 0.5)
        self.assertEqual(result["expiry"]["requested_frame"], 60)
        self.assertIsNone(result["expiry"]["applied_frame"])
        self.assertIsNone(result["expiry"]["swept_frame"])
