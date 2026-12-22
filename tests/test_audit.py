import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from examples.make_demo import make_demo
from robodatakit import check
from robodatakit.cli import main


class DataChecks(unittest.TestCase):
    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)
        self.root = self.tmp / "clean"
        make_demo(self.root)
        self.src = self.root / "data/chunk-000/file-000.parquet"
        self.meta = self.root / "meta/episodes/chunk-000/file-000.parquet"

    def edit(self, file, mutation):
        table = pq.read_table(file)
        rows = table.to_pylist()
        mutation(rows)
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), file)

    def cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(["check", *map(str, args)])

    def test_exact_clean_shared_shard_and_reset_read_only(self):
        def contents():
            return {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}

        before = contents()
        report = check(self.root)
        self.assertEqual(
            (report["status"], report["episodes_seen"], report["rows_read"]), ("PASS", 3, 18)
        )
        self.assertIn("video", report["unchecked"])
        self.assertEqual(self.cli(self.root), 0)
        self.assertEqual(contents(), before)

    def test_fault_injection_with_exact_locations(self):
        broken = self.tmp / "broken"
        make_demo(broken, broken=True)
        report_path = self.tmp / "out.json"
        self.assertEqual(self.cli(broken, "--json", report_path), 1)
        report = json.loads(report_path.read_text())
        self.assertEqual(report["errors"], 2)
        self.assertEqual(report["warnings"], 0)
        self.assertEqual(
            [(x["rule"], x["episode"], x["frame"]) for x in report["examples"]],
            [("non_finite", 1, 2), ("time_order", 2, 3)],
        )

    def test_time_jitter_is_configurable_warning(self):
        self.edit(self.src, lambda r: r[5].update(timestamp=5.4 / 30))
        self.assertEqual(check(self.root)["counts"], {"time_interval": 1})
        self.assertEqual(self.cli(self.root), 0)
        self.assertEqual(check(self.root, tolerance=0.5)["status"], "PASS")

    def test_missing_shard(self):
        self.src.unlink()
        report = check(self.root)
        self.assertEqual(report["counts"]["missing_shard"], 1)
        self.assertEqual(report["counts"]["episode_length"], 2)
        self.assertEqual(self.cli(self.root), 1)

    def test_missing_row(self):
        self.edit(self.src, lambda r: r.pop(3))
        counts = check(self.root)["counts"]
        for key in ("frame_sequence", "episode_length", "frame_count"):
            self.assertEqual(counts[key], 1)

    def test_overlap(self):
        self.edit(self.meta, lambda r: r[1].update(dataset_from_index=5))
        counts = check(self.root)["counts"]
        self.assertIn("span_gap_or_overlap", counts)
        self.assertIn("invalid_span", counts)

    def test_displaced_episode(self):
        self.edit(self.meta, lambda r: r[0].update({"data/file_index": 1}))
        self.assertEqual(check(self.root)["counts"]["wrong_shard"], 6)

    def test_malformed_vectors(self):
        def mutate(rows):
            rows[0]["action"] = [1.0]
            rows[1]["observation.state"] = [1.0, float("inf")]
            rows[2]["action"] = None
            rows[3]["action"] = [None, 0.0]

        self.edit(self.src, mutate)
        counts = check(self.root)["counts"]
        self.assertEqual(counts, {"non_finite": 2, "vector_shape": 2})

    def test_duplicate_frame_not_sorted_away(self):
        self.edit(self.src, lambda r: r[1].update(frame_index=0))
        self.assertIn("frame_sequence", check(self.root)["counts"])

    def test_missing_column(self):
        table = pq.read_table(self.src).drop(["action"])
        pq.write_table(table, self.src)
        self.assertIn("missing_column", check(self.root)["counts"])

    def test_corrupt_parquet(self):
        self.src.write_bytes(b"unreadable")
        self.assertEqual(self.cli(self.root), 2)

    def test_output_guard_and_no_overwrite(self):
        self.assertEqual(self.cli(self.root, "--json", self.root / "log.json"), 2)
        self.assertFalse((self.root / "log.json").exists())
        file = self.tmp / "saved.json"
        file.write_text("KEEP")
        self.assertEqual(self.cli(self.root, "--json", file), 2)
        self.assertEqual(file.read_text(), "KEEP")

    def test_unsupported_input(self):
        self.assertEqual(self.cli(self.tmp / "missing"), 2)
        self.assertEqual(self.cli(self.root, "--tolerance", -1), 2)
        (self.root / "meta/info.json").write_text('{"codebase_version":"v2.1"}')
        self.assertEqual(self.cli(self.root), 2)

    def test_type_error_and_bounded_examples(self):
        table = pq.read_table(self.src)
        values = pa.array([[float("nan"), 0.0]] * len(table), type=pa.list_(pa.float64()))
        pq.write_table(table.set_column(table.column_names.index("action"), "action", values), self.src)
        report = check(self.root)
        self.assertEqual(report["counts"], {"vector_type": 1, "non_finite": 12})
        self.assertEqual(len(report["examples"]), 11)
