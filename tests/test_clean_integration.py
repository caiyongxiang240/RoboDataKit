"""Offline end-to-end checks from v0.4 decisions through output replays."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if any(find_spec(k) is None for k in ("av", "PIL", "pandas")):
    raise unittest.SkipTest("Requires pip install '.[clean]'")

from examples.make_clean_demo import make_demo
from robodatakit import check, clean_dataset
from robodatakit.clean_tables import DATA, MANIFEST, MAP, REPORT, source_tasks
from robodatakit.cli import main
from robodatakit.replay import build_replay


def digest(folder):
    return {
        p.name + str(p.parent): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob("*")
        if p.is_file()
    }


class CleanIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        demo = Path(tmp.name) / "lab"
        with redirect_stdout(StringIO()):
            make_demo(demo)
        cls.root = demo / "raw"
        cls.zero, cls.one = demo / "ep0.json", demo / "ep1.json"
        cls.before = digest(demo)

    @classmethod
    def tearDownClass(cls):
        assert cls.before == digest(cls.root.parent), "source or reviews changed"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name) / "clean"
        self.file = Path(tmp.name) / "edit.json"

    def test_multiple_cuts_round_trip_and_traceability(self):
        r = clean_dataset(self.root, [self.one, self.zero], self.dest)
        self.assertEqual(r, json.loads((self.dest / REPORT).read_text()))
        self.assertEqual(r["plans"][1]["removed"], [[5, 8], [14, 20]])
        self.assertEqual((r["output_episodes"], r["output_frames"]), (3, 31))
        self.assertEqual(check(self.dest)["status"], "PASS")
        data = pq.read_table(self.dest / DATA).to_pylist()
        raw = pq.read_table(self.root / DATA).to_pylist()
        lineage = pq.read_table(self.dest / MAP).to_pylist()
        self.assertEqual([e["source_index"] for e in lineage], [*range(25), *range(28, 34)])
        self.assertEqual([t["index"] for t in data], list(range(31)))
        for kept, trace in zip(data, lineage):
            for name in ["action", "observation.state"]:
                self.assertEqual(kept[name], raw[trace["source_index"]][name])
        self.assertEqual(lineage[25]["source_frame"], 8)
        self.assertEqual(lineage[25]["observation.images.side/source_pts_s"], 3.3)
        self.assertEqual(lineage[25]["observation.images.up/source_pts_s"], 2.8)
        self.assertEqual(lineage[25]["output_pts_s"], 2.5)
        self.assertEqual(
            [e["length"] for e in pq.read_table(self.dest / MANIFEST).to_pylist()], [20, 5, 6]
        )
        stats = json.loads((self.dest / "meta/stats.json").read_text())
        np.testing.assert_allclose(stats["action"]["std"], np.std([t["action"] for t in data], axis=0))
        self.assertEqual(stats["observation.images.side"]["count"], [31])
        self.assertEqual(source_tasks(self.dest), {0: "Follow the moving marker"})
        replay = build_replay(self.dest, 2, review_config={})
        self.assertEqual(replay["frames"], list(range(6)))
        self.assertEqual(replay["times"][0], 0)
        self.assertIsNone(replay["v"][0])
        for cam in replay["cameras"]:
            self.assertEqual(cam["missing"], 0)
            self.assertEqual(cam["pts"], [i / 10 for i in range(25, 31)])

    def test_cli_plan_scope_and_explicit_full_drop(self):
        stdout = StringIO()
        with redirect_stdout(stdout):
            code = main(["clean", str(self.root), "--review", str(self.one), "--dry-run"])
        self.assertEqual(code, 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan["output_frames"], 11)
        self.assertEqual(plan["excluded_by_scope"], 20)
        self.assertEqual(plan["cut_frames"], 9)
        with self.assertRaisesRegex(ValueError, "missing reviews"):
            clean_dataset(self.root, self.one, dry_run=True, unreviewed="error")
        result = clean_dataset(self.root, self.one, self.dest, mode="drop", unreviewed="keep")
        self.assertEqual(result["output_frames"], 20)
        self.assertEqual(result["dropped_episodes"], [1])
        self.assertEqual(result["plans"][0]["reviewed"], False)

    def test_do_not_publish_empty_or_replace_existing(self):
        plan = clean_dataset(self.root, self.one, dry_run=True, mode="drop")
        self.assertFalse(plan["segments"])
        with self.assertRaisesRegex(ValueError, "no frames"):
            clean_dataset(self.root, self.one, self.dest, mode="drop")
        self.assertFalse(self.dest.exists())
        self.dest.mkdir()
        for output in (self.dest, self.root / "sub", self.one):
            with self.assertRaisesRegex(ValueError, "outside"):
                clean_dataset(self.root, self.one, output)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            clean_dataset(self.root, [self.one, self.one], dry_run=True)

    def test_resolution_and_event_integrity(self):
        for defect in (
            "run",
            "missing",
            "duplicate",
            "manual",
            "pending",
            "uncertain",
            "axis",
            "span",
            "value",
        ):
            doc = json.loads(self.one.read_text())
            first = doc["events"][0]
            if defect == "run":
                doc["run_id"] = "different"
            elif defect == "missing":
                doc["events"].pop(0)
            elif defect == "duplicate":
                doc["events"].append(first)
            elif defect == "manual":
                doc["events"][-1]["axes"] = [1]
            elif defect in ("pending", "uncertain"):
                first["review"]["status"] = defect
            elif defect == "axis":
                first["axes"] = [0]
            elif defect == "span":
                first["end_frame"] += 1
            elif defect == "value":
                first["values"][0] += 0.1
            self.file.write_text(json.dumps(doc))
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                clean_dataset(self.root, self.file, dry_run=True)
            if defect in ("pending", "uncertain"):
                r = clean_dataset(self.root, self.file, dry_run=True, unresolved="keep")
                self.assertEqual(r["plans"][0]["counts"][defect], 1)

    def test_same_frame_count_changed_source_rejected(self):
        root = self.dest.parent / "other"
        shutil.copytree(self.root, root)
        data = pq.read_table(root / DATA)
        rows = data.to_pylist()
        rows[-1]["action"][0] += 0.001
        pq.write_table(pa.Table.from_pylist(rows, schema=data.schema), root / DATA)
        with self.assertRaisesRegex(ValueError, "run_id"):
            clean_dataset(root, self.one, dry_run=True)

    def test_no_partial_output_after_failure(self):
        with patch("robodatakit.clean.write_tables", side_effect=ValueError("simulated failure")):
            with self.assertRaisesRegex(ValueError, "simulated failure"):
                clean_dataset(self.root, self.one, self.dest)
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.dest.parent.glob(".robodatakit-*")))

    def test_reopen_cut_data_and_verify_legacy_config(self):
        cfg = json.loads(self.one.read_text())["config"]
        cfg["max_speed"] = 4.0
        d = build_replay(self.root, 0, cameras=["observation.images.up"], review_config=cfg)
        doc = dict(d["review"], episode=0, schema="robodatakit.review/1")
        doc["config"]["max_speed"] = 4  # JSON.stringify in v0.4
        self.file.write_text(json.dumps(doc))
        opts = dict(review_cameras=["observation.images.up"])
        with self.assertRaisesRegex(ValueError, "run_id"):
            clean_dataset(self.root, self.file, dry_run=True, **opts)
        r = clean_dataset(self.root, self.file, self.dest, config=cfg, **opts)
        self.assertEqual(len(r["video"]), 2)
        self.assertEqual(r["output_frames"], 20)
