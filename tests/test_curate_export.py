"""Check exported splits, correct statistics, transitive ancestry and all-or-nothing writes."""

from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if find_spec("pandas") is None:
    raise unittest.SkipTest("Requires pandas")

from examples.make_demo import make_demo
from robodatakit.clean_tables import DATA, MAP, MANIFEST, source_tasks
from robodatakit.curate_export import export_subsets
from robodatakit.curate_split import lineage_origins


def plan(train, validation):
    return {
        "train_ids": train,
        "validation_ids": validation,
        "leakage": {"passed": True},
        "episodes": [{"episode": i, "group": i} for i in sorted(set(train + validation))],
    }


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class CuratedExport(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.root, self.out = self.base / "source", self.base / "out"
        make_demo(self.root)

    def test_standalone_splits_and_train_only_stats(self):
        report = plan([0, 2], [1])
        result = export_subsets(self.root, self.out, report)
        self.assertEqual(read(self.out / "curation.json"), dict(report, export=result))
        for name, ids in (("train", [0, 2]), ("validation", [1])):
            part = self.out / name
            info = read(part / "meta/info.json")
            self.assertEqual(info["splits"], {name: f"0:{len(ids)}"})
            self.assertEqual(info["total_frames"], len(ids) * 6)
            self.assertEqual(source_tasks(part), {0: "Task 0"})
            self.assertEqual(result[name]["cameras"], [])
            self.assertEqual(result[name]["table_audit"], "PASS")
            self.assertEqual(result[name]["tasks"], ["Task 0"])
            self.assertEqual(result[name]["source_ids"], ids)
            lineage = pq.read_table(part / MAP).to_pydict()
            self.assertEqual(lineage["source_episode"], [i for i in ids for _ in range(6)])
            self.assertEqual(lineage["origin_episode"], lineage["source_episode"])
            self.assertEqual(lineage["origin_index"], [6 * i + t for i in ids for t in range(6)])
            rows = pq.read_table(part / DATA).to_pydict()
            self.assertEqual(rows["index"], list(range(len(ids) * 6)))
            self.assertEqual(rows["frame_index"], list(range(6)) * len(ids))
            self.assertEqual(rows["episode_index"], [i for i in range(len(ids)) for _ in range(6)])
            self.assertEqual(lineage_origins(part, info), dict(enumerate(ids)))
            stats = read(part / "meta/stats.json")["action"]
            self.assertEqual(stats["count"], [len(ids) * 6])
            self.assertAlmostEqual(stats["std"][1], 0.1 if name == "train" else 0.0)
        self.assertFalse((self.root / MAP).exists())
        with self.assertRaises(ValueError):
            export_subsets(self.root, self.out, report)
        with self.assertRaises(ValueError):
            export_subsets(self.root, self.root / "out", report)

    def test_nested_export_keeps_oldest_available_origin(self):
        export_subsets(self.root, self.out, plan([0, 2], [1]))
        again = self.base / "again"
        export_subsets(self.out / "train", again, plan([1], [0]))
        trace = pq.read_table(again / "train" / MAP).to_pydict()
        self.assertEqual(trace["source_episode"], [1] * 6)
        self.assertEqual(trace["origin_episode"], [2] * 6)
        self.assertEqual(trace["source_index"], list(range(6, 12)))
        self.assertEqual(trace["origin_index"], list(range(12, 18)))

    def test_boundary_refused_even_if_report_claims_success(self):
        shared = plan([0], [1])
        shared["episodes"][1]["group"] = 0
        for report in (
            plan([0, 0], [1]),
            plan([0], [0]),
            plan([], [2]),
            plan([1], []),
            plan([1], [4]),
            plan([1, 0], [2]),
            shared,
            dict(plan([0], [1]), leakage={"passed": False}),
        ):
            with self.subTest(report=report), self.assertRaises(ValueError):
                export_subsets(self.root, self.out, report)
            self.assertFalse(self.out.exists())
        (self.root / MAP).parent.mkdir()
        pq.write_table(
            pa.table({"episode_index": [0, 1, 2], "source_episode": [3, 3, 4]}), self.root / MAP
        )
        with self.assertRaisesRegex(ValueError, "origin"):
            export_subsets(self.root, self.out, plan([0], [1]))
        export_subsets(self.root, self.out, plan([0], [2]))
        lineage = pq.read_table(self.out / "train" / MAP)
        self.assertEqual(lineage["origin_episode"].to_pylist(), [3] * 6)
        self.assertNotIn("origin_frame", lineage.column_names)

    def test_validation_failure_prevents_publication_of_both(self):
        path = self.root / "data/chunk-000/file-001.parquet"
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            export_subsets(self.root, self.out, plan([0], [2]))
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.base.glob(".robodatakit-*")))

    @unittest.skipUnless(find_spec("av") and find_spec("PIL"), "requires PyAV and Pillow")
    def test_v05_lineage_both_cameras_and_reused_video_frame(self):
        from examples.make_clean_demo import make_demo as make_clean
        from robodatakit.clean import clean_dataset

        demo = self.base / "exercise"
        with redirect_stdout(StringIO()):
            make_clean(demo)
        trimmed = self.base / "trim"
        clean_dataset(demo / "raw", [demo / "ep0.json", demo / "ep1.json"], trimmed)
        with self.assertRaisesRegex(ValueError, "origin"):
            export_subsets(trimmed, self.out, plan([1], [2]))
        result = export_subsets(trimmed, self.out, plan([1, 2], [0]))
        self.assertEqual(result["train"]["frames"], 11)
        self.assertEqual(result["validation"]["frames"], 20)
        self.assertEqual(len(result["train"]["cameras"]), 2)
        trace = pq.read_table(self.out / "train" / MAP).to_pydict()
        self.assertEqual(trace["source_episode"], [1] * 5 + [2] * 6)
        self.assertEqual(trace["origin_episode"], [1] * 11)
        self.assertEqual(trace["origin_frame"], [*range(5), *range(8, 14)])
        self.assertEqual(trace["origin_index"], [*range(20, 25), *range(28, 34)])
        np.testing.assert_allclose(trace["output_pts_s"], np.arange(11) / 10)
        train_videos = result["train"]["video"]
        self.assertTrue(all(v["written"] == 11 for v in train_videos.values()))
        # Two distinct numeric episodes now point at the exact same source clip.
        manifest = demo / "raw" / MANIFEST
        rows = pq.read_table(manifest).to_pylist()
        for k in rows[0]:
            if k.startswith("videos/"):
                rows[1][k] = rows[0][k]
        pq.write_table(pa.Table.from_pylist(rows), manifest)
        with self.assertRaisesRegex(ValueError, "source video frame shared"):
            export_subsets(demo / "raw", self.base / "overlap", plan([0], [1]))
        self.assertFalse((self.base / "overlap").exists())
