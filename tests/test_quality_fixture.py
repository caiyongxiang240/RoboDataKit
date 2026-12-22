"""Exercise a known failure in each dimension through the public scoring pipeline."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if find_spec("av") is None or find_spec("PIL") is None:
    raise unittest.SkipTest("Quality demo requires PyAV and Pillow")

from examples.make_quality_demo import make_quality_demo
from robodatakit.quality import score_dataset


class QualityFixture(unittest.TestCase):
    def test_independent_defects_and_manual_review(self):
        profile = json.loads(
            (Path(__file__).resolve().parents[1] / "examples/quality_demo.json").read_text()
        )
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "exercise"
            make_quality_demo(dest)
            with self.assertRaises(FileExistsError):
                make_quality_demo(dest)
            report = score_dataset(dest / "raw", profile, reviews=[dest / "simulated-review.json"])

        json.dumps(report, allow_nan=False)
        rows = report["episodes"]
        self.assertEqual([row["frames"] for row in rows], [20] * 10)
        self.assertEqual([row["status"] for row in rows], ["ok", "blocked"] + ["review"] * 8)
        self.assertEqual(rows[0]["score"], 100)
        self.assertIsNone(rows[0]["dimensions"]["review"]["score"])
        evidence = [r["evidence"] for r in rows]
        self.assertEqual(evidence[1]["integrity"]["invalid"], 1)
        for name, hits, windows in (("speed", 2, 19), ("acceleration", 3, 18), ("jerk", 4, 17)):
            item = evidence[2]["motion"][name]
            self.assertEqual((item["bad"], item["total"]), (hits, windows))
        self.assertEqual(evidence[3]["motion"]["action"]["bad"], 2)
        self.assertEqual(evidence[3]["motion"]["speed"]["bad"], 0)
        views = {c["camera"].split(".")[-1]: c for c in evidence[4]["cameras"]}
        self.assertEqual(views["up"]["exposure_bad"], 0)
        self.assertEqual(views["side"]["exposure_bad"], 8)
        self.assertEqual(views["side"]["blur_bad"], 8)
        self.assertEqual(views["side"]["freeze_bad"], 7)
        self.assertEqual(views["side"]["eligible_freeze_windows"], 19)
        offset = max(evidence[5]["cameras"], key=lambda item: item["p95_ms"])
        self.assertEqual(offset["missing"], 0)
        self.assertAlmostEqual(offset["p95_ms"], 40.0, places=3)
        self.assertAlmostEqual(evidence[6]["motion"]["idle"]["bad"], 1.6, places=5)
        self.assertEqual([r["duplicate_group_size"] for r in evidence], [1, 0, 1, 1, 1, 1, 1, 2, 2, 1])
        self.assertEqual(evidence[9]["review"]["intervals"], [[8, 10]])
        self.assertEqual(rows[9]["auto_score"], 100)
        self.assertEqual(rows[9]["dimensions"]["review"]["score"], 0)
