"""The grade is reproducible from exposed risks, confidence weights and frame counts."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from examples.make_demo import make_demo
from robodatakit import score_dataset, write_report
from robodatakit.cli import main
from robodatakit.quality import _motion, _redundancy, _review, _views, _status
from robodatakit.quality_data import inspect_rows
from robodatakit.quality_motion import inspect_motion
from robodatakit.quality_score import (
    LABELS,
    WEIGHTS,
    combine,
    pooled_scores,
    profile_id,
    resolve_profile,
    risk_score,
    summarize,
)

CONFIG = {
    "trajectory": dict(
        max_speed=10,
        max_acceleration=30,
        max_jerk=500,
        max_action_step=0.3,
        idle_range=0.05,
        idle_speed=0.1,
        idle_seconds=0.2,
    )
}


class Formula(unittest.TestCase):
    def setUp(self):
        self.p = resolve_profile(CONFIG)

    def test_scale_anchors_and_no_fabricated_scores(self):
        self.assertEqual(
            [risk_score(x, 0.1, 0.5) for x in (None, 0, 0.1, 0.5, 0.9)], [None, 100, 100, 0, 0]
        )
        self.assertAlmostEqual(risk_score(0.3, 0.1, 0.5), 50.0)
        self.assertEqual(combine([(1, 0, None), (0, 1, 7)]), (None, 0))
        self.assertEqual(combine([(30, 1, 0), (50, 0, None), (20, 0.5, 100)]), (25, 0.4))
        with self.assertRaises(ValueError):
            risk_score(float("nan"), 0.1, 0.5)

    def test_profile_deepcopy_validation_and_identity(self):
        self.assertEqual(profile_id(self.p), profile_id(resolve_profile(self.p)))
        changed = resolve_profile({"weights": {"video": 18}})
        self.assertEqual(resolve_profile({})["weights"]["video"], 15)
        self.assertNotEqual(profile_id(changed), profile_id(resolve_profile({})))
        for patch in (
            {"surprise": 1},
            {"weights": dict.fromkeys(WEIGHTS, 0)},
            {"weights": {"motion": True}},
            {"anchors": {"idle": [0.1, 0.1]}},
            {"video": {"width": 1}},
            {"gates": {"block_missing": 2}},
            {"video": {"dark": 250}},
            {"tolerance": float("inf")},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                resolve_profile(patch)

    def test_dataset_pooling_associativity_with_heterogeneous_coverage(self):
        rng = random.Random(37)
        eps = []
        for _ in range(30):
            ds = {
                k: dict(score=rng.uniform(0, 100), coverage=rng.choice([0.0, 0.5, 0.8, 1.0]))
                for k in LABELS
            }
            eps.append(
                dict(
                    frames=rng.randrange(1, 500),
                    status="ok",
                    dimensions=ds,
                    **pooled_scores(ds, WEIGHTS),
                )
            )
        result = summarize(eps, WEIGHTS)
        score, cov = combine((e["frames"], e["coverage"], e["score"]) for e in eps)
        self.assertAlmostEqual(result["score"], score)
        self.assertAlmostEqual(result["coverage"], cov)
        self.assertNotAlmostEqual(result["score"], sum(e["score"] for e in eps) / len(eps))

    def test_review_interval_union_and_incomplete_human_evidence(self):
        def snapshot(statuses):
            entries = [
                dict(frame=3, end_frame=4, id=str(i), review={"status": status})
                for i, status in enumerate(statuses)
            ]
            return (dict(events=entries, run_id="x"), "digest")

        for snap in [None, snapshot([]), snapshot(["pending", "uncertain"])]:
            d, _ = _review(self.p, 100, snap)
            self.assertIsNone(d["score"])
            self.assertEqual(d["coverage"], 0)
        d, r = _review(self.p, 100, snapshot(["confirmed", "confirmed", "dismissed", "pending"]))
        self.assertEqual(r["confirmed_frames"], 2)
        self.assertEqual(d["score"], 80)
        self.assertEqual(d["coverage"], 0.75)
        self.assertEqual(r["intervals"], [[3, 5]])

    def test_partial_motion_evidence_and_short_islands(self):
        info = {"fps": 10, "features": {k: {"shape": [1]} for k in ("action", "observation.state")}}

        def row(t):
            return {"timestamp": t, "action": [0], "observation.state": [0]}

        motion = inspect_motion([row(0), row(0.1), None, row(0.3), row(0.4)], info, CONFIG["trajectory"])
        motion_d, _ = _motion(self.p, motion, 5)
        self.assertAlmostEqual(motion_d["coverage"], 0.1)
        self.assertEqual(motion_d["score"], 100)
        self.assertIsNone(_redundancy(self.p, motion, 5, 1, 1)["score"])

    def test_worst_view_and_hard_gates_are_independent_of_score(self):
        base = dict(
            camera="A",
            expected=101,
            missing=0,
            matched=101,
            exposure_bad=0,
            blur_bad=0,
            eligible_freeze_windows=100,
            freeze_bad=0,
            p95_ms=0,
            p95_half_frames=0.0,
        )
        frozen = dict(base, camera="B", freeze_bad=100)
        video, sync = _views(self.p, [base, frozen], 101)
        self.assertEqual(video["score"], 70)
        self.assertEqual(sync["score"], 100)
        evidence = dict(
            integrity=dict(invalid=0, extra=0, jitter=0, error=None),
            review=None,
            cameras=[base, frozen],
            duplicate_group_size=1,
        )
        row = dict(
            frames=101,
            evidence=evidence,
            score=95,
            coverage=0.85,
            dimensions=dict(video=video, sync=sync),
        )
        self.assertEqual(_status(row, self.p)[0], "review")
        evidence["integrity"]["invalid"] = 1
        self.assertEqual(_status(row, self.p)[0], "blocked")


class Tables(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name)
        self.src = self.parent / "raw"
        make_demo(self.src)
        self.file = self.src / "data/chunk-000/file-000.parquet"

    def test_bad_frames_count_once_and_dont_bridge(self):
        data = pq.read_table(self.file).slice(0, 6).to_pylist()
        data[2]["action"][0] = float("nan")
        data[2]["index"] = 300
        data.pop(4)
        data.append(data[-1])
        info = json.loads((self.src / "meta/info.json").read_text())
        rows, times, fp, audit = inspect_rows(data, info, dict(length=6, dataset_from_index=0), 0.2)
        self.assertEqual((audit["invalid"], audit["extra"]), (3, 1))
        self.assertIsNone(fp)
        self.assertIsNotNone(times[2])
        self.assertIsNone(times[4])
        self.assertEqual(inspect_motion(rows, info, CONFIG["trajectory"])["speed"]["total"], 1)

    def test_physical_order_and_missing_shard(self):
        t = pq.read_table(self.file)
        pq.write_table(t.take(pa.array([0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11])), self.file)
        r = score_dataset(self.src, CONFIG)
        self.assertEqual(r["summary"]["counts"]["blocked"], 2)
        self.file.unlink()
        r = score_dataset(self.src, CONFIG)
        self.assertEqual(r["summary"]["counts"]["blocked"], 2)
        self.assertIsNone(r["episodes"][0]["dimensions"]["motion"]["score"])

    def test_table_only_and_unknown_or_duplicate_selection(self):
        r = score_dataset(self.src, CONFIG, episodes=[2])
        e = r["episodes"][0]
        self.assertEqual(e["status"], "review")
        self.assertEqual(e["score"], 100)
        for name in ("video", "sync", "review", "redundancy"):
            self.assertIsNone(e["dimensions"][name]["score"])
        for ids in [[], [1, 1], [-1], [3]]:
            with self.assertRaises(ValueError):
                score_dataset(self.src, CONFIG, episodes=ids)

    def test_invalid_trajectory_and_stale_review_are_rejected(self):
        with self.assertRaises(ValueError):
            score_dataset(self.src, dict(trajectory={"x": 1}))
        path = self.parent / "wrong.json"
        path.write_text(
            json.dumps(
                dict(schema="robodatakit.review/1", episode=0, config={}, events=[], run_id="stale")
            )
        )
        with self.assertRaisesRegex(ValueError, "run_id"):
            score_dataset(self.src, CONFIG, reviews=path)

    def test_json_and_safe_html_no_overwrite(self):
        title = "</script><script>bad()</script>"
        r = score_dataset(self.src, CONFIG, title=title)
        out = self.parent / "report.html"
        js = self.parent / "report.json"
        write_report(r, self.src, html_path=out, json_path=js)
        self.assertNotIn(title, out.read_text())
        self.assertEqual(json.loads(js.read_text()), r)
        payload = out.read_text().split('id="payload">')[1].split("</script>")[0]
        self.assertEqual(json.loads(payload), r)
        with self.assertRaises(ValueError):
            write_report(r, self.src, html_path=self.src / "report.html")
        with self.assertRaises(ValueError):
            write_report(r, self.src, html_path=out, json_path=self.parent / "other.json")
        self.assertFalse((self.parent / "other.json").exists())

    def test_cli_writes_report_even_for_blocked_data(self):
        make_demo(self.parent / "bad", broken=True)
        cfg = self.parent / "cfg.json"
        cfg.write_text(json.dumps(CONFIG))
        js = self.parent / "out.json"
        with redirect_stdout(StringIO()):
            rc = main(["score", str(self.parent / "bad"), "--profile", str(cfg), "--json", str(js)])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(js.read_text())["summary"]["counts"]["blocked"], 2)
