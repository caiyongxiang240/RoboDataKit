"""Regression tests for distances, balancing, coverage and the holdout boundary."""

from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robodatakit.cli import main
from robodatakit.curate_select import select_subset, fixed_vectors, deduplicate
from robodatakit.curation import _policy, _scope, quality_gate, curate_dataset
from robodatakit.quality import score_dataset
from examples.make_demo import make_demo


def config(name):
    return json.loads((Path(__file__).parents[1] / f"examples/{name}.json").read_text(encoding="utf-8"))


def case(**opts):
    args = dict(
        ids=[2, 5, 7, 13, 19],
        Z=np.array([[0], [1], [3], [4], [10]]),
        scores=[75, 100, 80, 90, 70],
        labels=[0, 0, 0, 1, 1],
        tasks=[0, 0, 1, 0, 0],
        budget=3,
        method="hybrid",
    )
    return select_subset(**{**args, **opts})


class Sampling(unittest.TestCase):
    def test_two_seeds_same_recurrence(self):
        k = case(method="kcenter")
        fps = case(method="fps")
        self.assertEqual(k["ids"], [5, 19, 13])
        self.assertEqual(fps["ids"], [19, 2, 13])
        self.assertEqual([c["radius"] for c in k["curve"]], [9, 3, 1])
        self.assertAlmostEqual(fps["radius"], 1.0)
        self.assertEqual(case(method="fps", budget=5)["radius"], 0.0)
        # Same seed -> exactly the same order.
        scores = [75, 80, 95, 90, 100]
        self.assertEqual(
            case(method="kcenter", scores=scores)["ids"], case(method="fps", scores=scores)["ids"]
        )

    def test_exhaustion_balancing_and_task_priority(self):
        a = case(method="balanced", labels=[0, 0, 0, 0, 1], budget=4)
        self.assertEqual(a["ids"], [5, 19, 13, 7])
        self.assertEqual(case(budget=2)["tasks"], 2)
        self.assertIsNone(case()["coverage"])
        self.assertEqual(len(set(case(Z=np.zeros((5, 2)), budget=5)["ids"])), 5)

    def test_workspace_only_counts_new_voxels(self):
        r = case(method="workspace", cells=[{0, 1}, {0, 1, 2}, {2, 3}, {4, 5}, {5}], capacity=10)
        self.assertEqual(r["ids"], [5, 13, 7])
        self.assertEqual([c["gain"] for c in r["curve"]], [3, 2, 1])
        self.assertEqual(r["coverage"], 0.6)
        a = case(method="workspace", cells=[set()] * 5, capacity=1)
        self.assertEqual(a["ids"], [5, 13, 7])
        for kw in (
            dict(method="workspace"),
            dict(budget=0),
            dict(budget=6),
            dict(method="other"),
            dict(scores=[0] * 4 + [float("nan")]),
        ):
            with self.assertRaises(ValueError):
                case(**kw)

    def test_fixed_scale_rms(self):
        def ep(a):
            return dict(t=np.array([0.0, 1.0]), q=np.full((2, 1), a), u=np.zeros((2, 1)))

        X = fixed_vectors([ep(0.0), ep(2.0)], 32, [2], [1])
        self.assertAlmostEqual(np.linalg.norm(X[0] - X[1]), 1 / np.sqrt(2))
        np.testing.assert_equal(X, fixed_vectors([ep(0.0), ep(2.0), ep(99.0)], 32, [2], [1])[:2])
        with self.assertRaises(ValueError):
            fixed_vectors([ep(0.0)], 32, [0], [1])

    def test_only_direct_neighbors_suppressed(self):
        rows = {i: dict(score=100 - i, coverage=1) for i in range(4)}
        episodes = [dict(episode=i, primary=int(i == 3), counts={int(i == 3): 5}) for i in rows]
        plan = dict(
            train_ids=list(rows),
            near_edges=[dict(a=0, b=1), dict(a=1, b=2), dict(a=0, b=3)],
            exact_edges=[],
        )
        kept, removed = deduplicate(episodes, plan, rows)
        self.assertEqual(kept, [0, 2, 3])
        self.assertEqual(removed[1], dict(duplicate_of=0, kind="near"))
        rows[1]["score"] = 100
        rows[0]["coverage"] = 0.9
        kept, removed = deduplicate(episodes, plan, rows)
        self.assertEqual(kept, [1, 3])

    def test_locked_holdout_never_pulls_from_test(self):
        info = dict(total_episodes=8, splits={"train": "0:4", "validation": "4:6", "test": "6:8"})
        self.assertEqual(_scope(info, None), (list(range(6)), [4, 5]))
        for ids in ([4, 6], [1], [5, 5]):
            self.assertRaises(ValueError, _scope, info, ids)
        self.assertRaises(ValueError, _scope, dict(info, splits={"train": "0:3", "test": "2:8"}), None)

    def test_minima_validate_and_reject_missing_dimension(self):
        cfg = dict(budget=1, state_scale=[1, 1], action_scale=[1, 1], min_coverage=0.1)
        for bad in ({"missing": 88}, {"video": -1}, {"sync": None}):
            self.assertRaises(ValueError, _policy, dict(cfg, dimension_minima=bad))
        with TemporaryDirectory() as f:
            make_demo(Path(f))
            r = score_dataset(f, {})
        gate = _policy(dict(cfg, dimension_minima={"video": 60}))
        self.assertIn(
            "Video quality lacks evidence or falls below its threshold",
            quality_gate(r["episodes"][0], r["weights"], gate)[2],
        )

    def test_evidence_thresholds_and_manual_veto(self):
        with TemporaryDirectory() as f:
            make_demo(Path(f))
            report = score_dataset(f, {})
        row = report["episodes"][0]
        cfg = _policy(dict(budget=1, state_scale=[1, 1], action_scale=[1, 1], min_coverage=0.8))

        def reasons():
            return quality_gate(row, report["weights"], cfg)[2]

        self.assertIn("Insufficient scoring evidence", reasons())
        cfg.update(min_coverage=0.1, require_review=True)
        self.assertIn("Missing review snapshot", reasons())
        row["evidence"]["review"] = dict(total=2, decided=1, confirmed_frames=1)
        self.assertIn("Confirmed anomalies", reasons())
        self.assertIn("Review incomplete", reasons())
        row["evidence"]["review"] = dict(total=1, decided=1, confirmed_frames=0)
        self.assertFalse(reasons())
        row["status"] = "blocked"
        self.assertTrue(reasons())


@unittest.skipUnless(find_spec("sklearn") and find_spec("pandas"), "install curate extra")
class Curation(unittest.TestCase):
    def setUp(self):
        from examples.make_curation_demo import make_demo as generate

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "raw"
        generate(self.root)
        self.profile = config("quality_routes")
        self.cfg = config("curate_demo")
        self.features = config("distribution_demo")

    def run_plan(self, **args):
        return curate_dataset(self.root, self.profile, self.cfg, analysis=self.features, **args)

    def test_groups_do_not_pack_duplicates_into_validation(self):
        before = deepcopy((self.profile, self.cfg, self.features))
        # Analysis does not query hidden fixture truth.
        for name in ["known_modes", "injections"]:
            (self.root / "robodatakit" / (name + ".json")).unlink()
        r = self.run_plan()
        self.assertEqual(before, (self.profile, self.cfg, self.features))
        self.assertEqual(r["summary"]["eligible"], 81)
        self.assertEqual(r["partition"]["internal_validation_pairs"], [])
        self.assertEqual(r["summary"]["deduplicated"], 9)
        self.assertEqual(set(r["validation_ids"]) & set(r["features"]["fit_ids"]), set())
        self.assertEqual([e["status"] for e in r["episodes"][72:]], ["duplicate"] * 9 + ["rejected"] * 3)
        self.assertTrue(r["leakage"]["passed"])
        self.assertEqual(len(r["methods"]), 6)
        for m in r["methods"]:
            self.assertEqual(len(set(m["ids"])), 16)
            self.assertTrue(set(m["ids"]) <= set(r["features"]["fit_ids"]))
            radius = [v["radius"] for v in m["curve"]]
            self.assertEqual(radius, sorted(radius, reverse=True))
            self.assertEqual(m["occupied"], sum(v["gain"] for v in m["curve"]))
        locked = self.run_plan(validation_ids=r["validation_ids"])
        self.assertEqual(locked["train_ids"], r["train_ids"])
        self.assertEqual(locked["features"], r["features"])
        json.dumps(r, allow_nan=False)
        self.cfg["state_scale"][0] = 9
        self.features["workspace"]["bins"][0] = 99
        self.assertEqual(r["config"]["state_scale"][0], 2.4)
        self.assertEqual(r["analysis"]["workspace"]["bins"][0], 9)

    def test_fixed_validation_ineligible_or_related(self):
        for v in [[0], [81]]:
            self.assertRaises(ValueError, self.run_plan, validation_ids=v)
        self.cfg["budget"] = 1000
        self.assertRaises(ValueError, self.run_plan)
        self.cfg.update(budget=10, method="workspace")
        self.features["workspace"] = None
        self.assertRaises(ValueError, self.run_plan)

    def test_validation_data_never_fit(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        r = self.run_plan()
        i = r["validation_ids"][0]
        path = self.root / "data/chunk-000" / f"file-{i // 36:03d}.parquet"
        table = pq.read_table(path)
        rows = table.to_pylist()
        for row in rows:
            if row["episode_index"] == i:
                row["observation.state"][1] += 5.0
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
        after = self.run_plan(validation_ids=r["validation_ids"])
        self.assertEqual(after["features"], r["features"])
        self.assertEqual(after["methods"], r["methods"])

    def test_cli_and_exclusive_output(self):
        site = self.base / "demo.html"
        output = self.base / "export"
        options = [
            "curate",
            str(self.root),
            "--profile",
            "examples/quality_routes.json",
            "--config",
            "examples/curate_demo.json",
            "--analysis",
            "examples/distribution_demo.json",
            "--html",
            str(site),
            "--method",
            "fps",
            "--budget",
            "4",
            "--title",
            "</script><i>",
        ]
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            self.assertEqual(main(options), 0)
            self.assertFalse(output.exists())
            self.assertEqual(main(options + ["--output", str(output)]), 2)
            self.assertFalse(output.exists())
        text = site.read_text(encoding="utf-8")
        self.assertNotIn("</script><i>", text)
        self.assertNotIn("___CURATION_JSON___", text)


if __name__ == "__main__":
    unittest.main()
