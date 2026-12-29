"""Reproduce the legacy walking endpoints and isolate the four timing and sensor factors."""

from importlib.util import find_spec
from itertools import product
import json
from pathlib import Path
import unittest

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow to exercise the walking diagnostic")

from robodatakit.batch_store import digest
from robodatakit.bench_engine import execute
from robodatakit.bench_plan import jobs_for, load_plan
from robodatakit.bench_score import evaluate
from robodatakit.pair_depth import summarize, trials

ROOT = Path(__file__).resolve().parents[1]


def changed(run, **settings):
    job = dict(run["job"], **settings)
    return dict(run, job=job, key=digest(job))


class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plan = load_plan(ROOT / "examples/benchmark.json", all_seeds=True)
        cls.legacy = {
            j["id"]: j
            for j in jobs_for(plan, splits=("test",), arms=("baseline",))
            if j["policy"]["seed"] == 29
        }
        cls.runs = list(trials(cls.legacy["walking-test"]["policy"]))
        cls.rows = summarize(cls.runs)

    def test_endpoints_reproduce_the_benchmark_without_claiming_new_test_sources(self):
        results = json.loads((ROOT / "reference/benchmark-full.json").read_text(encoding="utf-8"))
        expected = {r["id"]: r["baseline"] for r in results["results"] if r["seed"] == 29}
        for mask, name in ((0, "walking-test"), (15, "depth-test")):
            run = self.runs[mask]
            historical = execute(self.legacy[name])
            self.assertEqual(evaluate(run), expected[name])
            self.assertEqual(run["frames"], historical["frames"])
            self.assertEqual(run["views"], historical["views"])
        self.assertEqual({r["job"]["split"] for r in self.runs}, {"development"})
        self.assertEqual({r["job"]["session"] for r in self.runs}, {"legacy-walking"})

    def test_factorial_design_and_minimum_distance(self):
        observed = {
            (r["bias_m"], r["depth_hz"], r["rgb_delay_ms"], r["inference_ms"]) for r in self.rows
        }
        self.assertEqual(observed, set(product((0, 0.12), (15, 5), (0, 60), (0, 120))))
        self.assertEqual([r["mask"] for r in self.rows], list(range(16)))
        self.assertEqual([self.rows[i]["min_gap_m"] for i in (0, 15)], [0.209616, 0.670808])
        self.assertEqual(sum(r["outcome"] == "false_stop" for r in self.rows), 10)
        self.assertTrue(all(r["outcome"] == "false_stop" for r in self.rows if r["rgb_delay_ms"]))

    def test_public_observations_proposals_and_applied_motion_have_distinct_onsets(self):
        bias, sparse, slow = (self.rows[i] for i in (1, 2, 8))
        self.assertEqual((bias["first_public_frame"], bias["common_frames"]), (82, 84))
        self.assertIsNone(bias["first_pose_frame"])
        self.assertNotEqual(self.runs[0]["frames"][1]["source"], self.runs[2]["frames"][1]["source"])
        self.assertIsNone(sparse["first_public_frame"])
        self.assertIsNone(slow["first_proposal_frame"])
        self.assertEqual(slow["first_action_frame"], 0)
        self.assertEqual((slow["first_pose_frame"], slow["first_public_frame"]), (1, 1))

    def test_archive_order_and_revision_do_not_change_the_summary(self):
        archived = [changed(run, simulator="a" * 64) for run in self.runs]
        archived[2] = json.loads(json.dumps(archived[2]))
        self.assertEqual(summarize(reversed(archived)), self.rows)

    def test_incomplete_mixed_or_tampered_panels_are_rejected(self):
        first, *others = self.runs
        for panel in (
            others,
            self.runs + [first],
            [changed(first, simulator="b" * 64)] + others,
            [changed(first, timing=others[-1]["job"]["timing"])] + others,
            [dict(first, views={})] + others,
        ):
            with self.assertRaises(ValueError):
                summarize(panel)
