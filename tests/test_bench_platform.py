"""Release invariants for the manifest, selection boundary and reserved scorecard."""

from copy import deepcopy
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

if not find_spec("PIL"):
    raise unittest.SkipTest("Install Pillow for the closed-loop benchmark")

from robodatakit import bench_fit, bench_runs
from robodatakit.batch_store import digest
from robodatakit.bench_analysis import regression
from robodatakit.bench_plan import jobs_for, load_plan, validate
from robodatakit.mining_runs import read

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/benchmark.json"


class ManifestTests(unittest.TestCase):
    def test_reference_identities_and_pairing(self):
        for full, path, count in [(False, "benchmark.json", 50), (True, "benchmark-full.json", 150)]:
            plan = load_plan(EXAMPLE, all_seeds=full)
            reference = read(ROOT / "reference" / path)
            self.assertEqual(digest(plan), reference["manifest"])
            jobs = jobs_for(plan)
            self.assertEqual(len(jobs), count)
            for a, b in zip(jobs[::2], jobs[1::2]):
                self.assertEqual(a["policy"]["seed"], b["policy"]["seed"])
                self.assertEqual((a.pop("arm"), b.pop("arm")), ("baseline", "candidate"))
                a.pop("policy")
                b.pop("policy")
                self.assertEqual(a, b)

    def test_recorded_adapter_decisions_reconstruct_the_observations_and_outcomes(self):
        from examples.bench_smol import trial

        plan = load_plan(EXAMPLE)
        report = read(ROOT / "reference/bench-smolvla.json")
        self.assertEqual(report["manifest"], digest(plan))
        jobs = jobs_for(plan, splits=("development",), arms=("baseline",))
        cases = {job["id"]: job for job in jobs}

        class Recorded:
            def __init__(self, requests):
                self.report = report["policy"]
                self.requests = dict(requests)

            def reset(self):
                self.remaining = self.requests.copy()

            def predict(self, images, states, times, instruction):
                return self.remaining.pop(round(times[-1] * 15))

        self.assertEqual([r["case"] for r in report["trials"]], ["screen-1", "side-step"])
        for saved in report["trials"]:
            policy = Recorded(saved["proposals"])
            case = cases[saved["case"]]
            self.assertEqual(case["policy"]["corpus"], policy.report["corpus"])
            replay = trial(case, policy, plan["recovery_s"])
            self.assertFalse(policy.remaining)
            self.assertEqual(replay["score"], saved["score"])
            self.assertEqual(replay["inputs"], saved["inputs"])

    def test_reject_cross_partition_paths_even_when_mirrored_or_masked(self):
        plan = load_plan(EXAMPLE)
        dev = plan["cases"][0]
        for change in [
            dict(session=dev["session"]),
            dict(world=dict(dev["world"], side=-1, schedule="brief")),
        ]:
            plan = load_plan(EXAMPLE)
            plan["cases"][-1].update(change)
            with self.assertRaisesRegex(ValueError, "partitions"):
                validate(plan)
        plan = load_plan(EXAMPLE)
        plan["cases"][-1]["world"] = deepcopy(plan["cases"][2]["world"])
        plan["cases"][-1]["world"]["scene"].update(lateral=-0.7, outages=[[1, 2, "depth"]])
        with self.assertRaisesRegex(ValueError, "partitions"):
            validate(plan)

    def test_repeated_recording_cannot_cross_splits(self):
        plan = load_plan(EXAMPLE)
        gait = "timestamp,gx,gy,gz,nj1,nj2,head_joint\n" + "".join(
            f"{i / 50},0,0,-1,0,0,0\n" for i in range(40)
        )
        for i in [2, -1]:
            plan["cases"][i]["sensor"] = dict(gait_csv=gait, gait_phase_ticks=i)
        with self.assertRaisesRegex(ValueError, "partitions"):
            validate(plan)

    def test_unknown_options_duplicates_and_unmatched_seeds_fail_before_dispatch(self):
        bad = load_plan(EXAMPLE)
        for change in (
            dict(seeds=[29, 29]),
            dict(format="untested"),
            dict(recovery_s=True),
            dict(cases=[]),
            dict(extra=True),
            dict(cases=[*bad["cases"], bad["cases"][0]]),
        ):
            with self.assertRaises(ValueError):
                jobs_for(dict(bad, **change))
        bad["policies"]["candidate"]["models"].pop()
        with self.assertRaisesRegex(ValueError, "pair every"):
            jobs_for(bad)

    def test_pin_assets_and_require_unambiguous_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            location = Path(tmp) / "plan.json"
            data = read(EXAMPLE)
            location.write_text(json.dumps(data))
            (Path(tmp) / data["policies"]["file"]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_plan(location)
            data["policies"]["file"] = "../model.json"
            location.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "manifest directory"):
                load_plan(location)
            location.write_text('{"cases": [], "cases": []}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_plan(location)


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = load_plan(EXAMPLE)

    def test_interventions_and_review_are_separate_from_reserved_paths(self):
        self.plan["cases"] = [self.plan["cases"][i] for i in [0, 8, 9]]
        path = self.root / "study"
        summary = bench_runs.run(self.plan, path)
        self.assertEqual(summary["episodes"], 6)
        _, data, _ = bench_runs.audit(path, replay=True)
        development, validation, test = data["pairs"]
        self.assertEqual(development["difference"]["proposal"], 60)
        self.assertEqual(development["difference"]["pose"], 61)
        self.assertEqual(data["batch"]["events"][0]["alternative"], "wait")
        probes = {p["change"]: p["outcome"] for p in validation["interventions"]}
        self.assertEqual(probes["use_appearance"], "verified")
        self.assertEqual(probes["use_pursuit"], "wrong_person")
        self.assertEqual(test["interventions"], [])
        self.assertEqual(len(data["batch"]["events"]), 1)
        with self.assertRaisesRegex(ValueError, "isolated development"):
            bench_fit.fit(self.root, path, self.root / "fit", simulate_review=True)
        with self.assertRaises(FileExistsError):
            bench_runs.run(self.plan, path)
        for file in [
            "pairs.json",
            "summary.json",
            "batch.json",
            "index.json",
            "overlap.json",
            "plan.json",
        ]:
            target = path / file
            raw = target.read_bytes()
            target.write_text("[]")
            with self.subTest(file=file), self.assertRaises(ValueError):
                bench_runs.audit(path)
            target.write_bytes(raw)
        next((path / "traces").glob("*.gz")).write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "evidence"):
            bench_runs.audit(path)

    def test_idle_challenger_triggers_regression_on_a_real_episode(self):
        self.plan["cases"] = [self.plan["cases"][9]]
        reference = bench_runs.run(self.plan, self.root / "reference")
        regression(reference, reference)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            regression(reference, dict(reference, results=2 * reference["results"]))
        idle = self.plan["policies"]["candidate"]
        idle["models"] = [dict(mode="idle", seed=p["seed"]) for p in idle["models"]]
        current = bench_runs.run(self.plan, self.root / "idle")
        with self.assertRaisesRegex(ValueError, "regression on extended-test-1"):
            regression(current, reference)
        with self.assertRaisesRegex(ValueError, "protocol"):
            regression(dict(current, protocol="other"), reference)

    def test_exported_review_trains_only_on_development_and_selects_on_validation(self):
        self.plan["cases"] = [self.plan["cases"][i] for i in [0, 4, 9]]
        with ZipFile(ROOT / "reference/memory-activities.zip") as corpus:
            corpus.extractall(self.root / "data")
        path = self.root / "dev"
        bench_runs.run(self.plan, path, scope="development")
        batch = read(path / "batch.json")
        review = dict(
            format="robodatakit.mining.review/1",
            batch=batch["batch"],
            reviewer="Test fixture",
            origin="human",
            decisions=[
                dict(
                    id=batch["events"][0]["id"],
                    decision="replace",
                    label="wait",
                    reason="Inspect the return.",
                )
            ],
        )
        source = self.root / "review.json"
        source.write_text(json.dumps(review))

        def schedule(jobs, *args, **kwargs):
            self.assertEqual({(j["split"], j["id"]) for j in jobs}, {("validation", "extended-1")})
            self.assertEqual(len(jobs), 4)
            return bench_runs.schedule(jobs, *args, **kwargs)

        with patch.object(bench_fit, "schedule", schedule):
            record = bench_fit.fit(self.root / "data", path, self.root / "fit", review=source)
        self.assertEqual(record["origin"], "human")
        self.assertEqual(record["retained"], 1)
        result = load_plan(self.root / "fit/benchmark.json")
        self.assertEqual(record["manifest"], digest(result))
        self.assertEqual(result["cases"], self.plan["cases"])
        self.assertFalse((self.root / "fit/test").exists())
