"""Check the benchmark storage boundary independently of a running Ray service."""

from contextlib import nullcontext
from importlib.util import find_spec
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from robodatakit import bench_store, mining_store
from robodatakit.batch_store import digest

STORE = "s3://benchmark-fixture/session"


class SchedulingTests(unittest.TestCase):
    def test_score_keys_separate_the_two_engines_and_deadlines(self):
        key = digest({"scene": "crossing"})
        original = bench_store.score_key(key, 3)
        self.assertEqual(original, bench_store.score_key(key, 3.0))
        self.assertNotEqual(original, mining_store.score_key(key, 3))
        self.assertNotEqual(original, bench_store.score_key(key, 1))
        with patch.object(bench_store, "SCORE_REVISION", "next"):
            self.assertNotEqual(original, bench_store.score_key(key, 3))
        with patch.object(mining_store, "S3Store") as store:
            with self.assertRaises(ValueError):
                bench_store.read_trace(STORE, "unknown")
            with self.assertRaises(ValueError):
                bench_store.run_jobs([{}, {}], store=STORE)
            store.assert_not_called()

    def test_publish_only_a_complete_benchmark_in_submission_order(self):
        jobs = [dict(case=i) for i in range(2)]
        keys = [digest(job) for job in jobs]
        results = [
            dict(
                index=i,
                row=dict(key=k, score_key=bench_store.score_key(k, 2.0), score={"losses": i}),
                node=str(i),
                seconds=0.5,
                peak_mib=185,
                trace_hit=(i == 0),
                score_hit=False,
            )
            for i, k in enumerate(keys)
        ]
        with (
            patch.object(mining_store, "S3Store") as store,
            patch.object(mining_store, "_cluster", return_value=nullcontext(Mock())) as cluster,
            patch.object(mining_store, "_schedule", return_value=results[::-1]) as schedule,
        ):

            def evaluate():
                return bench_store.run_jobs(
                    jobs,
                    store=STORE,
                    address="auto",
                    workers=4,
                    recovery_s=2,
                    retries=1,
                    hourly_usd=2.0,
                    progress_timeout=90,
                )

            rows, stats = evaluate()
            cluster.assert_called_once_with("auto")
            self.assertEqual([r["key"] for r in rows], keys)
            self.assertEqual((stats["nodes_used"], stats["trace_hits"], stats["score_hits"]), (2, 1, 0))
            self.assertEqual(schedule.call_args.args[4:], (1, 4, 90))
            self.assertEqual(schedule.call_args.args[3]["simulation"].namespace, "benchmark")
            publication = store.return_value.put_once
            index = dict(revision=bench_store.SCORE_REVISION, recovery_s=2.0, rows=rows)
            publication.assert_called_once_with(f"benchmark/indexes/{digest(index)}.json", index)

            # A valid v2.9 score is invalid here, even for a matching simulation digest.
            results[0]["row"]["score_key"] = mining_store.score_key(keys[0], 2)
            with self.assertRaises(ValueError):
                evaluate()
            self.assertEqual(publication.call_count, 1)


@unittest.skipUnless(
    all(find_spec(module) for module in ("boto3", "moto", "PIL")), "Requires Moto and Pillow"
)
class BenchmarkReceipts(unittest.TestCase):
    def setUp(self):
        import boto3
        from moto import mock_aws
        from robodatakit.bench_plan import jobs_for, load_plan

        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(AWS_DEFAULT_REGION="us-east-1", AWS_EC2_METADATA_DISABLED="true")
        for scope in (
            patch.dict(os.environ, env, clear=True),
            patch.object(boto3, "DEFAULT_SESSION", None),
            mock_aws(),
        ):
            scope.start()
            self.addCleanup(scope.stop)
        self.remote = mining_store.S3Store(STORE)
        self.addCleanup(self.remote.client.close)
        self.remote.client.create_bucket(Bucket=self.remote.bucket)
        self.simulation = bench_store._benchmark()
        plan = load_plan(Path(__file__).resolve().parents[1] / "examples" / "benchmark.json")
        self.job = jobs_for(plan)[0]
        self.key = digest(self.job)

    def test_rescore_a_saved_episode_and_recover_from_a_corrupt_receipt(self):
        raw, artifact, hit = mining_store._trace(
            self.remote, self.key, self.job, simulation=self.simulation
        )
        self.assertFalse(hit)

        def evaluate(seconds):
            return mining_store._score(
                self.remote, self.key, raw, artifact, seconds, simulation=self.simulation
            )

        with patch("robodatakit.bench_engine.simulate", side_effect=AssertionError("duplicate run")):
            self.assertEqual(bench_store.read_trace(STORE, self.key), raw)
            with self.assertRaises(FileNotFoundError):
                self.remote.get_json(f"mining/traces/{self.key}.json")
            first, reused = evaluate(3)
            self.assertFalse(reused)
            self.assertEqual(evaluate(3), (first, True))
            revised, reused = evaluate(1)
            self.assertFalse(reused)
            self.assertGreater(first["recovered"], revised["recovered"])
            key = bench_store.score_key(self.key, 1)
            self.remote.put_json(f"benchmark/scores/{key}.json", {"broken": True})
            self.assertEqual(evaluate(1), (revised, False))
            self.assertEqual(evaluate(3), (first, True))

    def test_refuse_a_different_episode_before_publishing_its_receipt(self):
        other = digest(dict(self.job, id="another-episode"))
        with self.assertRaises(ValueError):
            mining_store._trace(self.remote, other, self.job, simulation=self.simulation)
        with self.assertRaises(FileNotFoundError):
            self.remote.get_json(f"benchmark/traces/{other}.json")
