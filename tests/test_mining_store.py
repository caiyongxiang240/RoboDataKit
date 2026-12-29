"""Check simulation publication, score invalidation and recovery on a local S3 emulator."""

from contextlib import nullcontext
from importlib.util import find_spec
import os
import unittest
from unittest.mock import Mock, patch

from robodatakit import mining_store as store
from robodatakit.batch_store import digest

URI = "s3://mining-fixture/session"


def completed(index, job):
    key = digest(job)
    return dict(
        index=index,
        row=dict(key=key, score_key=store.score_key(key, 3.0), score={}),
        node="worker",
        trace_hit=True,
        score_hit=False,
        seconds=1.0,
        peak_mib=180.0,
    )


class Jobs(unittest.TestCase):
    def test_validate_inputs_before_connecting(self):
        with patch.object(store, "S3Store") as remote:
            for jobs, kwargs in [
                ([], {}),
                ([{}, {}], {}),
                ([[]], {}),
                ([{}], dict(workers=True)),
                ([{}], dict(retries=-1)),
                ([{}], dict(recovery_s=0)),
                ([{}], dict(hourly_usd=-1)),
                ([{}], dict(hourly_usd=float("nan"))),
                ([{}], dict(progress_timeout=float("inf"))),
            ]:
                with self.subTest(jobs=jobs, kwargs=kwargs), self.assertRaises(ValueError):
                    store.run_jobs(jobs, store=URI, **kwargs)
            with self.assertRaises(ValueError):
                store.read_trace(URI, "../outside")
            remote.assert_not_called()

    def test_score_revision_and_recovery_deadline_change_only_the_score_key(self):
        key = digest({"scene": "crossing"})
        score = store.score_key(key, 3)
        self.assertEqual(score, store.score_key(key, 3.0))
        self.assertNotEqual(score, store.score_key(key, 1.0))
        with patch.object(store, "SCORE_REVISION", "revision-2"):
            self.assertNotEqual(score, store.score_key(key, 3.0))

    def test_incomplete_duplicate_and_substituted_scores_cannot_publish_an_index(self):
        jobs = [dict(id=i) for i in range(2)]
        a, b = [completed(i, job) for i, job in enumerate(jobs)]
        with (
            patch.object(store, "S3Store") as remote,
            patch.object(store, "_cluster", return_value=nullcontext(Mock())),
            patch.object(store, "_schedule") as schedule,
        ):
            for results in (
                [a],
                [a, a],
                [a, completed(1, {"id": 4})],
                [a, dict(b, row=dict(b["row"], score_key="wrong"))],
            ):
                schedule.return_value = results
                with self.assertRaises(ValueError):
                    store.run_jobs(jobs, store=URI)
            remote.return_value.put_once.assert_not_called()

    def test_submission_order_and_cost_are_independent_of_completion_order(self):
        jobs = [dict(id=i) for i in range(2)]
        results = [completed(i, job) for i, job in enumerate(jobs)]
        with (
            patch.object(store, "S3Store") as remote,
            patch.object(store, "_cluster", return_value=nullcontext(Mock())),
            patch.object(store, "_schedule", return_value=results[::-1]),
            patch.object(store, "perf_counter", side_effect=[0, 3.6]),
        ):
            rows, metrics = store.run_jobs(jobs, store=URI, hourly_usd=4.0)
            self.assertEqual(rows, [item["row"] for item in results])
            self.assertEqual(metrics["trace_hits"], 2)
            self.assertEqual(metrics["score_hits"], 0)
            self.assertAlmostEqual(metrics["cost_per_1000_usd"], 2.0)
            path, manifest = remote.return_value.put_once.call_args.args
            self.assertEqual(path, f"mining/indexes/{digest(manifest)}.json")
            self.assertEqual(metrics["manifest"], digest(manifest))
            self.assertEqual(manifest["rows"], rows)


@unittest.skipUnless(
    all(find_spec(name) for name in ("boto3", "moto", "PIL")), "Requires Moto and Pillow"
)
class Receipts(unittest.TestCase):
    def setUp(self):
        import boto3
        from moto import mock_aws
        from robodatakit.memory_replay import Rule
        from robodatakit.mining_scene import jobs_for

        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(AWS_DEFAULT_REGION="us-east-1", AWS_EC2_METADATA_DISABLED="true")
        for scope in (
            patch.dict(os.environ, env, clear=True),
            patch.object(boto3, "DEFAULT_SESSION", None),
            mock_aws(),
        ):
            scope.start()
            self.addCleanup(scope.stop)
        self.remote = store.S3Store(URI)
        self.addCleanup(self.remote.client.close)
        self.remote.client.create_bucket(Bucket=self.remote.bucket)
        self.job = jobs_for(Rule(), "development")[0]
        self.key = digest(self.job)

    def test_replay_after_publication_and_score_only_rescoring(self):
        raw, artifact, hit = store._trace(self.remote, self.key, self.job)
        self.assertFalse(hit)
        with patch("robodatakit.mining_scene.simulate", side_effect=AssertionError("unnecessary run")):
            self.assertEqual(store.read_trace(URI, self.key), raw)
            initial, reused = store._score(self.remote, self.key, raw, artifact, 3.0)
            self.assertFalse(reused)
            self.assertEqual(store._score(self.remote, self.key, raw, artifact, 3.0), (initial, True))
            changed, reused = store._score(self.remote, self.key, raw, artifact, 1.0)
            self.assertFalse(reused)
            self.assertGreater(initial["recovered"], changed["recovered"])
            self.remote.put_json(f"mining/scores/{store.score_key(self.key, 3.0)}.json", {"broken": 1})
            self.assertEqual(store._score(self.remote, self.key, raw, artifact, 3.0), (initial, False))

    def test_damage_requires_a_verified_replacement(self):
        raw, artifact, _ = store._trace(self.remote, self.key, self.job)
        for path in ("blobs/" + artifact["sha256"], f"mining/traces/{self.key}.json"):
            self.remote.put_json(path, "broken")
            with self.assertRaises(ValueError):
                store.read_trace(URI, self.key)
            self.assertEqual(store._trace(self.remote, self.key, self.job), (raw, artifact, False))
            self.assertEqual(store.read_trace(URI, self.key), raw)

    def test_another_run_cannot_replace_the_expected_trace(self):
        job = dict(self.job, scene="brief")
        _, artifact, _ = store._trace(self.remote, digest(job), job)
        path = f"mining/traces/{self.key}.json"
        store._publish(self.remote, path, dict(key=self.key, artifact=artifact), None)
        with self.assertRaisesRegex(ValueError, "damaged"):
            store.read_trace(URI, self.key)
