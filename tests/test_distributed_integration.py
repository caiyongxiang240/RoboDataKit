"""Exercise Ray workers against a private, ephemeral S3 endpoint."""

from contextlib import closing
from importlib.util import find_spec
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from examples.make_batch_demo import make_batch_demo
from robodatakit import batch, batch_store


REQUIRES = ("ray", "boto3", "moto", "flask_cors", "h5py", "av", "PIL", "pandas")


@unittest.skipUnless(
    all(find_spec(x) for x in REQUIRES), "Requires Ray, Moto server and conversion extras"
)
class DistributedConversion(unittest.TestCase):
    def setUp(self):
        import boto3
        from moto.server import ThreadedMotoServer

        server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
        server.start()
        self.addCleanup(server.stop)
        host, port = server.get_host_and_port()
        endpoint = f"http://{host}:{port}"
        # Start both the driver and its workers with the same isolated AWS configuration.
        env = {k: v for k, v in os.environ.items() if not k.startswith("AWS_")}
        env.update(
            AWS_ACCESS_KEY_ID="testing",
            AWS_SECRET_ACCESS_KEY="testing",
            AWS_DEFAULT_REGION="us-east-1",
            AWS_CONFIG_FILE=os.devnull,
            AWS_SHARED_CREDENTIALS_FILE=os.devnull,
            AWS_EC2_METADATA_DISABLED="true",
            AWS_ENDPOINT_URL_S3=endpoint,
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
            RAY_USAGE_STATS_ENABLED="0",
        )
        for scope in (
            patch.dict(os.environ, env, clear=True),
            patch.object(boto3, "DEFAULT_SESSION", None),
            patch.object(logging.getLogger("werkzeug"), "disabled", True),
        ):
            scope.start()
            self.addCleanup(scope.stop)
        import ray

        if ray.is_initialized():
            self.skipTest("Run in a fresh process to isolate the Ray cluster")
        bucket = f"robot-fixtures-{uuid4().hex}"
        with closing(boto3.client("s3", endpoint_url=endpoint)) as client:
            client.create_bucket(Bucket=bucket)
        self.store = f"s3://{bucket}/conversion"
        self.addCleanup(ray.shutdown)
        ray.init(address="local", num_cpus=2, include_dashboard=False, log_to_driver=False)

    def test_ray_replays_the_shard_after_a_worker_exits(self):
        from robodatakit import distributed

        def stop_after_first_receipt(index, items, **params):
            # This runs only inside a disposable Ray worker. The first attempt loses its return value.
            from robodatakit import distributed as execution

            if not params["verify"]:
                remote = execution.S3Store(params["store"])
                key = execution._key(items[0], params["recipe"])
                try:
                    remote.get_json(f"cache/{key}.json")
                except FileNotFoundError:
                    completed = execution._worker(index, items[:1], **params)
                    if completed[0]["record"] is None or os.getpid() == driver_pid:
                        raise RuntimeError("expected a verified result in a separate worker")
                    os._exit(10)
            return execution._worker(index, items, **params)

        driver_pid = os.getpid()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_batch_demo(root / "input", count=4, frames=6)
            expected = batch.run_batch(plan, root / "local")["version"]
            snapshot = distributed.stage_plan(plan, self.store + "/loss")
            with patch.object(distributed, "_worker", stop_after_first_receipt):
                report = distributed.run_distributed(
                    snapshot, self.store + "/loss", shard_size=4, task_retries=1, progress_timeout=120
                )
            self.assertEqual([job["cache_hit"] for job in report["jobs"]], [True, False, False, False])
            self.assertEqual(report["version"], expected)
            self.assertEqual(distributed.verify_version(self.store + "/loss")["version"], expected)

    def test_restart_replacement_and_pinned_export(self):
        from robodatakit.distributed import fetch_version, run_distributed, stage_plan, verify_version
        from robodatakit.s3_store import S3Store

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = make_batch_demo(root / "input", count=3, frames=6)
            baseline = batch.run_batch(plan, root / "local")["version"]
            snapshot = stage_plan(plan, self.store)
            # A remote node cannot open the driver's original files.
            offline = plan.parent.rename(root / "offline")
            partial = run_distributed(snapshot, self.store, shard_size=2, max_shards=1)
            self.assertEqual((partial["status"], partial["version"]), ("paused", None))
            with self.assertRaises(FileNotFoundError):
                S3Store(self.store).get_json("CURRENT")

            resumed = run_distributed(snapshot, self.store, shard_size=1, max_in_flight=2)
            self.assertEqual((resumed["status"], resumed["version"]), ("published", baseline))
            self.assertEqual(resumed["metrics"]["cache_hits"], 2)
            self.assertEqual(resumed["metrics"]["frames"], 18)
            self.assertTrue(all(job["node_id"] for job in resumed["jobs"]))

            # A valid receipt cannot hide a damaged payload, and a malformed receipt is replaceable.
            remote = S3Store(self.store)
            first, second = (job["record"] for job in resumed["jobs"][:2])
            for key in ("blobs/" + first["artifact"]["sha256"], "cache/" + second["key"] + ".json"):
                remote.client.put_object(
                    Bucket=remote.bucket, Key=remote.prefix + "/" + key, Body=b"bad"
                )
            with self.assertRaises(ValueError):
                verify_version(self.store)
            repaired = run_distributed(snapshot, self.store, progress_timeout=120)
            self.assertEqual(repaired["version"], baseline)
            self.assertEqual([j["cache_hit"] for j in repaired["jobs"]], [False, False, True])

            offline.rename(plan.parent)
            mapping = plan.parent / "arm-000001.json"
            fields = json.loads(mapping.read_text(encoding="utf-8"))
            fields["task"] = "Move to the revised target"
            mapping.write_text(json.dumps(fields), encoding="utf-8")
            updated = run_distributed(stage_plan(plan, self.store), self.store)
            self.assertEqual(updated["status"], "published")
            self.assertEqual([j["cache_hit"] for j in updated["jobs"]], [True, False, True])
            self.assertNotEqual(updated["version"], baseline)

            del fields["action"]
            mapping.write_text(json.dumps(fields), encoding="utf-8")
            failed = run_distributed(stage_plan(plan, self.store), self.store, retries=2)
            self.assertEqual((failed["status"], failed["version"]), ("failed", None))
            self.assertEqual(failed["metrics"]["failed"], 1)
            self.assertEqual(failed["jobs"][1]["attempts"], 1)
            self.assertEqual(verify_version(self.store)["version"], updated["version"])

            restored = root / "restored"
            self.assertEqual(fetch_version(self.store, restored, version=baseline), baseline)
            self.assertEqual(
                batch_store.load_version(restored, verify=True),
                batch_store.load_version(root / "local", verify=True),
            )
