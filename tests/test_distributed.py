"""Test Ray backpressure, retry boundaries and the S3 publication barrier."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from robodatakit import batch_store as local, distributed as dist


class Scheduling(unittest.TestCase):
    def test_invalid_limits_do_not_contact_storage(self):
        with patch.object(dist, "S3Store") as client:
            for options in (
                dict(max_in_flight=0),
                dict(shard_size=True),
                dict(max_shards=-1),
                dict(retries=21),
                dict(task_retries=-1),
                dict(backoff=float("nan")),
                dict(progress_timeout=float("inf")),
            ):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    dist.run_distributed("x", "s3://sample/store", **options)
            client.assert_not_called()

    def test_refill_on_completion_and_cancel_pending_work_on_error(self):
        ray = Mock()
        task = Mock()
        task.remote.side_effect = lambda index, rows: (index, rows)
        sizes = []

        def last(refs, num_returns, timeout):
            self.assertEqual(num_returns, 1)
            sizes.append(len(refs))
            return [refs[-1]], refs[:-1]

        ray.wait.side_effect = last
        ray.get.side_effect = lambda ref: ref[1]
        result = list(dist._schedule(ray, task, list(range(7)), {}, 2, 2))
        self.assertEqual(sizes, [2, 2, 2, 1])
        self.assertEqual(result, [2, 3, 4, 5, 6, 0, 1])
        ray.get.side_effect = RuntimeError("worker loss exhausted the task budget")
        with self.assertRaises(RuntimeError):
            list(dist._schedule(ray, task, list(range(7)), {}, 2, 2))
        ray.cancel.assert_called_once_with((0, [0, 1]), force=False)

    def test_no_capacity_cancels_outstanding_tasks(self):
        ray, task = Mock(), Mock()
        ray.wait.side_effect = lambda refs, **kwargs: ([], refs)
        with self.assertRaisesRegex(TimeoutError, "Resume"):
            list(dist._schedule(ray, task, [1, 2], {}, 1, 1, 10))
        ray.wait.assert_called_once_with([task.remote.return_value], num_returns=1, timeout=10)
        ray.cancel.assert_called_once_with(task.remote.return_value, force=False)

    def test_temporary_failure_and_retry_exhaustion(self):
        with patch.object(dist, "sleep") as pause:
            action = Mock(side_effect=[TimeoutError(), ConnectionError(), ({"id": "a"}, True)])
            result, history, count = dist._attempt(action, 2, 0.25)
            self.assertEqual(result, ({"id": "a"}, True))
            self.assertEqual((len(history), count), (2, 3))
            self.assertEqual(pause.call_args_list, [call(0.25), call(0.5)])
            result, history, count = dist._attempt(Mock(side_effect=TimeoutError()), 2, 20)
            self.assertEqual((result, count), ((None, False), 3))
            self.assertEqual([e["delay_s"] for e in history], [20, 30, 0])
            for exc in (FileNotFoundError(), ValueError("invalid mapping")):
                self.assertEqual(dist._attempt(Mock(side_effect=exc), 3, 1)[2], 1)


class SnapshotIntegrity(unittest.TestCase):
    def test_reject_remote_traversal_and_inconsistent_snapshot(self):
        remote = Mock()
        row = dict(id="a", source="../outside")
        data = dict(format=dist.SNAPSHOT, plan=dict(to="hdf5", recordings=[row]), inputs=[])
        remote.get_json.return_value = data
        with self.assertRaisesRegex(ValueError, "manifest"):
            dist._read_snapshot(remote, "0" * 64)
        with self.assertRaisesRegex(ValueError, "relative paths"):
            dist._read_snapshot(remote, local.digest(data))
        row.update(source="clip")
        with self.assertRaisesRegex(ValueError, "length"):
            dist._read_snapshot(remote, local.digest(data))
        remote.download.assert_not_called()

    def test_mutated_input_prevents_snapshot_publication(self):
        with TemporaryDirectory() as tmp, patch.object(dist, "S3Store") as connection:
            remote = connection.return_value
            root = Path(tmp)
            data = root / "source"
            data.write_bytes(b"original")
            plan = root / "plan.json"
            local.atomic_json(plan, dict(to="lerobot", recordings=[dict(id="a", source="source")]))
            remote.verify.side_effect = lambda expected: data.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "changed while staging"):
                dist.stage_plan(plan, "s3://sample/input")
            remote.put_once.assert_not_called()

    def test_reuse_rechecks_metadata_and_artifact(self):
        remote = Mock()
        row = dict(id="a", source="a.h5")
        inputs = dict(source={"sha256": "a" * 64, "bytes": 4})
        key = "b" * 64
        record = dict(row, inputs=inputs, key=key, episodes=1, frames=3, images=6, artifact={})
        item = dict(entry=row, inputs=inputs)
        for value in (dict(record, id="b"), dict(record, frames=-1), dict(record, inputs={})):
            remote.read_json.return_value = (dict(value=value, digest=local.digest(value)), "etag")
            self.assertIsNone(dist._cached(remote, key, item)[0])
        remote.verify.assert_not_called()
        remote.read_json.return_value = (dict(value=record, digest=local.digest(record)), "etag")
        remote.verify.side_effect = [FileNotFoundError(), ValueError("damage"), TimeoutError(), None]
        self.assertIsNone(dist._cached(remote, key, item)[0])
        self.assertIsNone(dist._cached(remote, key, item)[0])
        with self.assertRaises(TimeoutError):
            dist._cached(remote, key, item)[0]
        self.assertEqual(dist._cached(remote, key, item)[0], record)

    def test_failed_final_read_cannot_publish(self):
        ray = Mock()
        item = dict(entry={"id": "a"}, inputs={})
        key = dist._key(item, local.recipe({}))
        job = dict(
            id="a",
            record=dict(id="a", inputs={}, key=key, artifact={}, episodes=1, frames=2, images=0),
            shard=0,
            attempts=1,
            errors=[],
            cache_hit=False,
            node_id="node",
            seconds=0.1,
        )
        failed = dict(job, record=None, errors=[{"message": "corrupted in storage"}])
        with (
            patch.object(dist, "_cluster", return_value=nullcontext(ray)),
            patch.object(dist, "S3Store") as connection,
            patch.object(dist, "_read_snapshot", return_value=({}, [item])),
            patch.object(dist, "_schedule", side_effect=[[job], [failed]]),
        ):
            remote = connection.return_value
            remote.read_json.return_value = ("d" * 64, "original")
            report = dist.run_distributed("snapshot", "s3://sample/store", task_retries=3)
            ray.remote.assert_called_once_with(
                num_cpus=1, scheduling_strategy="SPREAD", max_retries=3, retry_exceptions=False
            )
            self.assertEqual(report["status"], "failed")
            self.assertIsNone(report["version"])
            remote.put_once.assert_not_called()
            remote.compare_and_set.assert_not_called()

    def test_report_failure_does_not_retract_publication(self):
        remote = Mock()
        remote.put_json.side_effect = TimeoutError("diagnostic upload")
        report = dict(run="job", version="a" * 64, status="published")
        dist._save_report(remote, report)
        self.assertIn("warning", report)
        self.assertEqual(report["status"], "published")
        self.assertEqual(report["version"], "a" * 64)

    def test_failed_fetch_leaves_no_destination(self):
        artifact = {"sha256": "c" * 64, "bytes": 7}
        data = dict(
            format=local.VERSION,
            recipe=dict(options=dict(to="hdf5")),
            recordings=[dict(artifact=artifact)],
        )
        with TemporaryDirectory() as tmp, patch.object(dist, "S3Store") as connection:
            remote = connection.return_value
            remote.get_json.return_value = data
            remote.download.side_effect = ValueError("corrupt")
            output = Path(tmp) / "restore"
            with self.assertRaisesRegex(ValueError, "corrupt"):
                dist.fetch_version("s3://sample/store", output, local.digest(data))
            self.assertEqual(list(Path(tmp).iterdir()), [])
