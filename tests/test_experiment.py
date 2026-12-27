"""Verify experiment identity, failure handling and replay with independent CPU ranks."""

from datetime import timedelta
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from examples.make_batch_demo import make_batch_demo
from robodatakit.batch import run_batch
from robodatakit.batch_store import atomic_json
from robodatakit.experiment import tracking_options
from robodatakit.experiment_record import (
    file_sha256,
    load_experiment,
    reproduce_experiment,
    weights_sha256,
)
from robodatakit.stream_pack import pack_stream

if find_spec("torch"):
    import torch
    from torch import distributed as dist
    from robodatakit.stream_train import train_stream


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def _distributed(rank, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        folder = root / "two"
        service = Mock()
        service.start.return_value = {}
        service.complete.return_value = {}
        with patch("robodatakit.experiment._trackers", return_value=[("mock", service)]):
            train_stream(
                root / "stream",
                folder,
                device="cpu",
                batch_size=2,
                epochs=2,
                tracking=dict(experiment="two-process"),
            )
            if rank == 0:
                service.start.assert_called_once()
                service.complete.assert_called_once()
                service.finish.assert_called_once_with(True)
                if [c.args[0] for c in service.log.call_args_list] != [1, 2]:
                    raise AssertionError("expected one event per global epoch")
            else:
                service.start.assert_not_called()
        result = reproduce_experiment(folder, root / "stream", root / "two-replay")
        if rank == 0 and not result["matched"]:
            raise AssertionError(result)
    finally:
        dist.destroy_process_group()


class ExperimentOptions(unittest.TestCase):
    def test_tracking_and_cloud_access_require_explicit_choices(self):
        self.assertIsNone(tracking_options())
        for options in (
            dict(mlflow="unexpected"),
            dict(experiment="../test"),
            dict(experiment="reach", name=""),
            dict(experiment="test", mlflow="https://remote"),
            dict(experiment="test", model_name="Reach"),
            dict(experiment="test", wandb="offline", registry="model"),
            dict(experiment="test", wandb="implicit"),
        ):
            with self.assertRaises(ValueError):
                tracking_options(**options)


@unittest.skipUnless(
    all(find_spec(k) for k in ("torch", "webdataset", "av", "h5py", "PIL", "pandas")),
    "Requires stream training and conversion extras",
)
class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.root = Path(tmp.name)
        plan = make_batch_demo(cls.root / "input", count=2, frames=5)
        run_batch(plan, cls.root / "store")
        cls.stream = cls.root / "stream"
        pack_stream(cls.root / "store", cls.stream, shard_size=4)
        cls.other = cls.root / "other"
        pack_stream(cls.root / "store", cls.other, shard_size=3)

    def train(self, label, **kwargs):
        folder = self.root / label
        train_stream(
            self.stream,
            folder,
            device="cpu",
            batch_size=3,
            tracking=dict(experiment="reach", name=label),
            **kwargs,
        )
        return folder

    def test_fresh_execution_reproduces_all_evidence_without_remote_logging(self):
        run = self.train("first", epochs=2, seed=8, model="act")
        original = load_experiment(run)
        with patch("robodatakit.experiment._trackers", return_value=[]) as trackers:
            result = reproduce_experiment(run, self.stream, self.root / "repeat")
        self.assertTrue(result["matched"])
        self.assertEqual(result["max_loss_difference"], 0)
        self.assertIsNone(trackers.call_args.args[0]["wandb"])
        self.assertIsNone(trackers.call_args.args[0]["mlflow"])
        second = load_experiment(self.root / "repeat")
        self.assertNotEqual(original["run_id"], second["run_id"])
        self.assertEqual(original["recipe"], second["recipe"])
        self.assertEqual(len(original["history"][0]["order_sha256"]), 1)
        self.assertNotIn(str(self.root), json.dumps(original))
        other = load_experiment(self.train("changed", seed=8, epochs=2, model="act", lr=0.002))
        self.assertNotEqual(original["recipe"], other["recipe"])
        self.assertEqual(original["history"][0]["order_sha256"], other["history"][0]["order_sha256"])

    def test_weights_do_not_depend_on_mapping_order_but_include_names_and_shapes(self):
        a = torch.tensor([1.0, 2.0])
        b = torch.tensor([3.0])
        expected = weights_sha256(dict(a=a, b=b))
        self.assertEqual(expected, weights_sha256(dict(b=b, a=a.clone())))
        for state in (dict(a=a[None], b=b), dict(x=a, b=b), dict(a=a.double(), b=b), dict(a=a, b=b + 1)):
            self.assertNotEqual(expected, weights_sha256(state))

    def test_replay_validates_starting_checkpoint_and_stream_before_training(self):
        prior = self.train("prior") / "latest.pt"
        continuing = self.train("child", resume=prior, epochs=2)
        self.assertEqual(load_experiment(continuing)["parent"], file_sha256(prior))
        dest = self.root / "copied"
        for resume in (None, continuing / "latest.pt"):
            with self.assertRaisesRegex(ValueError, "parent"):
                reproduce_experiment(continuing, self.stream, dest, resume=resume)
        with self.assertRaisesRegex(ValueError, "manifest"):
            reproduce_experiment(continuing, self.other, dest, resume=prior)
        with patch("robodatakit.experiment_record._code", return_value="c" * 64):
            with self.assertRaisesRegex(ValueError, "source"):
                reproduce_experiment(continuing, self.stream, dest, resume=prior)
        self.assertFalse(dest.exists())
        self.assertTrue(reproduce_experiment(continuing, self.stream, dest, resume=prior)["matched"])

    def test_corrupt_record_report_or_checkpoint_prevents_comparison(self):
        run = self.train("damaged")
        for name in ("latest.pt", "report.json", "experiment.json"):
            path = run / name
            data = path.read_bytes()
            if name.endswith(".pt"):
                path.write_bytes(data + b"changed")
            else:
                atomic_json(path, dict(read(path), stream_id="f" * 64))
            with self.assertRaises(ValueError):
                load_experiment(run)
            path.write_bytes(data)
        load_experiment(run)

    def test_environment_mismatch_is_visible_even_when_weights_match(self):
        run = self.train("drift")
        source = load_experiment(run)
        environment = dict(source["environment"], machine="other")
        with patch("robodatakit.experiment_record._environment", return_value=environment):
            result = reproduce_experiment(run, self.stream, self.root / "different")
        self.assertFalse(result["matched"])
        self.assertFalse(result["checks"]["recipe"])
        self.assertTrue(result["checks"]["weights"])

    def test_resume_emits_only_new_epochs_and_retains_history(self):
        start = self.train("initial") / "latest.pt"
        service = Mock()
        service.start.return_value = {"run_id": "external"}
        service.complete.return_value = {}
        with patch("robodatakit.experiment._trackers", return_value=[("mock", service)]):
            folder = self.train("continued", resume=start, epochs=3)
        self.assertEqual([c.args[0] for c in service.log.call_args_list], [2, 3])
        self.assertEqual(len(load_experiment(folder)["history"]), 3)
        self.assertEqual(read(folder / "tracking.json")["status"], "finished")
        service.finish.assert_called_once_with(True)

    def test_delivery_failure_retains_checkpoint_and_terminates_open_runs(self):
        for method in ("start", "log", "complete"):
            tracker = Mock()
            tracker.start.return_value = {}
            getattr(tracker, method).side_effect = Exception("sensitive service error")
            with patch("robodatakit.experiment._trackers", return_value=[("mock", tracker)]):
                with self.assertRaisesRegex(RuntimeError, "mock tracking failed"):
                    self.train(method)
            tracker.finish.assert_called_once_with(False)
            self.assertEqual(read(self.root / method / "tracking.json")["status"], "failed")
            self.assertEqual((self.root / method / "latest.pt").exists(), method != "start")

    def test_order_fingerprint_detects_different_batch_boundaries(self):
        run = self.train("groups", shuffle=0)
        expected = load_experiment(run)["history"][0]
        train_stream(
            self.stream,
            self.root / "small",
            device="cpu",
            batch_size=2,
            shuffle=0,
            tracking=dict(experiment="reach"),
        )
        actual = load_experiment(self.root / "small")["history"][0]
        self.assertEqual(expected["samples"], actual["samples"])
        self.assertNotEqual(expected["order_sha256"], actual["order_sha256"])

    @unittest.skipUnless(find_spec("torch") and dist.is_gloo_available(), "Requires Gloo")
    def test_rank_zero_records_one_run_and_replays_uneven_shards(self):
        torch.multiprocessing.spawn(_distributed, args=(self.root,), nprocs=2)
        record = load_experiment(self.root / "two")
        self.assertEqual(record["params"]["world_size"], 2)
        self.assertEqual(len(record["history"][0]["order_sha256"]), 2)
        with self.assertRaisesRegex(ValueError, "number"):
            reproduce_experiment(self.root / "two", self.stream, self.root / "wrong-ranks")
