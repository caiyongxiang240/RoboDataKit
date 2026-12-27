"""Verify offline capture with the real SDK and exercise hosted paths without sending data."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from robodatakit.experiment_wandb import WandbTracker


def _metadata(root):
    return dict(
        run_dir=root,
        run_id="e" * 32,
        experiment="grasp",
        name="first",
        version="1" * 64,
        stream_id="2" * 64,
        recipe="3" * 64,
        parent=None,
        params={"lr": 0.05, "seed": 7, "model": "act"},
    )


def _record(meta):
    record = {k: v for k, v in meta.items() if k != "run_dir"}
    record.update(checkpoint_sha256="4" * 64, weights_sha256="5" * 64)
    for name in ("latest.pt", "report.json", "experiment.json"):
        (meta["run_dir"] / name).write_text(json.dumps(record), encoding="utf-8")
    return record


def _offline(root):
    meta = _metadata(root)
    tracker = WandbTracker("offline")
    info = tracker.start(meta)
    try:
        tracker.log(1, dict(train_loss=0.75))
        tracker.log(2, dict(train_loss=0.5))
        info.update(tracker.complete(root, _record(meta), None))
        print(json.dumps(dict(info=info, config=tracker.run.config.as_dict())))
    finally:
        tracker.finish(True)


class TrackingSettings(unittest.TestCase):
    def test_registry_requires_an_explicit_online_run_and_a_short_name(self):
        with self.assertRaises(ValueError):
            WandbTracker("automatic")
        with self.assertRaisesRegex(ValueError, "online"):
            WandbTracker("offline", registry="model")
        for name in ("", "team/model", "wandb-registry-model", "model:alias"):
            with self.assertRaisesRegex(ValueError, "short"):
                WandbTracker("online", registry=name)


@unittest.skipUnless(find_spec("wandb"), "Requires Weights & Biases")
class WandbTracking(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.meta = _metadata(self.root)

    def test_offline_run_records_both_artifacts_and_history(self):
        # Isolate the SDK's service process from ambient account settings and user sessions.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from tests.test_experiment_wandb import _offline, Path; _offline(Path.cwd())",
            ],
            cwd=self.root,
            env={
                "HOME": str(self.root),
                "PATH": os.environ["PATH"],
                "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                "WANDB_MODE": "offline",
            },
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        data = json.loads(result.stdout)
        config, info = data["config"], data["info"]
        self.assertEqual((config["lr"], config["seed"]), (0.05, 7))
        self.assertEqual(config["stream_id"], self.meta["stream_id"])
        self.assertNotIn(str(self.root), result.stdout)
        self.assertEqual(info["artifact"], "robodatakit-act")
        self.assertEqual(info["run_id"], self.meta["run_id"])
        self.assertTrue(info["digest"])
        self.assertNotIn("version", info)
        report = json.loads((self.root / "wandb-input.json").read_text())
        self.assertEqual(report, {k: self.meta[k] for k in ("version", "stream_id")})
        (log,) = self.root.glob("wandb/offline-run-*/run-*.wandb")
        records = log.read_bytes()
        for field in (
            "train_loss",
            "wandb-input.json",
            "experiment.json",
            "latest.pt",
            "report.json",
            info["artifact"],
            info["alias"],
            info["dataset"],
        ):
            self.assertIn(field.encode(), records)
        self.assertNotIn(b"wandb-metadata.json", records)

    @patch("wandb.init")
    def test_online_link_uses_the_committed_artifact_and_records_both_versions(self, init):
        run = init.return_value
        run.id, run.offline = self.meta["run_id"], False
        run.use_artifact.return_value.version = "v3"
        run.log_artifact.return_value.version = "v8"
        run.link_artifact.return_value.version = "v2"
        tracker = WandbTracker("online", entity="robotics", registry="model")
        source = tracker.start(self.meta)
        self.assertEqual(source["dataset_version"], "v3")
        self.assertEqual(init.call_args.kwargs["entity"], "robotics")
        self.assertEqual(init.call_args.kwargs["mode"], "online")
        dataset = run.use_artifact.call_args.args[0]
        self.assertEqual(dataset.type, "dataset")
        self.assertEqual(set(dataset.manifest.entries), {"wandb-input.json"})
        tracker.log(3, {"train_loss": 0.3})
        run.log.assert_called_once_with({"train_loss": 0.3}, step=3, commit=True)
        result = tracker.complete(self.root, _record(self.meta), "lift")
        expected = "wandb-registry-model/lift"
        self.assertEqual(result["registry"], expected)
        self.assertEqual((result["version"], result["registry_version"]), ("v8", "v2"))
        artifact = run.log_artifact.call_args.args[0]
        self.assertEqual(artifact.type, "model")
        self.assertEqual(set(artifact.manifest.entries), {"experiment.json", "report.json", "latest.pt"})
        self.assertEqual(artifact.metadata["stream_id"], dataset.metadata["stream_id"])
        run.log_artifact.return_value.wait.assert_called_once_with()
        run.link_artifact.assert_called_once_with(
            artifact=run.log_artifact.return_value, target_path=expected, aliases=[result["alias"]]
        )
        tracker.finish(True)
        run.finish.assert_called_once_with(exit_code=0)

    @patch("wandb.init")
    def test_unsafe_payloads_cannot_be_linked_and_failed_runs_close_once(self, init):
        run = Mock(id=self.meta["run_id"], offline=False)
        init.return_value = run
        tracker = WandbTracker("online")
        tracker.start(self.meta)
        record = _record(self.meta)
        with self.assertRaisesRegex(ValueError, "run ID"):
            tracker.complete(self.root, dict(record, run_id="0" * 32), "lift")
        checkpoint = self.root / "latest.pt"
        checkpoint.unlink()
        checkpoint.symlink_to(self.root / "report.json")
        with self.assertRaisesRegex(ValueError, "regular"):
            tracker.complete(self.root, record, "lift")
        tracker.finish(False)
        tracker.finish(False)
        run.log_artifact.assert_not_called()
        run.link_artifact.assert_not_called()
        run.finish.assert_called_once_with(exit_code=1)

    @patch("wandb.init", side_effect=RuntimeError("SDK unavailable"))
    def test_cleanup_tolerates_a_failed_initialization(self, init):
        tracker = WandbTracker("offline")
        with self.assertRaisesRegex(RuntimeError, "SDK unavailable"):
            tracker.start(self.meta)
        tracker.finish(False)
        init.assert_called_once()
