"""Exercise real SQLite tracking, two registered model versions and raw-input inference."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from examples.make_batch_demo import make_batch_demo
from robodatakit.batch import run_batch
from robodatakit.experiment_mlflow import MLflowTracker
from robodatakit.experiment_record import file_sha256, load_experiment
from robodatakit.stream_pack import pack_stream

REQUIRES = ("mlflow", "torch", "webdataset", "h5py", "pandas", "av", "PIL")


@unittest.skipUnless(all(find_spec(name) for name in REQUIRES), "Requires MLflow and streaming extras")
class MLflowExperiments(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "tracking store"
        env = patch.dict(os.environ, MLFLOW_DISABLE_TELEMETRY="true", MLFLOW_DISABLE_AGENT_HINT="1")
        env.start()
        self.addCleanup(env.stop)

    def test_register_and_load_state_and_visual_policies(self):
        import mlflow
        import torch
        from robodatakit.stream_train import StreamPolicy, train_stream

        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        initial_uris = mlflow.get_tracking_uri(), mlflow.get_registry_uri()
        store = self.root / "store"
        run_batch(make_batch_demo(self.root / "input", count=1, frames=4), store)
        for index, images in enumerate((False, True), 1):
            stream = self.root / f"train-{index}"
            folder = self.root / f"run-{index}"
            pack_stream(store, stream, images=images)
            options = dict(
                experiment="reach", name=f"trial-{index}", mlflow=str(self.folder), model_name="Reach"
            )
            report = train_stream(stream, folder, device="cpu", epochs=2, seed=index, tracking=options)
            checkpoint = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
            record = load_experiment(folder)
            status = json.loads((folder / "tracking.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "finished")
            receipt = status["backends"]["mlflow"]
            self.assertEqual((receipt["registered_model"], receipt["version"]), ("Reach", str(index)))
            backend_id = receipt["run_id"]
            uri = f"sqlite:///{self.folder / 'mlflow.db'}"
            client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
            run = client.get_run(backend_id)
            self.assertEqual(run.info.status, "FINISHED")
            self.assertEqual(run.data.params["seed"], str(index))
            self.assertEqual(run.data.tags["robodatakit.run_id"], record["run_id"])
            dataset = run.inputs.dataset_inputs[0].dataset
            self.assertEqual(json.loads(dataset.source)["tags"]["stream_id"], record["stream_id"])
            values = client.get_metric_history(backend_id, "loss")
            self.assertEqual(
                sorted((p.step, p.value) for p in values),
                [(r["epoch"], r["loss"]) for r in report["history"]],
            )
            paths = {a.path for a in client.list_artifacts(backend_id)}
            self.assertEqual(paths, {"latest.pt", "report.json", "experiment.json", "policy"})
            entry = client.get_model_version("Reach", index)
            self.assertEqual(entry.run_id, backend_id)
            self.assertEqual(entry.status, "READY")
            for key in ("stream_id", "version", "recipe", "weights_sha256", "checkpoint_sha256"):
                self.assertEqual(entry.tags["robodatakit." + key], record[key])

            # Loading from the registered source proves the policy survives loss of the trainer files.
            (folder / "latest.pt").unlink()
            model = mlflow.pyfunc.load_model(client.get_model_version_download_uri("Reach", index))
            schema = report["schema"]
            self.assertEqual(model.metadata.metadata["schema"], schema)
            native = StreamPolicy(schema, "mlp").eval()
            native.load_state_dict(checkpoint["model"])
            state = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2) / 10
            rgb = torch.full((2, *schema["rgb_shape"]), 77, dtype=torch.uint8) if images else None
            stats = {k: torch.tensor(v, dtype=torch.float32) for k, v in report["stats"].items()}
            with torch.inference_mode():
                pred = native.predict((state - stats["q_mean"]) / stats["q_std"], rgb)
                expected = pred * stats["u_std"] + stats["u_mean"]
            inputs = {"state": state.numpy()}
            if images:
                inputs["rgb"] = rgb.numpy()
            np.testing.assert_allclose(model.predict(inputs), expected.numpy(), rtol=1e-6, atol=1e-6)
        self.assertEqual(initial_uris, (mlflow.get_tracking_uri(), mlflow.get_registry_uri()))

    def test_failed_run_and_tracking_without_registration(self):
        tracker = MLflowTracker(self.folder)
        meta = dict(
            run_id="1" * 32,
            experiment="trial",
            name="retry",
            version="0" * 64,
            stream_id="e" * 64,
            recipe="a" * 64,
            parent="b" * 64,
            params={"seed": 0},
        )
        failed = tracker.start(meta)
        tracker.finish(False)
        self.assertEqual(tracker.client.get_run(failed["run_id"]).info.status, "FAILED")
        resumed = tracker.start(dict(meta, run_id="2" * 32))
        for name in ("experiment.json", "report.json", "latest.pt"):
            (self.root / name).write_bytes(b"fixture")
        record = dict(
            meta,
            run_id="2" * 32,
            weights_sha256="c" * 64,
            checkpoint_sha256=file_sha256(self.root / "latest.pt"),
        )
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            tracker.complete(self.root, dict(record, checkpoint_sha256="d" * 64), None)
        self.assertEqual(tracker.complete(self.root, record, None), {})
        tracker.finish(True)
        self.assertEqual(tracker.client.search_registered_models(), [])
        self.assertNotEqual(resumed["run_id"], failed["run_id"])
        self.assertEqual(
            tracker.client.get_run(resumed["run_id"]).data.tags["robodatakit.parent"], meta["parent"]
        )
