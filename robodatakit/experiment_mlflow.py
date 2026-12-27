"""Record streamed training runs and register self-contained policies in local MLflow."""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import time

from .experiment_record import file_sha256, weights_sha256


def _save_policy(checkpoint, folder, record):
    """Package the inference code and learned parameters without optimizer state."""
    import mlflow
    from mlflow.models import ModelSignature
    from mlflow.types import Schema, TensorSpec
    import numpy as np
    import torch

    data = torch.load(checkpoint, map_location="cpu", weights_only=True)

    if (
        any(data[k] != record[k] for k in ("version", "stream_id"))
        or weights_sha256(data["model"]) != record["weights_sha256"]
    ):
        raise ValueError("the model differs from the training record")
    schema = data["schema"]
    inputs = [TensorSpec(np.dtype("float32"), (-1, schema["history"], schema["state_dim"]), "state")]
    # The serving example uses synthetic inputs. Avoid serializing full-resolution video as JSON.
    example = {"state": np.zeros((1, schema["history"], schema["state_dim"]), dtype=np.float32)}
    if schema["cameras"]:
        shape = schema["rgb_shape"]
        inputs.append(TensorSpec(np.dtype("uint8"), (-1, *shape), "rgb"))
        example = (
            dict(example, rgb=np.zeros((1, *shape), dtype=np.uint8)) if np.prod(shape) <= 65536 else None
        )
    output = TensorSpec(np.dtype("float32"), (-1, schema["horizon"], schema["action_dim"]))
    weights = folder / "policy.pt"
    torch.save(
        dict(schema=schema, stats=data["stats"], model=data["config"]["model"], weights=data["model"]),
        weights,
    )

    # Version the import namespace so different implementations can coexist in one process.
    sources = [
        Path(__file__).with_name(f)
        for f in ("mlflow_policy.py", "stream_train.py", "bc_models.py", "batch_store.py")
    ]
    fingerprint = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()
    code = folder / ("robot_policy_" + fingerprint[:16])
    code.mkdir()
    (code / "__init__.py").touch()
    for path in sources:
        copyfile(path, code / path.name)
    mlflow.pyfunc.save_model(
        path=str(folder / "policy"),
        loader_module=code.name + ".mlflow_policy",
        data_path=str(weights),
        code_paths=[str(code)],
        signature=ModelSignature(inputs=Schema(inputs), outputs=Schema([output])),
        input_example=example,
        metadata=dict(
            schema=schema,
            stream_id=data["stream_id"],
            version=data["version"],
            weights_sha256=record["weights_sha256"],
            recipe=record["recipe"],
        ),
        pip_requirements=[
            f"{dep}=={version(dep).split('+')[0]}" for dep in ("mlflow", "torch", "numpy")
        ],
    )


class MLflowTracker:
    """Use an explicit local client to leave any active fluent run and its tracking URI intact."""

    def __init__(self, folder):
        if "://" in str(folder) or "?" in str(folder):
            raise ValueError("choose a local MLflow directory without a query string")
        self.folder = Path(folder).resolve()
        self.run_id = None

    def start(self, meta):
        # MLflow initializes its telemetry client during the first import.
        prior = os.environ.get("MLFLOW_DISABLE_TELEMETRY")
        os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
        try:
            from mlflow import MlflowClient
            from mlflow.entities import Dataset, DatasetInput, InputTag, Param
        finally:
            if prior is None:
                os.environ.pop("MLFLOW_DISABLE_TELEMETRY")
            else:
                os.environ["MLFLOW_DISABLE_TELEMETRY"] = prior

        self.folder.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{self.folder / 'mlflow.db'}"
        self.client = MlflowClient(tracking_uri=uri, registry_uri=uri)
        experiment = meta["experiment"]
        location = (self.folder / "artifacts" / hashlib.sha256(experiment.encode()).hexdigest()).as_uri()
        existing = self.client.get_experiment_by_name(experiment)
        if existing is None:
            experiment_id = self.client.create_experiment(experiment, artifact_location=location)
        elif existing.artifact_location != location:
            raise ValueError("choose an experiment with a local RoboDataKit artifact directory")
        else:
            experiment_id = existing.experiment_id
        self.tags = {
            f"robodatakit.{k}": meta[k]
            for k in ("run_id", "version", "stream_id", "recipe", "parent")
            if meta.get(k) is not None
        }
        run = self.client.create_run(experiment_id, run_name=meta["name"], tags=self.tags)
        self.run_id = run.info.run_id
        self.artifacts = run.info.artifact_uri
        try:
            params = [Param(k, str(v)) for k, v in meta["params"].items()]
            self.client.log_batch(self.run_id, params=params, synchronous=True)
            # MLflow limits dataset digests to 36 characters. Keep full identities in the source.
            source = {"tags": {k: meta[k] for k in ("stream_id", "version")}}
            dataset = Dataset("train", meta["stream_id"][:32], "code", json.dumps(source))
            item = DatasetInput(dataset, tags=[InputTag("mlflow.data.context", "training")])
            self.client.log_inputs(self.run_id, datasets=[item])
        except Exception:
            self.finish(False)
            raise
        return dict(run_id=self.run_id, experiment_id=experiment_id)

    def log(self, epoch, metrics):
        from mlflow.entities import Metric

        now = time.time_ns() // 1_000_000
        values = [Metric(k, float(v), now, epoch) for k, v in metrics.items()]
        self.client.log_batch(self.run_id, metrics=values, synchronous=True)

    def complete(self, run_dir, record, model_name):
        from mlflow.entities import RunTag
        from mlflow.exceptions import MlflowException

        run_dir = Path(run_dir)
        if file_sha256(run_dir / "latest.pt") != record["checkpoint_sha256"]:
            raise ValueError("checkpoint changed before MLflow publication")
        tags = {f"robodatakit.{k}": record[k] for k in ("weights_sha256", "checkpoint_sha256")}
        self.client.log_batch(
            self.run_id, tags=[RunTag(k, v) for k, v in tags.items()], synchronous=True
        )
        for name in ("experiment.json", "report.json", "latest.pt"):
            self.client.log_artifact(self.run_id, str(run_dir / name))
        if model_name is None:
            return {}
        with TemporaryDirectory() as tmp:
            _save_policy(run_dir / "latest.pt", Path(tmp), record)
            self.client.log_artifacts(self.run_id, str(Path(tmp) / "policy"), artifact_path="policy")
        try:
            self.client.create_registered_model(model_name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        model = self.client.create_model_version(
            model_name, self.artifacts + "/policy", run_id=self.run_id, tags={**self.tags, **tags}
        )
        return dict(registered_model=model.name, version=str(model.version))

    def finish(self, success):
        if self.run_id is not None:
            self.client.set_terminated(self.run_id, status="FINISHED" if success else "FAILED")
            self.run_id = None
