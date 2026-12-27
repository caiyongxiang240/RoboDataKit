"""Turn pinned training evidence into a release only after numerical verification."""

import hashlib
from importlib.metadata import version as package_version
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import numpy as np

from .batch_store import atomic_json, digest
from .deploy_onnx import TorchRunner
from .deployment import FILES, FORMAT, TOLERANCES, Release, difference, load_release, probe
from .experiment_record import file_sha256, load_experiment, weights_sha256


def _registered(source, mlflow):
    match = re.fullmatch(r"models:/([A-Za-z0-9][A-Za-z0-9_.-]{0,95})/([1-9][0-9]*)", source)
    if not match or not mlflow:
        raise ValueError("supply models:/NAME/NUMBER and a local --mlflow directory")
    root = Path(mlflow).resolve()
    db = root / "mlflow.db"
    if not db.is_file() or "?" in str(db):
        raise ValueError("expected an existing local MLflow database")
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    uri = f"sqlite:///{db}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    try:
        entry = client.get_model_version(*match.groups())
        run = client.get_run(entry.run_id)
    except MlflowException as exc:
        raise ValueError(f"cannot resolve {source}") from exc
    location = urlsplit(run.info.artifact_uri)
    folder = Path(unquote(location.path)).resolve()
    if (
        entry.status != "READY"
        or run.info.status != "FINISHED"
        or run.info.lifecycle_stage != "active"
        or location.scheme != "file"
        or location.netloc
        or location.query
        or location.fragment
        or not folder.is_relative_to((root / "artifacts").resolve())
        or entry.source != (folder / "policy").as_uri()
    ):
        raise ValueError("expected a completed local RoboDataKit model version")
    record = load_experiment(folder)
    for key in ("run_id", "version", "stream_id", "recipe", "checkpoint_sha256", "weights_sha256"):
        tag = f"robodatakit.{key}"
        if any(tags.get(tag) != record[key] for tags in (entry.tags, run.data.tags)):
            raise ValueError(f"MLflow {key} does not match the experiment")
    return folder, record, dict(uri=source, mlflow_run_id=entry.run_id)


def read_source(source, mlflow=None):
    """Resolve a local stream run or the exact training bundle behind a registry version."""
    import torch

    registry = record = None
    if str(source).startswith("models:"):
        folder, record, registry = _registered(str(source), mlflow)
    else:
        if mlflow is not None:
            raise ValueError("--mlflow requires a numbered models:/ source")
        folder = Path(source)
        if (folder / "experiment.json").exists() or (folder / "tracking.json").exists():
            record = load_experiment(folder)
    payload = (folder / "latest.pt").read_bytes()
    checkpoint = hashlib.sha256(payload).hexdigest()
    if record and checkpoint != record["checkpoint_sha256"]:
        raise ValueError("checkpoint changed during export")
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if (
        not isinstance(saved, dict)
        or saved.get("format") != "robodatakit.stream-training/1"
        or {k: v for k, v in saved.items() if k not in ("model", "optimizer")} != report
        or (record and digest(report) != record["report_sha256"])
    ):
        raise ValueError("checkpoint does not match the stream training report")
    weights = weights_sha256(saved["model"])
    if record and weights != record["weights_sha256"]:
        raise ValueError("trained weights differ from the experiment")
    if registry:
        packaged = torch.load(folder / "policy/data/policy.pt", map_location="cpu", weights_only=True)
        if (
            any(packaged[k] != saved[k] for k in ("schema", "stats"))
            or packaged["model"] != saved["config"]["model"]
            or weights_sha256(packaged["weights"]) != weights
        ):
            raise ValueError("registered policy differs from the training checkpoint")
    identity = dict(
        stream_id=saved["stream_id"],
        collection=saved["version"],
        model=saved["config"]["model"],
        schema=saved["schema"],
        checkpoint_sha256=checkpoint,
        weights_sha256=weights,
        run_id=record["run_id"] if record else None,
        experiment_id=record["id"] if record else None,
        registry=registry,
    )
    return saved, identity


def observations(saved, stream, samples):
    """Replay the pinned stream in order, reversing the loader's state normalization."""
    from .streaming import make_loader

    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    loader = make_loader(stream, stream_id=saved["stream_id"], batch_size=1, shuffle=0)
    if any(loader.dataset.manifest[k] != saved[k] for k in ("version", "schema", "stats")):
        raise ValueError("stream schema, statistics or collection changed")
    stats = loader.dataset.stats
    for batch in islice(loader, samples):
        index = int(batch["index"][0])
        data = {"state": (batch["state"] * stats["q_std"] + stats["q_mean"]).numpy()}
        if "rgb" in batch:
            data["rgb"] = batch["rgb"].numpy()
        if saved["config"]["model"] == "diffusion":
            shape = (1, saved["schema"]["horizon"], saved["schema"]["action_dim"])
            data["noise"] = np.random.default_rng(index).standard_normal(shape, dtype=np.float32)
        yield index, data


def compare(native, release, cases):
    """Gate every coordinate in command units. Accumulate error without buffering the dataset."""
    total = squares = 0.0
    maximum = -1.0
    decisions = count = 0
    worst = None
    for index, inputs in cases:
        error = difference(
            native.predict(inputs), release.predict(inputs), native.output, release.precision, index
        )
        if float(error.max()) > maximum:
            maximum, worst = float(error.max()), index
        total += float(error.sum())
        squares += float(np.square(error).sum())
        decisions += 1
        count += error.size
    if not count:
        raise ValueError("no decisions to verify")
    atol, rtol = TOLERANCES[release.precision]
    return dict(
        decisions=decisions,
        coordinates=count,
        atol=atol,
        rtol=rtol,
        max_abs=maximum,
        mean_abs=total / count,
        rmse=(squares / count) ** 0.5,
        worst_index=worst,
    )


def export_release(source, *, stream, store, mlflow=None, samples=24, tensorrt=None, workspace_mib=1024):
    """Build in a private sibling directory and publish the complete directory in one rename."""
    saved, identity = read_source(source, mlflow)
    native = TorchRunner(saved)
    manifest = dict(
        identity,
        format=FORMAT,
        opset=17,
        backends={},
        packages={p: package_version(p) for p in ("torch", "numpy", "onnx", "onnxruntime")},
    )
    manifest["probe_action"] = native.predict(probe(manifest)).tolist()
    root = Path(store)
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "pending"
        stage.mkdir()
        graph = stage / FILES["onnx"]
        native.export(graph)
        for backend in ("onnx", "tensorrt") if tensorrt is not None else ("onnx",):
            path = stage / FILES[backend]
            entry = dict(precision="fp32")
            if backend == "tensorrt":
                from .deploy_tensorrt import build_engine

                entry["precision"] = tensorrt
                entry["build"] = build_engine(
                    graph, path, precision=tensorrt, workspace_mib=workspace_mib
                )
            entry["sha256"] = file_sha256(path)
            manifest["backends"][backend] = entry
            release = Release(manifest, backend, path.read_bytes())
            entry["verification"] = compare(native, release, observations(saved, stream, samples))
            del release
        manifest["id"] = version = digest(manifest)
        atomic_json(stage / "manifest.json", manifest)
        target = root / version
        if not target.exists() and not target.is_symlink():
            try:
                stage.rename(target)
            except OSError:
                if not target.exists():
                    raise
            else:
                return manifest
        # A repeated or concurrent export must never repair or overwrite a damaged release.
        for backend in manifest["backends"]:
            load_release(root, version, backend=backend)
    return manifest


def verify_release(store, version, *, source, stream, mlflow=None, backend="onnx", samples=24):
    saved, identity = read_source(source, mlflow)
    release = load_release(store, version, backend=backend)
    if any(release.manifest[k] != v for k, v in identity.items()):
        raise ValueError("source differs from the release")
    result = compare(TorchRunner(saved), release, observations(saved, stream, samples))
    return dict(version=version, backend=backend, verification=result)
