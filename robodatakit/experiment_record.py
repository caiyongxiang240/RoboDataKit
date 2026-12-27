"""Bind a stream training recipe to its source, metrics and exact learned tensors."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import uuid

from .batch_store import SHA, atomic_json, digest

FORMAT = "robodatakit.experiment/1"
SOURCES = ("bc_models.py", "stream_train.py", "streaming.py", "stream_store.py")
RECIPE_KEYS = ("version", "stream_id", "params", "parent", "environment", "code_sha256")


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return stream_sha256(stream)


def stream_sha256(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def weights_sha256(state):
    """Hash sorted tensor names, shapes, types and values, independent of torch.save metadata."""
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        header = [name, list(array.shape), array.dtype.str, array.nbytes]
        h.update(json.dumps(header, separators=(",", ":")).encode() + b"\n")
        h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def _code():
    return digest({name: file_sha256(Path(__file__).with_name(name)) for name in SOURCES})


def _environment(device):
    import torch

    return dict(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        packages={key: version(key) for key in ("torch", "numpy", "webdataset")},
        threads=torch.get_num_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),
        device=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version() if device == "cuda" else None,
    )


def _recipe(record):
    return digest({key: record[key] for key in RECIPE_KEYS})


def describe(identity, *, experiment, name, epochs, device, backend, prefetch, parent):
    params = dict(
        identity["config"],
        device=device,
        backend=backend,
        prefetch=prefetch,
        epochs=epochs,
        world_size=identity["world_size"],
        optimizer="AdamW",
        gradient_clip=1.0,
    )
    run_id = uuid.uuid4().hex
    meta = dict(
        format=FORMAT,
        run_id=run_id,
        experiment=experiment,
        name=name or run_id[:12],
        version=identity["version"],
        stream_id=identity["stream_id"],
        params=params,
        parent=parent,
        environment=_environment(device),
        code_sha256=_code(),
    )
    return dict(meta, recipe=_recipe(meta))


def seal(folder, meta, report, policy):
    record = dict(
        meta,
        history=report["history"],
        report_sha256=digest(report),
        checkpoint_sha256=file_sha256(folder / "latest.pt"),
        weights_sha256=weights_sha256(policy.state_dict()),
    )
    record["id"] = digest(record)
    atomic_json(folder / "experiment.json", record)
    return record


def load_experiment(folder):
    """Check the portable evidence bundle without deserializing a PyTorch checkpoint."""
    folder = Path(folder)
    record = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("invalid experiment format")
    if record.get("id") != digest({k: v for k, v in record.items() if k != "id"}):
        raise ValueError("experiment record digest mismatch")
    if _recipe(record) != record["recipe"]:
        raise ValueError("experiment recipe mismatch")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if digest(report) != record["report_sha256"] or any(
        record[k] != report[k] for k in ("stream_id", "version", "history")
    ):
        raise ValueError("report differs from the experiment record")
    if (
        not SHA.fullmatch(record["weights_sha256"])
        or file_sha256(folder / "latest.pt") != record["checkpoint_sha256"]
    ):
        raise ValueError("checkpoint differs from the experiment record")
    return record


def reproduce_experiment(run, root, output, *, resume=None, cache=None, cache_bytes=0):
    """Retrain from the original starting point. Only rank zero compares and writes evidence."""
    import os
    import torch.distributed as dist
    from .stream_train import train_stream

    source = load_experiment(run)
    params = source["params"]
    world = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    if world != params["world_size"]:
        raise ValueError("launch the recorded number of training processes")
    if source["code_sha256"] != _code():
        raise ValueError("training source differs from the recorded code")
    if (None if resume is None else file_sha256(resume)) != source["parent"]:
        raise ValueError("supply the original parent checkpoint for a resumed experiment only")

    replay = train_stream(
        root,
        output,
        stream_id=source["stream_id"],
        cache=cache,
        cache_bytes=cache_bytes,
        resume=resume,
        tracking=dict(experiment=source["experiment"], name="replay-" + source["run_id"][:12]),
        **{
            k: params[k]
            for k in (
                "model",
                "batch_size",
                "seed",
                "workers",
                "shuffle",
                "lr",
                "epochs",
                "prefetch",
                "device",
            )
        },
    )
    if replay is None:
        return None
    actual = load_experiment(output)
    losses = [r["loss"] for r in source["history"]]
    observed = [r["loss"] for r in actual["history"]]

    def sampling(rows):
        return [(r["steps"], r["samples_per_rank"], r.get("order_sha256")) for r in rows]

    checks = dict(
        recipe=actual["recipe"] == source["recipe"],
        weights=actual["weights_sha256"] == source["weights_sha256"],
        losses=observed == losses,
        sampling=sampling(actual["history"]) == sampling(source["history"]),
    )
    result = dict(
        format="robodatakit.reproduction/1",
        source=source["run_id"],
        replay=actual["run_id"],
        matched=all(checks.values()),
        checks=checks,
        stream_id=source["stream_id"],
        max_loss_difference=max(abs(a - b) for a, b in zip(observed, losses)),
        expected_weights=source["weights_sha256"],
        actual_weights=actual["weights_sha256"],
    )
    atomic_json(Path(output) / "reproduction.json", result)
    return result
