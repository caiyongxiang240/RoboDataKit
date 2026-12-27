"""Adapt a deployed policy to reviewed corrections and evaluate it on separate sessions."""

from bisect import bisect_left
import hashlib
from itertools import chain
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np

from .batch_store import SHA, _encode, atomic_json, digest
from .deploy_export import read_source
from .deploy_onnx import TorchRunner
from .deployment import FORMAT as RELEASE_FORMAT
from .deployment import check_tensor
from .stream_pack import _npy, _write_shards
from .stream_store import open_shard, read_manifest


def _evidence(clip, release):
    """Identify observations separately from their review, session name and clock origin."""
    if clip["release"] != release["id"] or clip["split"] not in ("train", "validation"):
        raise ValueError("expected a reviewed clip for the parent release with an explicit split")
    row = {k: clip[k] for k in ("id", "review_id", "session", "split")}
    for name in ("id", "review_id", "session"):
        if not isinstance(row[name], str) or not SHA.fullmatch(row[name]):
            raise ValueError(f"invalid clip {name}")
    schema = release["schema"]
    stamps = clip["stamps"]
    n = len(stamps)
    check_tensor("stamps", stamps, (np.dtype("int64"), (n,)))
    if not n or stamps[0] < 0 or np.any(stamps[1:] <= stamps[:-1]):
        raise ValueError("expected strictly increasing decision times")
    f32 = np.dtype("float32")
    check_tensor("state", clip["state"], (f32, (n, schema["history"], schema["state_dim"])))
    check_tensor("action", clip["action"], (f32, (n, schema["action_dim"])))
    fingerprint = hashlib.sha256(np.ascontiguousarray(clip["state"]))
    if schema["cameras"]:
        check_tensor("rgb", clip["rgb"], (np.dtype("uint8"), (n, *schema["rgb_shape"])))
        clocks = clip["camera_stamps"]
        check_tensor("camera_stamps", clocks, (np.dtype("int64"), (n, len(schema["cameras"]))))
        if (clocks < 0).any() or (clocks > stamps[:, None]).any():
            raise ValueError("camera frames must be available at decision time")
        fingerprint.update(np.ascontiguousarray(clip["rgb"]))
    elif "rgb" in clip:
        raise ValueError("unexpected images for a state-only policy")
    return dict(
        row,
        decisions=n,
        start_ns=int(stamps[0]),
        end_ns=int(stamps[-1]),
        observations_sha256=fingerprint.hexdigest(),
    )


def _partition(clips, release, ancestors):
    rows = [(_evidence(c, release), c) for c in clips]
    rows.sort(key=lambda pair: (pair[0]["session"], pair[0]["start_ns"]))
    history = [*ancestors, *(row for row, _ in rows)]
    for key in ("id", "review_id", "observations_sha256"):
        if len({row[key] for row in history}) != len(history):
            raise ValueError(f"duplicate feedback {key}")
    splits, ends = {}, {}
    for row in sorted(history, key=lambda r: r["start_ns"]):
        session = row["session"]
        if splits.setdefault(session, row["split"]) != row["split"]:
            raise ValueError("a session cannot cross training and validation splits")
        if row["start_ns"] <= ends.get(session, -1):
            raise ValueError("overlapping feedback clips in one session")
        ends[session] = row["end_ns"]
    train = [(r, c) for r, c in rows if r["split"] == "train"]
    validation = [(r, c) for r, c in rows if r["split"] == "validation"]
    if not train or not validation:
        raise ValueError("supply training and validation clips from separate sessions")
    return train, validation, history


def _corrections(train, schema):
    """Form a target chunk from consecutive expert commands inside this clip only."""
    horizon = schema["horizon"]
    for row, clip in train:
        for step, stamp in enumerate(clip["stamps"]):
            commands = clip["action"][step : step + horizon]
            action = np.zeros((horizon, schema["action_dim"]), dtype=np.float32)
            action[: len(commands)] = commands
            times = [int(t) for t in clip["camera_stamps"][step]] if schema["cameras"] else []
            metadata = dict(
                recording=row["id"],
                review_id=row["review_id"],
                session=row["session"],
                episode=0,
                source_episode=0,
                step=step,
                source_frame=step,
                time=int(stamp) / 1e9,
                state_time=int(stamp) / 1e9,
                stamp_ns=int(stamp),
                camera_times=[t / 1e9 for t in times],
                camera_stamps_ns=times,
            )
            sample = {
                "json": _encode(metadata),
                "state.npy": _npy(clip["state"][step]),
                "action.npy": _npy(action),
                "valid.npy": _npy(np.arange(horizon) < len(commands)),
            }
            if schema["cameras"]:
                sample["rgb.npy"] = _npy(clip["rgb"][step])
            yield sample


def _replay(stream, parent, indices):
    """Copy selected raw arrays without a normalization round trip. Skip unrelated shards."""
    from webdataset.tariterators import group_by_keys, tar_file_expander

    cursor = 0
    for shard in parent["shards"]:
        end = bisect_left(indices, shard["start"] + shard["count"], lo=cursor)
        if cursor == end:
            continue
        with open_shard(stream, shard) as (source, _):
            files = tar_file_expander([dict(url=shard["sha256"], stream=source)])
            for index, sample in enumerate(group_by_keys(files), shard["start"]):
                if index != indices[cursor]:
                    continue
                if sample["__key__"] != f"{index:012d}":
                    raise ValueError("replay decision index mismatch")
                yield {k: v for k, v in sample.items() if not k.startswith("__")}
                cursor += 1
                if cursor == end:
                    break
        if cursor != end:
            raise ValueError("missing replay decision")


def _pack(folder, stream, parent, train, indices):
    folder.mkdir()
    (folder / "shards").mkdir()
    samples = chain(_corrections(train, parent["schema"]), _replay(stream, parent, indices))
    total, shards = _write_shards(samples, folder / "shards", parent["shard_size"])
    selection = dict(
        parent_stream_id=parent["id"], training=[r for r, _ in train], replay_indices=indices
    )
    manifest = dict(
        format=parent["format"],
        schema=parent["schema"],
        stats=parent["stats"],
        version=digest(selection),
        feedback=selection,
        samples=total,
        shard_size=parent["shard_size"],
        shards=shards,
    )
    manifest["id"] = digest(manifest)
    atomic_json(folder / "manifest.json", manifest)
    return manifest


def _fit(folder, saved, manifest, settings, feedback):
    import torch

    from .stream_train import FORMAT, StreamPolicy, _epoch, _save
    from .streaming import make_loader

    config = dict(
        model=saved["config"]["model"],
        workers=0,
        shuffle=128,
        **{k: settings[k] for k in ("seed", "lr", "batch_size")},
    )
    run = folder / "run"
    run.mkdir()
    history = []
    with torch.random.fork_rng(devices=[]):
        policy = StreamPolicy(manifest["schema"], config["model"])
        policy.load_state_dict(saved["model"])
        optimizer = torch.optim.AdamW(policy.parameters(), lr=config["lr"])
        for epoch in range(settings["epochs"]):
            torch.random.default_generator.manual_seed(config["seed"] + 1 + epoch)
            loader = make_loader(
                folder / "stream",
                stream_id=manifest["id"],
                epoch=epoch,
                **{k: config[k] for k in ("seed", "batch_size", "shuffle")},
            )
            history.append(
                _epoch(policy, optimizer, loader, 1, torch.device("cpu"), epoch + 1, track=True)
            )
        report = dict(
            format=FORMAT,
            stream_id=manifest["id"],
            version=manifest["version"],
            schema=manifest["schema"],
            stats=manifest["stats"],
            config=config,
            world_size=1,
            device="cpu",
            backend="single",
            history=history,
            epochs=len(history),
            steps=sum(r["steps"] for r in history),
            feedback=feedback,
        )
        _save(run, report, policy, optimizer)
    return read_source(run)


def _evaluate(parent, candidate, validation, seed):
    """Average each session's error over its valid coordinates, then weight sessions equally."""
    runners = TorchRunner(parent), TorchRunner(candidate)
    horizon = parent["schema"]["horizon"]
    rng = np.random.default_rng(seed)
    totals = {}
    for row, clip in validation:
        errors, count = totals.setdefault(row["session"], (np.zeros(2), 0))
        for step in range(row["decisions"]):
            inputs = {"state": clip["state"][step : step + 1]}
            if "rgb" in clip:
                inputs["rgb"] = clip["rgb"][step : step + 1]
            if runners[0].diffusion:
                inputs["noise"] = rng.standard_normal(runners[0].output[1], dtype=np.float32)
            target = clip["action"][step : step + horizon].astype(np.float64)
            for i, runner in enumerate(runners):
                predicted = runner.predict(inputs)[0, : len(target)]
                errors[i] += np.abs(target - predicted).sum()
            count += target.size
        totals[row["session"]] = errors, count
    sessions = [
        dict(
            session=k,
            coordinates=count,
            parent_mae=float(error[0] / count),
            candidate_mae=float(error[1] / count),
        )
        for k, (error, count) in totals.items()
    ]
    means = {
        k: math.fsum(s[k] for s in sessions) / len(sessions) for k in ("parent_mae", "candidate_mae")
    }
    return dict(means, sessions=sessions, improvement=means["parent_mae"] - means["candidate_mae"])


def adapt(
    source,
    *,
    stream,
    release,
    clips,
    output,
    mlflow=None,
    replay=24,
    epochs=5,
    batch_size=8,
    lr=0.0005,
    seed=17,
    min_improvement=0.0,
):
    """Warm-start one CPU candidate. Record a paired decision without changing any active release."""
    for name, value in (("epochs", epochs), ("replay", replay), ("batch_size", batch_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("expected a nonnegative 31-bit seed")
    if (
        any(type(x) not in (int, float) or not math.isfinite(x) for x in (lr, min_improvement))
        or lr <= 0
        or min_improvement < 0
    ):
        raise ValueError("expected a positive learning rate and a nonnegative improvement margin")
    if str(output).startswith("s3://"):
        raise ValueError("choose a local output directory")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    for root in (stream, source, mlflow):
        if (
            root
            and not str(root).startswith(("s3://", "models:"))
            and output.resolve().is_relative_to(Path(root).resolve())
        ):
            raise ValueError("choose an output directory outside the original data and training run")

    saved, identity = read_source(source, mlflow)
    if (
        release.get("format") != RELEASE_FORMAT
        or release.get("id") != digest({k: v for k, v in release.items() if k != "id"})
        or any(release.get(k) != v for k, v in identity.items())
    ):
        raise ValueError("source does not match the parent release")
    parent = read_manifest(stream, saved["stream_id"])
    if any(parent[k] != saved[k] for k in ("schema", "version", "stats")):
        raise ValueError("parent stream differs from the checkpoint")
    train, validation, lineage = _partition(clips, release, saved.get("feedback", {}).get("lineage", []))
    count = min(replay, parent["samples"])
    indices = sorted(random.Random(seed).sample(range(parent["samples"]), count))
    settings = dict(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        replay=replay,
        min_improvement=min_improvement,
    )
    parent_info = dict(
        parent_release=release["id"],
        parent_checkpoint=identity["checkpoint_sha256"],
        parent_stream_id=parent["id"],
        parent_weights_sha256=identity["weights_sha256"],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "candidate"
        folder.mkdir()
        manifest = _pack(folder / "stream", stream, parent, train, indices)
        candidate, child = _fit(folder, saved, manifest, settings, dict(parent_info, lineage=lineage))
        scores = _evaluate(saved, candidate, validation, seed)
        gain = scores["improvement"]
        report = dict(
            parent_info,
            **scores,
            format="robodatakit.adaptation/1",
            settings=settings,
            stream_id=manifest["id"],
            training=[r for r, _ in train],
            validation=[r for r, _ in validation],
            replay_indices=indices,
            candidate_checkpoint=child["checkpoint_sha256"],
            candidate_weights_sha256=child["weights_sha256"],
            accepted=gain > 0 and gain >= min_improvement,
        )
        report["id"] = digest(report)
        atomic_json(folder / "adaptation.json", report)
        folder.rename(output)
    return report
