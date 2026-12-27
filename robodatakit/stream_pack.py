"""Pack a pinned collection into deterministic WebDataset shards of training decisions."""

from contextlib import closing, contextmanager
import hashlib
from io import BytesIO
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import batch_store as storage
from .conversion import _read
from .conversion_model import EPS, validate


@contextmanager
def _collection(store, version, output):
    """Resolve the current pointer only once for the entire packing run."""
    if str(store).startswith("s3://"):
        from .distributed import _version
        from .s3_store import S3Store

        remote = S3Store(store)
        with closing(remote.client):
            yield remote, _version(remote, version)
    else:
        store = Path(store).resolve(strict=True)
        if output.resolve().is_relative_to(store):
            raise ValueError("pack outside the source collection")
        yield store, storage.load_version(store, version)


@contextmanager
def _staging(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "stream"
        (folder / "shards").mkdir(parents=True)
        yield folder
        folder.rename(output)


@contextmanager
def _recording(store, artifact, target):
    """Verify one payload while keeping its lazy camera readers alive."""
    if not isinstance(store, Path):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / ("data.h5" if target == "hdf5" else "data")
            store.download(artifact, path)
            yield path
    else:
        path = storage.payload(store, artifact["sha256"], target)
        if not storage.intact(path, artifact):
            raise ValueError("source recording failed verification")
        yield path
        if not storage.intact(path, artifact):
            raise ValueError("source recording changed during packing")


class _Moments:
    """Merge population moments of distinct training frames before constructing windows."""

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, x):
        n = len(x)
        mean = x.mean(axis=0, dtype=np.float64)
        delta = mean - self.mean
        total = self.count + n
        self.m2 += x.var(axis=0, dtype=np.float64) * n + delta**2 * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def stats(self, name):
        std = np.sqrt(self.m2 / self.count)
        return {name + "_mean": self.mean.tolist(), name + "_std": np.where(std < 1e-7, 1, std).tolist()}


def _schema(data, history, horizon, images):
    ep = data.episodes[0]
    keys = sorted(ep.cameras) if images else []
    shape = []
    if images:
        sizes = {camera.shape for camera in ep.cameras.values()}
        if len(sizes) != 1:
            raise ValueError("image training requires at least one camera and a common image size")
        height, width, _ = sizes.pop()
        shape = [len(keys), 3, height, width]
    return dict(
        history=history,
        horizon=horizon,
        state_dim=ep.state.shape[1],
        action_dim=ep.action.shape[1],
        cameras=keys,
        rgb_shape=shape,
        **{key: data.meta[key] for key in ("fps", "robot_type", "control_mode", "state", "action")},
    )


def _npy(value):
    stream = BytesIO()
    np.save(stream, np.ascontiguousarray(value), allow_pickle=False)
    return stream.getvalue()


def _causal(ep, field, step, stamp):
    if not np.isfinite(stamp) or stamp > ep.time[step] + EPS:
        raise ValueError(f"{field} at step {step} is unavailable at decision time")
    # Nanosecond ROS headers can distinguish samples that round to the same float timestamp.
    clocks = ep.events.get("messages")
    if clocks is not None:
        pairs = clocks[field]
        if len(pairs) != len(ep.time) or abs(pairs[step][0] / 1e9 - stamp) > EPS:
            raise ValueError(f"{field} acquisition time disagrees with its message header")
        if pairs[step][0] > clocks["action"][step][0]:
            raise ValueError(f"{field} message at step {step} is unavailable at decision time")


def _episode(ep, recording, number, tasks, schema, moments):
    n = len(ep.time)
    if len(ep.state) != n:
        raise ValueError("expected one aligned state per decision")
    q, u = ep.state.astype("<f4", copy=False), ep.action.astype("<f4", copy=False)
    if not np.isfinite(q).all() or not np.isfinite(u).all():
        raise ValueError("states and actions must be representable as finite float32 values")
    moments["q"].update(q)
    moments["u"].update(u)
    cameras = {key: iter(ep.cameras[key].frames()) for key in schema["cameras"]}
    offsets = np.arange(1 - schema["history"], 1)
    horizon = schema["horizon"]
    for t in range(n):
        _causal(ep, "state", t, ep.state_time[t])
        times, views = [], []
        for key, frames in cameras.items():
            pair = next(frames, None)
            if pair is None:
                raise ValueError(f"missing {key} frame at step {t}")
            stamp, rgb = pair
            _causal(ep, key, t, stamp)
            if rgb.dtype != np.uint8 or rgb.shape != ep.cameras[key].shape:
                raise ValueError(f"invalid {key} image at step {t}")
            times.append(float(stamp))
            views.append(rgb.transpose(2, 0, 1))
        info = dict(
            recording=recording,
            episode=number,
            step=t,
            time=float(ep.time[t]),
            task=tasks[ep.task_index[t]],
            source_episode=ep.source_episode,
            source_frame=int(ep.source_frame[t]),
            state_time=float(ep.state_time[t]),
            camera_times=times,
        )
        length = min(horizon, n - t)
        actions = np.zeros((horizon, u.shape[1]), dtype=u.dtype)
        actions[:length] = u[t : t + length]
        sample = {
            "json": storage._encode(info),
            "state.npy": _npy(q[np.maximum(t + offsets, 0)]),
            "action.npy": _npy(actions),
            "valid.npy": _npy(np.arange(horizon) < length),
        }
        if views:
            sample["rgb.npy"] = _npy(np.stack(views))
        yield sample
    # Exhaust the readers so their end-of-video integrity checks also run.
    if any(next(frames, None) is not None for frames in cameras.values()):
        raise ValueError("camera contains more frames than decisions")


def _samples(collection, store, settings, schema, moments):
    target = collection["recipe"]["options"]["to"]
    for row in collection["recordings"]:
        with _recording(store, row["artifact"], target) as path:
            data = _read(path)
            validate(data)
            train = data.meta["splits"].get("train")
            if train is not None:
                actual = _schema(data, **settings)
                if schema and schema != actual:
                    raise ValueError(f"incompatible training schema for recording {row['id']}")
                schema.update(actual)
                start, end = map(int, train.split(":"))
                for i in range(start, end):
                    yield from _episode(
                        data.episodes[i], row["id"], i, data.meta["tasks"], schema, moments
                    )
            del data


def _write_shards(samples, folder, size):
    from webdataset import TarWriter

    shards = []
    total = 0
    path = folder / "pending.tar"
    for first in samples:
        start = total
        with path.open("xb") as out, TarWriter(out, encoder=False, mtime=0) as writer:
            for sample in chain((first,), islice(samples, size - 1)):
                writer.write(dict(sample, __key__=f"{total:012d}"))
                total += 1
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
        key = digest.hexdigest()
        shards.append(dict(sha256=key, bytes=path.stat().st_size, start=start, count=total - start))
        path.rename(folder / (key + ".tar"))
    if not total:
        raise ValueError("the collection has no training decisions")
    return total, shards


def pack_stream(store, output, *, version=None, shard_size=256, history=2, horizon=4, images=False):
    """Export only train episodes. Publish the directory after every shard has closed."""
    if (
        any(type(x) is not int or x < 1 for x in (shard_size, history, horizon))
        or type(images) is not bool
    ):
        raise ValueError("use positive integer shard and window sizes and a boolean image flag")
    if str(output).startswith("s3://"):
        raise ValueError("choose a local output directory for packing")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a new output directory")
    settings = dict(history=history, horizon=horizon, images=images)
    schema, moments = {}, {"q": _Moments(), "u": _Moments()}
    with _collection(store, version, output) as (source, collection), _staging(output) as folder:
        with closing(_samples(collection, source, settings, schema, moments)) as samples:
            total, shards = _write_shards(samples, folder / "shards", shard_size)
        manifest = dict(
            format="robodatakit.stream/1",
            version=collection["version"],
            schema=schema,
            samples=total,
            shard_size=shard_size,
            shards=shards,
            stats={k: v for name, meter in moments.items() for k, v in meter.stats(name).items()},
        )
        manifest["id"] = storage.digest(manifest)
        storage.atomic_json(folder / "manifest.json", manifest)
    return manifest
