"""Read verified WebDataset shards once per epoch across PyTorch ranks and workers."""

from io import BytesIO
import json
import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, default_collate, get_worker_info

from .stream_store import open_shard, read_manifest, validate_cache


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")


def _statistics(manifest):
    schema, stats = manifest["schema"], manifest["stats"]
    for key in ("history", "horizon", "state_dim", "action_dim"):
        _integer(schema[key], key, 1)
    cameras, shape = schema["cameras"], schema["rgb_shape"]
    if (
        not isinstance(cameras, list)
        or not all(isinstance(x, str) and x for x in cameras)
        or len(set(cameras)) != len(cameras)
        or not isinstance(shape, list)
        or bool(cameras) != bool(shape)
        or (shape and (len(shape) != 4 or shape[:2] != [len(cameras), 3]))
    ):
        raise ValueError("invalid camera schema")
    for size in shape:
        _integer(size, "image extent", 1)
    result = {}
    for key, dim in (("q", "state_dim"), ("u", "action_dim")):
        for suffix in ("_mean", "_std"):
            field = key + suffix
            array = np.asarray(stats[field], dtype=np.float32)
            if array.shape != (schema[dim],) or not np.isfinite(array).all():
                raise ValueError(f"invalid channel statistics for {field}")
            if suffix == "_std" and (array <= 0).any():
                raise ValueError(f"invalid scale for {field}")
            result[field] = torch.from_numpy(array)
    return result


def assigned_shards(shards, *, rank, world_size, worker, workers, seed, epoch, shuffle):
    """Partition one shared permutation before any worker touches a payload."""
    for name, value in (("world_size", world_size), ("workers", workers)):
        _integer(value, name, 1)
    for name, value in (("rank", rank), ("worker", worker), ("seed", seed), ("epoch", epoch)):
        _integer(value, name)
    if rank >= world_size or worker >= workers:
        raise ValueError("rank or worker index out of range")
    order = list(shards)
    if shuffle:
        random.Random(f"shards/{seed}/{epoch}").shuffle(order)
    return order[rank::world_size][worker::workers]


def _shuffle(source, size, rng):
    """Mix samples within a fixed memory budget and drain every remaining item."""
    if size < 2:
        yield from source
        return
    buffer = []
    for item in source:
        if len(buffer) < size:
            buffer.append(item)
        else:
            i = rng.randrange(size)
            yield buffer[i]
            buffer[i] = item
    rng.shuffle(buffer)
    yield from buffer


def _tensor(sample, field, dtype, shape):
    stream = BytesIO(sample[field + ".npy"])
    data = np.lib.format.read_array(stream, allow_pickle=False)
    if data.shape != tuple(shape) or data.dtype != dtype or stream.read(1):
        raise ValueError(f"unexpected shape, dtype or trailing bytes for {field}")
    return torch.from_numpy(data)


def _decode(sample, index, schema, stats):
    if sample["__key__"] != f"{index:012d}":
        raise ValueError(f"expected decision {index} in the shard")
    meta = json.loads(sample["json"])
    if not isinstance(meta, dict) or not isinstance(meta.get("recording"), str):
        raise ValueError("missing recording provenance")
    for k in ("episode", "step", "source_episode", "source_frame"):
        _integer(meta[k], k)
    clocks = meta["camera_times"]
    if len(clocks) != len(schema["cameras"]) or not math.isfinite(meta["time"]):
        raise ValueError("camera clock count or decision time mismatch")
    if any(not math.isfinite(t) or t > meta["time"] + 1e-6 for t in [meta["state_time"], *clocks]):
        raise ValueError("observation is unavailable at the decision time")
    h = schema["horizon"]
    q = _tensor(sample, "state", np.float32, [schema["history"], schema["state_dim"]])
    u = _tensor(sample, "action", np.float32, [h, schema["action_dim"]])
    mask = _tensor(sample, "valid", np.bool_, [h])
    if not mask[0] or (mask[1:] & ~mask[:-1]).any() or (u[~mask] != 0).any():
        raise ValueError("action masks must mark a nonempty prefix followed by zero padding")
    state = (q - stats["q_mean"]) / stats["q_std"]
    action = ((u - stats["u_mean"]) / stats["u_std"]).masked_fill(~mask[:, None], 0)
    if not torch.isfinite(state).all() or not torch.isfinite(action).all():
        raise ValueError("nonfinite training values")
    result = dict(index=index, state=state, action=action, valid=mask, metadata=meta)
    if schema["rgb_shape"]:
        result["rgb"] = _tensor(sample, "rgb", np.uint8, schema["rgb_shape"])
    elif "rgb.npy" in sample:
        raise ValueError("unexpected camera payload")
    return result


def _collate(items):
    # Keep provenance and per-shard events out of device transfers.
    metadata = [item.pop("metadata") for item in items]
    return dict(default_collate(items), metadata=metadata)


class DecisionStream(IterableDataset):
    """One finite epoch. Only the manifest and small channel statistics travel to workers."""

    def __init__(self, root, *, stream_id, cache, cache_bytes, shuffle, seed, epoch, rank, world_size):
        super().__init__()
        for key, value in (
            ("cache_bytes", cache_bytes),
            ("shuffle", shuffle),
            ("seed", seed),
            ("epoch", epoch),
            ("rank", rank),
        ):
            _integer(value, key)
        _integer(world_size, "world_size", 1)
        if rank >= world_size:
            raise ValueError("rank exceeds world size")
        validate_cache(cache)
        if cache_bytes and cache is None:
            raise ValueError("set a cache directory when requesting a disk budget")
        self.root, self.cache, self.cache_bytes = root, cache, cache_bytes
        self.seed, self.epoch, self.shuffle = seed, epoch, shuffle
        self.rank, self.world_size = rank, world_size
        self.manifest = read_manifest(root, stream_id)
        self.stats = _statistics(self.manifest)

    def _samples(self, shards):
        from webdataset.tariterators import group_by_keys, tar_file_expander

        for shard in shards:
            with open_shard(self.root, shard, cache=self.cache, cache_bytes=self.cache_bytes) as (
                f,
                status,
            ):
                files = tar_file_expander([dict(url=shard["sha256"], stream=f)])
                seen = 0
                for sample in group_by_keys(files):
                    if seen >= shard["count"]:
                        raise ValueError("extra sample in shard")
                    item = _decode(sample, shard["start"] + seen, self.manifest["schema"], self.stats)
                    # Count each opened shard just once, even after sample shuffling.
                    if seen == 0:
                        item["metadata"]["access"] = status
                    seen += 1
                    yield item
                if seen != shard["count"]:
                    raise ValueError("incomplete shard")

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        shards = assigned_shards(
            self.manifest["shards"],
            rank=self.rank,
            world_size=self.world_size,
            worker=worker,
            workers=workers,
            seed=self.seed,
            epoch=self.epoch,
            shuffle=self.shuffle,
        )
        rng = random.Random(f"windows/{self.seed}/{self.epoch}/{self.rank}/{worker}")
        yield from _shuffle(self._samples(shards), self.shuffle, rng)


def make_loader(
    root,
    *,
    stream_id=None,
    cache=None,
    cache_bytes=0,
    workers=0,
    prefetch=2,
    shuffle=128,
    batch_size=32,
    seed=0,
    epoch=0,
    rank=0,
    world_size=1,
    pin_memory=False,
):
    """Build a reproducible training epoch. A zero buffer disables randomization within each worker."""
    _integer(workers, "workers")
    _integer(prefetch, "prefetch", 1)
    _integer(batch_size, "batch_size", 1)
    dataset = DecisionStream(
        root,
        stream_id=stream_id,
        cache=cache,
        cache_bytes=cache_bytes,
        shuffle=shuffle,
        seed=seed,
        epoch=epoch,
        rank=rank,
        world_size=world_size,
    )
    options = dict(prefetch_factor=prefetch, multiprocessing_context="spawn") if workers else {}
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=pin_memory,
        collate_fn=_collate,
        drop_last=False,
        generator=torch.Generator().manual_seed(seed % 2**63),
        **options,
    )
