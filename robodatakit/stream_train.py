"""Train chunk policies on pinned WebDataset streams with one process per device."""

from contextlib import contextmanager
from datetime import timedelta
import hashlib
import math
import os
from pathlib import Path
import pickle
from time import perf_counter

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from .batch_store import _encode, atomic_json, digest
from .bc_models import build_model

FORMAT = "robodatakit.stream-training/1"


class StreamPolicy(nn.Module):
    """Fuse the current synchronized camera views with the last state in a causal history."""

    def __init__(self, schema, model):
        super().__init__()
        self.views = len(schema["cameras"])
        if self.views:
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 8, 5, 2, 2),
                nn.GELU(),
                nn.Conv2d(8, 16, 3, 2, 1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(),
                nn.Linear(64, 16),
            )
        self.head = build_model(
            model,
            schema["state_dim"] + 16 * self.views,
            schema["action_dim"],
            schema["history"],
            schema["horizon"],
        )

    def _fuse(self, state, rgb):
        if not self.views:
            return state
        # A single shared encoder preserves camera order. Only the current step has pixels.
        features = self.encoder(rgb.flatten(0, 1).float() / 255).reshape(len(state), 1, -1)
        return torch.cat((state, nn.functional.pad(features, (0, 0, state.size(1) - 1, 0))), dim=-1)

    def predict(self, state, rgb=None):
        """Predict normalized action chunks from normalized history and optional uint8 views."""
        return self.head.predict(self._fuse(state, rgb))

    def forward(self, batch):
        """Sum window losses. Even an exhausted rank participates in gradient synchronization."""
        if batch is None:
            return sum(p.flatten()[0] * 0 for p in self.parameters())
        obs = self._fuse(batch["state"], batch.get("rgb"))
        valid = batch["valid"]
        lengths = valid.sum(dim=1)
        # The existing chunk losses average over valid action scalars. Group equal lengths
        # so each window has equal weight, including short windows near a reset.
        total = 0
        for length in lengths.unique():
            rows = lengths == length
            chunk = obs[rows]
            total = total + len(chunk) * self.head.loss(chunk, batch["action"][rows], valid[rows])
        return total


@contextmanager
def _group(request):
    if request not in ("auto", "cuda", "cpu"):
        raise ValueError("device must be auto, cuda or cpu")
    cuda = request == "cuda" or (request == "auto" and torch.cuda.is_available())
    if cuda:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if not 0 <= local_rank < torch.cuda.device_count():
            raise ValueError("each local rank requires an available CUDA device")
        torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank) if cuda else torch.device("cpu")
    owned = not dist.is_initialized() and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if owned:
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=10))
    try:
        rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        with torch.random.fork_rng(devices=[device.index] if cuda else []):
            yield rank, world, device
    finally:
        if owned:
            dist.destroy_process_group()


def _seed(seed, device):
    torch.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)


@contextmanager
def _guard(world, device):
    """Propagate local I/O errors before another rank can enter the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    if world > 1:
        failed = torch.tensor(int(error is not None), device=device)
        dist.all_reduce(failed)
        if failed.item() and error is None:
            raise RuntimeError("another rank failed during stream training")
    if error is not None:
        raise error


def _gather(value, world):
    if world == 1:
        return [value]
    rows = [torch.empty_like(value) for _ in range(world)]
    dist.all_gather(rows, value)
    return rows


def _epoch(policy, optimizer, loader, world, device, epoch, track=False):
    order = hashlib.sha256() if track else None
    started = perf_counter()
    n = steps = 0
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    with _guard(world, device):
        batches = iter(loader)
    while True:
        with _guard(world, device):
            raw = next(batches, None)
            if order is not None and raw is not None:
                # Brackets preserve batch boundaries, even when the same indices arrive in order.
                order.update(_encode(raw["index"].tolist()))
            batch = (
                None
                if raw is None
                else {
                    key: raw[key].to(device, non_blocking=True)
                    for key in ("state", "action", "valid", "rgb")
                    if key in raw
                }
            )
        count = 0 if batch is None else len(batch["state"])
        total = torch.tensor(count, device=device)
        if world > 1:
            dist.all_reduce(total)
        if total.item() == 0:
            break
        optimizer.zero_grad(set_to_none=True)
        cost = policy(batch)
        # DDP divides the sum of gradients by world size, even when a rank is empty.
        (cost * (world / total)).backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_sum += cost.detach()
        n += count
        steps += 1

    elapsed = perf_counter() - started
    local = loss_sum.new_tensor([n, loss_sum.item(), elapsed])
    summary = torch.stack(_gather(local, world)).tolist()
    counts = [int(row[0]) for row in summary]
    samples = sum(counts)
    if samples != loader.dataset.manifest["samples"]:
        raise ValueError("epoch sample count differs from the pinned manifest")
    loss = sum(row[1] for row in summary) / samples
    if not math.isfinite(loss):
        raise FloatingPointError("nonfinite stream loss")
    seconds = max(row[2] for row in summary)
    row = dict(
        epoch=epoch,
        samples=samples,
        samples_per_rank=counts,
        loss_per_rank=[row[1] / row[0] if row[0] else None for row in summary],
        steps=steps,
        loss=loss,
        seconds=seconds,
        samples_per_second=samples / seconds,
    )
    if order is not None:
        tag = torch.tensor(list(order.digest()), dtype=torch.uint8, device=device)
        row["order_sha256"] = [bytes(t.tolist()).hex() for t in _gather(tag, world)]
    return row


def _restore(resume, identity, policy, optimizer, epochs, track=False):
    if resume is None:
        return [], None
    checksum = None
    try:
        with Path(resume).open("rb") as source:
            # DDP broadcasts model parameters, but each rank restores its own optimizer.
            if track or identity["world_size"] > 1:
                from .experiment_record import stream_sha256

                checksum = stream_sha256(source)
                source.seek(0)
            saved = torch.load(source, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError, RuntimeError) as exc:
        raise ValueError("cannot read a stream checkpoint") from exc
    if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in identity.items()):
        raise ValueError("stream, model or sampling configuration differs from the checkpoint")
    history = saved.get("history")
    if (
        not isinstance(history, list)
        or not history
        or saved.get("epochs") != len(history)
        or any(not isinstance(row, dict) or row.get("epoch") != i for i, row in enumerate(history, 1))
        or not {"model", "optimizer"} <= saved.keys()
    ):
        raise ValueError("incomplete epoch checkpoint")
    if epochs <= len(history):
        raise ValueError("resume requires a higher total epoch count")
    policy.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    return history, checksum


def _save(path, report, policy, optimizer):
    temporary = path / "latest.tmp"
    torch.save(dict(report, model=policy.state_dict(), optimizer=optimizer.state_dict()), temporary)
    temporary.replace(path / "latest.pt")
    atomic_json(path / "report.json", report)


def train_stream(
    root,
    output,
    *,
    stream_id=None,
    cache=None,
    cache_bytes=0,
    workers=0,
    prefetch=2,
    shuffle=128,
    batch_size=32,
    seed=0,
    epochs=1,
    model="mlp",
    device="auto",
    lr=0.001,
    resume=None,
    tracking=None,
):
    """Train through a total epoch budget. Each invocation writes to a fresh rank-zero directory."""
    from .streaming import make_loader
    from .experiment import Experiment, tracking_options

    tracking = tracking_options(**(tracking or {}))

    if type(epochs) is not int or epochs < 1 or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("expected a positive epoch count and a nonnegative 31-bit seed")
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("expected a positive finite learning rate")
    if str(output).startswith("s3://"):
        raise ValueError("choose a local training output directory")
    output = Path(output)
    if not str(root).startswith("s3://") and output.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("choose an output directory outside the input stream")
    if tracking and tracking["mlflow"] is not None and not str(root).startswith("s3://"):
        if Path(tracking["mlflow"]).resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("choose an MLflow store outside the input stream")
    config = dict(model=model, batch_size=batch_size, seed=seed, workers=workers, shuffle=shuffle, lr=lr)
    with _group(device) as (rank, world, target):
        cuda = target.type == "cuda"
        options = dict(
            stream_id=stream_id,
            cache=cache,
            cache_bytes=cache_bytes,
            workers=workers,
            prefetch=prefetch,
            shuffle=shuffle,
            batch_size=batch_size,
            seed=seed,
            rank=rank,
            world_size=world,
            pin_memory=cuda,
        )
        with _guard(world, target):
            loader = make_loader(root, epoch=0, **options)
            manifest = loader.dataset.manifest
            options["stream_id"] = manifest["id"]
            identity = dict(
                format=FORMAT,
                stream_id=manifest["id"],
                version=manifest["version"],
                schema=manifest["schema"],
                stats=manifest["stats"],
                config=config,
                world_size=world,
            )
            _seed(seed, target)
            policy = StreamPolicy(manifest["schema"], model).to(target)
            optimizer = torch.optim.AdamW(policy.parameters(), lr=lr)
            history, checkpoint = _restore(
                resume, identity, policy, optimizer, epochs, tracking is not None
            )
        if world > 1:
            signature = digest(
                dict(
                    identity,
                    epochs=epochs,
                    checkpoint=checkpoint,
                    tracking={k: str(v) for k, v in (tracking or {}).items()},
                )
            )
            tag = torch.tensor(list(bytes.fromhex(signature)), device=target)
            if any(not torch.equal(t, tag) for t in _gather(tag, world)):
                raise ValueError("ranks disagree on the stream, checkpoint or training configuration")
        with _guard(world, target):
            if rank == 0:
                output.mkdir(parents=True, exist_ok=False)
        network = (
            DistributedDataParallel(policy, device_ids=[target.index] if cuda else None)
            if world > 1
            else policy
        )
        experiment = Experiment(output, tracking) if tracking and rank == 0 else None
        try:
            if tracking:
                with _guard(world, target):
                    if experiment is not None:
                        experiment.start(
                            identity,
                            epochs=epochs,
                            prefetch=prefetch,
                            device=target.type,
                            backend=dist.get_backend() if world > 1 else "single",
                            parent=checkpoint,
                        )
            for epoch in range(len(history), epochs):
                if epoch:
                    with _guard(world, target):
                        loader = make_loader(root, epoch=epoch, **options)
                _seed(seed + 1 + epoch * world + rank, target)
                history.append(
                    _epoch(network, optimizer, loader, world, target, epoch + 1, tracking is not None)
                )
                with _guard(world, target):
                    if rank == 0:
                        report = dict(
                            identity,
                            backend=dist.get_backend() if world > 1 else "single",
                            device=target.type,
                            epochs=epoch + 1,
                            steps=sum(r["steps"] for r in history),
                            history=history,
                        )
                        _save(output, report, policy, optimizer)
                        if experiment is not None:
                            experiment.log(history[-1])
            if tracking:
                with _guard(world, target):
                    if experiment is not None:
                        experiment.complete(report, policy)
        except BaseException:
            if experiment is not None:
                experiment.fail()
            raise
        return report if rank == 0 else None
