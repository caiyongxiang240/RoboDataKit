"""Fit, verify and replay low-rank adapters on a versioned visual corpus."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import torch

from .vision_corpus import _digest, read_corpus
from .vla_data import Windows, decode, inputs, labels, schema
from .vla_lora import inject


def fingerprint(backend, source):
    if backend == "reference":
        if source is not None:
            raise ValueError("the CPU reference uses built-in features")
        return "reference-v1"
    if backend not in ("openvla", "smolvla") or not source or not Path(source).is_dir():
        raise ValueError("provide a local base checkpoint directory for openvla or smolvla")
    root = Path(source)
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix in {".safetensors", ".json", ".py", ".txt", ".model"}
        and not {".cache", ".git"} & set(p.relative_to(root).parts)
    ]
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("no safetensors weights found in the checkpoint")
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(json.dumps([path.relative_to(root).as_posix(), path.stat().st_size]).encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _initialize(config, source, device, trust_remote_code):
    kind, spec = config["backend"], config["schema"]
    digest = fingerprint(kind, source)
    if config.setdefault("base", digest) != digest:
        raise ValueError("base checkpoint fingerprint changed")
    options = dict(
        cameras=tuple(spec["cameras"]),
        state_dim=len(spec["states"]),
        action_dim=len(spec["actions"]),
        horizon=spec["horizon"],
    )
    torch.manual_seed(config["seed"])
    if kind == "reference":
        from .vla_reference import Backend

        backend = Backend(device, **options)
    elif kind == "openvla":
        from .vla_open import load

        backend = load(source, device, trust_remote_code=trust_remote_code, **options)
    else:
        from .vla_smol import load

        backend = load(source, device, **options)
    params = inject(backend.model, backend.targets, config["rank"], config["alpha"])
    return backend, params


def _version(config, arrays):
    payload = json.dumps(config, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return _digest({**arrays, "metadata": np.array(payload)})


def _save(output, config, params):
    arrays = {k: p.detach().cpu().numpy() for k, p in params.items()}
    if any(not np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError("nonfinite adapter weights")
    report = dict(config, version=_version(config, arrays))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        np.savez(stage / "adapter.npz", **arrays)
        (stage / "adapter.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return report


class Policy:
    """Decode a fresh action chunk, then execute only the first command."""

    def __init__(self, backend, report, device):
        self.backend, self.report, self.device = backend, report, device
        self.spec = report["schema"]
        self.backend.model.eval()

    def reset(self, offset=0):
        """Start paired trials with the same sequence of policy noise."""
        torch.manual_seed(self.report["seed"] + offset)

    @torch.no_grad()
    def predict(self, images, state, instruction):
        batch = inputs(
            np.asarray(images)[None],
            np.asarray(state, dtype=np.float32)[None],
            [instruction],
            self.spec,
            self.device,
        )
        return decode(self.backend.predict(batch), self.spec, 1)[0]


def load_policy(adapter, *, source=None, device="cpu", trust_remote_code=False):
    root = Path(adapter)
    config = json.loads((root / "adapter.json").read_text(encoding="utf-8"))
    version = config.pop("version")
    with np.load(root / "adapter.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    if "base" not in config or config.get("format") != 1 or _version(config, arrays) != version:
        raise ValueError("adapter configuration or weights changed")
    backend, params = _initialize(config, source, device, trust_remote_code)
    if set(arrays) != set(params):
        raise ValueError("adapter targets differ from the base model")
    with torch.no_grad():
        for name, p in params.items():
            a = arrays[name]
            if a.shape != tuple(p.shape) or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"invalid adapter factor {name}")
            p.copy_(torch.from_numpy(a))
    return Policy(backend, dict(config, version=version), device)


@torch.no_grad()
def _measure(backend, data, config, device):
    backend.model.eval()
    torch.manual_seed(config["seed"])
    batch_size = config["batch_size"]
    n = len(data.rows)
    indices = np.linspace(0, n - 1, min(n, config["validation_limit"] or n), dtype=int)
    errors = []
    for start in range(0, len(indices), batch_size):
        batch, target = data.batch(indices[start : start + batch_size], device)
        prediction = decode(backend.predict(batch), data.spec, len(target))
        errors.append(np.abs(prediction - target))
    error = np.concatenate(errors).astype(float)
    return dict(
        windows=len(error),
        available=n,
        mae_by_action=error.mean((0, 1)).tolist(),
        first_mae_by_action=error[:, 0].mean(0).tolist(),
    )


def train(
    dataset,
    output,
    *,
    backend,
    prompts=None,
    source=None,
    cameras=None,
    horizon=1,
    rank=4,
    alpha=4.0,
    steps=100,
    batch_size=4,
    lr=0.001,
    seed=17,
    device="cpu",
    trust_remote_code=False,
    validation_limit=None,
):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a new adapter directory")
    if any(output.resolve().is_relative_to(Path(p).resolve()) for p in (source, dataset) if p):
        raise ValueError("store the adapter outside the corpus and base checkpoint")
    if (
        any(type(v) is not int or v < 1 for v in (steps, batch_size, rank))
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or (validation_limit is not None and (type(validation_limit) is not int or validation_limit < 1))
        or any(not math.isfinite(x) or x <= 0 for x in (lr, alpha))
    ):
        raise ValueError("invalid optimization settings, seed or validation limit")
    corpus = read_corpus(dataset)
    spec = schema(corpus, cameras, horizon)
    if prompts is None:
        prompts = corpus.meta.get("instructions")
        if prompts is None:
            raise ValueError("supply --instruction or --instructions for this corpus")
    mapping = labels(corpus.meta, prompts)
    training, validation = (Windows(corpus, spec, mapping, part) for part in ("train", "validation"))
    config = dict(
        format=1,
        backend=backend,
        schema=spec,
        corpus=corpus.digest,
        instructions=mapping,
        rank=rank,
        alpha=alpha,
        seed=seed,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        validation_limit=validation_limit,
        train_windows=len(training.rows),
        torch=str(torch.__version__),
        device=str(device),
    )
    model, params = _initialize(config, source, device, trust_remote_code)
    config.update(
        targets=list(model.targets),
        trainable=sum(p.numel() for p in params.values()),
        total=sum(p.numel() for p in model.model.parameters()),
    )
    config["before"] = _measure(model, validation, config, device)
    optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.0)
    # Keep frozen dropout and running statistics fixed. Gradients still flow through the adapters.
    model.model.eval()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(steps):
        indices = rng.integers(len(training.rows), size=batch_size)
        batch, _ = training.batch(indices, device, training=True)
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(batch)
        if loss.ndim or not torch.isfinite(loss):
            raise FloatingPointError("expected a finite scalar training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    if not any(torch.count_nonzero(p) for k, p in params.items() if k.endswith(".up")):
        raise ValueError("no low-rank update reached the selected projections")
    config["losses"] = losses
    config["after"] = _measure(model, validation, config, device)
    return _save(output, config, params)


def replay(policy, dataset, *, episode=0, frame=0, instruction=None):
    """Predict from one held-out decision and preserve the original action for comparison."""
    corpus = read_corpus(dataset)
    if corpus.digest != policy.report["corpus"]:
        raise ValueError("the validation corpus differs from the training run")
    if not 0 <= episode < len(corpus.validation) or not 0 <= frame < len(
        corpus.validation[episode]["u"]
    ):
        raise ValueError("choose an existing validation episode and frame")
    ident = corpus.meta["validation_ids"][episode]
    prompt = policy.report["instructions"][str(ident)] if instruction is None else instruction
    row = sum(len(ep["q"]) for ep in corpus.validation[:episode]) + frame
    views = [corpus.meta["cameras"].index(c) for c in policy.spec["cameras"]]
    ep = corpus.validation[episode]
    policy.reset()
    prediction = policy.predict(corpus.val_images[row, views], ep["q"][frame], prompt)
    return dict(
        version=policy.report["version"],
        episode_id=ident,
        frame=frame,
        instruction=prompt,
        actions=policy.spec["actions"],
        chunk=prediction.tolist(),
        target=ep["u"][frame].tolist(),
    )


def grasp_trials(policy, instruction, *, trials=20, seed=2_000_000):
    from . import grasp
    from .vision_rollout import evaluate_grasp

    spec = policy.spec
    if (
        spec["kind"] != "grasp"
        or spec["actions"] != list(grasp.ACTION_NAMES)
        or spec["states"] != [*grasp.STATE_NAMES, "phase"]
        or spec["fps"] != grasp.FPS
        or spec.get("task")
        != dict(
            scene=hashlib.sha256(grasp.XML.encode()).hexdigest(),
            horizon=grasp.HORIZON,
            lift=grasp.LIFT,
            hold_steps=grasp.HOLD_STEPS,
        )
    ):
        raise ValueError("expected a MuJoCo grasp adapter with the Cartesian command schema")
    views = [grasp.CAMERAS.index(c) for c in spec["cameras"]]

    class Controller:
        def reset(self):
            # Each scene gets a reproducible sequence of flow samples.
            policy.reset(self.index % trials)
            self.index += 1

        index = 0

        def __call__(self, state, images):
            return policy.predict(images[views], state, instruction)[0]

    results = evaluate_grasp(Controller(), size=spec["size"], trials=trials, seed=seed)
    return dict(version=policy.report["version"], instruction=instruction, seed=seed, suites=results)
