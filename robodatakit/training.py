"""CPU imitation learning on audited RoboDataKit exports. PyTorch is opt-in."""

from contextlib import contextmanager
import json
import platform
import pickle
from pathlib import Path
import statistics

import numpy as np
import torch

from .audit import finite, natural
from .bc_models import build_model
from .reports import write_standalone
from .training_data import load_data, subset, fit_stats, Windows, SequenceReplay
from .training_eval import ChunkPolicy, offline_metrics, rollout, validate_rollout

DEFAULTS = dict(
    model="mlp",
    method="full",
    budget=None,
    history=4,
    horizon=6,
    width=32,
    latent_dim=8,
    kl_weight=0.01,
    diffusion_steps=8,
    replay="episode",
    batch_size=64,
    steps=600,
    log_every=50,
    lr=0.002,
    weight_decay=0.0001,
    grad_clip=1.0,
    seed=42,
    selection_seed=101,
    eval_seed=1234,
    rollout=False,
    rollout_seed=1729,
    trials=64,
)
FORMAT = "robodatakit.bc.v1"


def settings(options):
    if not isinstance(options, dict) or options.keys() - DEFAULTS.keys():
        raise ValueError(f"expected JSON options drawn from {list(DEFAULTS)}")
    cfg = {**DEFAULTS, **options}
    for key, default in DEFAULTS.items():
        value = cfg[key]
        if type(default) is int:
            low = 0 if key.endswith("seed") else 1
            if not natural(value) or not low <= value < 2**31:
                raise ValueError(f"invalid positive count or nonnegative seed: {key}")
        if type(default) is float and (
            not finite(value) or value < 0 or (key in ("lr", "grad_clip") and value == 0)
        ):
            raise ValueError(f"invalid {key}")
        if type(default) in (str, bool) and type(value) is not type(default):
            raise ValueError(f"invalid {key}")
    if cfg["model"] not in ("mlp", "transformer", "act", "diffusion") or cfg["width"] % 4:
        raise ValueError("expected mlp, transformer, act or diffusion and width divisible by four")
    if cfg["diffusion_steps"] < 2 or cfg["replay"] not in ("episode", "frame", "shuffle"):
        raise ValueError("invalid replay mode or diffusion step count")
    return cfg


@contextmanager
def cpu_run():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(threads)


def _new_output(root, output):
    path = Path(output)
    if path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("choose a new output directory outside the input dataset")
    path.mkdir(parents=True, exist_ok=False)
    return path


def _model(cfg, stats):
    return build_model(
        cfg["model"],
        len(stats["q_mean"]),
        len(stats["u_mean"]),
        cfg["history"],
        cfg["horizon"],
        cfg["width"],
        cfg["latent_dim"],
        cfg["kl_weight"],
        cfg["diffusion_steps"],
    )


def _load(path, data):
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, RuntimeError, pickle.UnpicklingError, IndexError) as exc:
        raise ValueError("checkpoint could not be loaded as weights") from exc
    if (
        not isinstance(saved, dict)
        or saved.get("format") != FORMAT
        or saved.get("digest") != data.digest
    ):
        raise ValueError("checkpoint format or input dataset fingerprint differs")
    cfg = settings(saved["config"])
    ids, episodes = subset(data, cfg)
    if saved["train_ids"] != ids or saved["validation_ids"] != data.val_ids:
        raise ValueError("checkpoint split or sampling order changed")
    stats = fit_stats(episodes)
    if any(not torch.equal(v, saved["stats"][k]) for k, v in stats.items()):
        raise ValueError("checkpoint normalization differs")
    if not saved["trace"] or saved["step"] != saved["trace"][-1]["step"]:
        raise ValueError("incomplete checkpoint")
    return saved


def _save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _one(data, cfg, folder, saved=None, evaluate=False):
    ids, selected = subset(data, cfg)
    validate_rollout(data, cfg)
    stats = fit_stats(selected)
    history, horizon = cfg["history"], cfg["horizon"]
    train = Windows(selected, stats, history, horizon)
    val = Windows(data.validation, stats, history, horizon)
    sampler = SequenceReplay(train, cfg["replay"], cfg["seed"] + 1)
    torch.random.default_generator.manual_seed(cfg["seed"])
    model = _model(cfg, stats)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    trace, start = [], 0
    if saved is not None:
        model.load_state_dict(saved["model"])
        start, trace = saved["step"], list(saved["trace"])
        if not evaluate:
            opt.load_state_dict(saved["optimizer"])
            sampler.load_state_dict(saved["replay"])
            torch.random.set_rng_state(saved["rng"])
            if start != 1 and start % cfg["log_every"]:
                trace.pop()  # A prior run may have stopped between scheduled log steps.

    def metrics():
        return offline_metrics(model, val, stats, data.scale, cfg["eval_seed"])

    if evaluate:
        scores = metrics()
    else:
        model.train()
        with (folder / "history.jsonl").open("x", encoding="utf-8") as log:
            for row in trace:
                print(json.dumps(row, allow_nan=False), file=log)
            for step in range(start + 1, cfg["steps"] + 1):
                idx = sampler.draw(cfg["batch_size"])
                opt.zero_grad(set_to_none=True)
                loss = model.loss(*train.batch(idx))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite training loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg["grad_clip"], error_if_nonfinite=True
                )
                opt.step()
                if step not in (1, cfg["steps"]) and step % cfg["log_every"]:
                    continue
                scores = metrics()
                row = dict(
                    step=step, loss=loss.item(), **{k: scores[k] for k in ("mae", "nmae", "chunk_nmae")}
                )
                trace.append(row)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                _save(
                    folder / "latest.pt",
                    dict(
                        format=FORMAT,
                        digest=data.digest,
                        config=cfg,
                        step=step,
                        train_ids=ids,
                        validation_ids=data.val_ids,
                        stats=stats,
                        trace=trace,
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        rng=torch.random.get_rng_state(),
                        replay=sampler.state_dict(),
                    ),
                )
    return dict(
        name=folder.name,
        model=cfg["model"],
        method=cfg["method"],
        budget=len(ids),
        seed=cfg["seed"],
        steps=trace[-1]["step"],
        frames=len(train),
        val_frames=len(val),
        history=history,
        horizon=horizon,
        params=sum(p.numel() for p in model.parameters()),
        trace=trace,
        metrics=scores,
        rollout=rollout(model, stats, data, cfg),
        train_ids=ids,
        config=cfg,
    )


def _summary(runs):
    groups = {}
    for r in runs:
        key = json.dumps({k: v for k, v in r["config"].items() if k != "seed"}, sort_keys=True)
        groups.setdefault(key, []).append(r)
    out = []
    for key, group in groups.items():
        columns = {k: [r["metrics"][k] for r in group] for k in ("mae", "nmae", "chunk_nmae")}
        if group[0]["rollout"]:
            for k in ("in_domain", "shifted"):
                columns[k] = [r["rollout"][k]["rate"] for r in group]
        out.append(
            dict(
                config=json.loads(key),
                budget=group[0]["budget"],
                seeds=[r["seed"] for r in group],
                metrics={
                    k: dict(mean=statistics.mean(x), sd=statistics.stdev(x) if len(x) > 1 else None)
                    for k, x in columns.items()
                },
            )
        )
    return out


def _report(root, output, data, runs, title, note):
    report = dict(
        title=title,
        note=note,
        action_names=data.names,
        scale=data.scale,
        validation_ids=data.val_ids,
        runs=runs,
        summary=_summary(runs),
        schema=data.schema,
        digest=data.digest,
        environment=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            device="cpu",
            threads=1,
        ),
    )
    write_standalone(
        report,
        root,
        output / "report.json",
        output / "report.html",
        "training.html",
        "___TRAINING_JSON___",
    )
    return report


def train_run(root, output, config=None, *, resume=None):
    """Resume a trusted local checkpoint in a NEW directory. Only the total step budget may change."""
    with cpu_run():
        data = load_data(root)
        saved = _load(resume, data) if resume is not None else None
        config = {} if config is None else config
        if not isinstance(config, dict):
            raise ValueError("config must be a JSON object")
        cfg = settings({**(saved["config"] if saved else {}), **config})
        if saved and (
            cfg["steps"] <= saved["step"]
            or any(cfg[k] != v for k, v in saved["config"].items() if k != "steps")
        ):
            raise ValueError("resume only permits increasing the number of completed steps")
        subset(data, cfg)
        validate_rollout(data, cfg)
        folder = _new_output(root, output)
        run = _one(data, cfg, folder, saved)
        return _report(
            root, folder, data, [run], "Behavior cloning", "Fixed validation set · Final policy"
        )


def load_policy(root, checkpoint):
    """Check the original audited split before reusing a trusted checkpoint for CPU inference."""
    with cpu_run():
        saved = _load(checkpoint, load_data(root))
        cfg, stats = saved["config"], saved["stats"]
        model = _model(cfg, stats)
        model.load_state_dict(saved["model"])
        return ChunkPolicy(model, stats, cfg["history"], cfg["eval_seed"])


def evaluate_checkpoint(root, output, checkpoint):
    """Recompute validation and optional closed-loop scores without updating model parameters."""
    with cpu_run():
        data = load_data(root)
        saved = _load(checkpoint, data)
        folder = _new_output(root, output)
        run = _one(data, saved["config"], folder, saved, evaluate=True)
        return _report(
            root,
            folder,
            data,
            [run],
            "Checkpoint evaluation",
            "Validation metrics recomputed from saved weights.",
        )


def _expand(plan, data):
    if not isinstance(plan, dict) or plan.keys() - {"seeds", "cases", "common", "title", "note"}:
        raise ValueError("plan must contain seeds and cases, optional common, title and note")
    seeds, cases, common = plan.get("seeds"), plan.get("cases"), plan.get("common", {})
    if (
        not isinstance(seeds, list)
        or not seeds
        or not all(natural(s) for s in seeds)
        or len(set(seeds)) != len(seeds)
        or not isinstance(cases, list)
        or not cases
        or not isinstance(common, dict)
        or "seed" in common
        or any(not isinstance(plan.get(k, ""), str) for k in ("title", "note"))
    ):
        raise ValueError("use nonempty cases, unique seeds, a common options object and text labels")
    configs = []
    for case in cases:
        if not isinstance(case, dict) or "seed" in case:
            raise ValueError("use one global seeds list for paired experiments")
        for seed in seeds:
            cfg = settings({**common, **case, "seed": seed})
            ids, _ = subset(data, cfg)
            cfg["budget"] = len(ids)
            validate_rollout(data, cfg)
            if cfg in configs:
                raise ValueError("duplicate run")
            configs.append(cfg)
    if len({(c["rollout"], c["rollout_seed"], c["trials"], c["eval_seed"]) for c in configs}) != 1:
        raise ValueError("use paired evaluation seeds, rollout mode and trial counts across cases")
    return configs


def benchmark(root, output, plan):
    """Evaluate all specified cases on one frozen physical validation split."""
    with cpu_run():
        data = load_data(root)
        configs = _expand(plan, data)
        folder = _new_output(root, output)
        runs = []
        for i, cfg in enumerate(configs, 1):
            tag = (
                f"{i:03d}-{cfg['model']}-{cfg['method']}-{cfg['budget'] or len(data.ids)}-s{cfg['seed']}"
            )
            dest = folder / tag
            dest.mkdir()
            runs.append(_one(data, cfg, dest))
        return _report(
            root,
            folder,
            data,
            runs,
            plan.get("title", "Behavior cloning comparison"),
            plan.get("note", ""),
        )
