"""Run matched visual imitation experiments, then reload policies for audited evaluation."""

import hashlib
import json
import platform
from importlib.metadata import version
import pickle

import numpy as np
import torch

from .audit import natural, finite
from .reports import write_standalone
from .training import cpu_run, _new_output, _save
from .training_data import fit_stats, Windows, SequenceReplay
from .vision_models import VisualPolicy, build_encoder
from .vision_features import prepare_features, anchor_features, encode, standardize
from .vision_corpus import read_corpus
from .vision_inference import VisionController, measure

FORMAT = "robodatakit.visual.v1"
DEFAULTS = dict(
    encoder="resnet_tiny",
    model="act",
    fusion="concat",
    views=None,
    history=3,
    horizon=4,
    width=32,
    lr=0.001,
    steps=700,
    batch_size=64,
    warmup=200,
    anchor=False,
    seed=42,
    encoder_seed=13,
    eval_seed=1234,
    replay="episode",
    diffusion_steps=8,
    kl_weight=0.01,
)


def settings(options, meta):
    if not isinstance(options, dict) or options.keys() - DEFAULTS.keys():
        raise ValueError(f"unknown options; use {list(DEFAULTS)}")
    c = {**DEFAULTS, **options}
    for k, v in DEFAULTS.items():
        if type(v) is int and (
            not natural(c[k]) or c[k] >= 2**31 or (not k.endswith("seed") and k != "warmup" and c[k] < 1)
        ):
            raise ValueError(f"invalid count or seed {k}")
    if (
        c["fusion"] not in ("state", "concat", "attention")
        or c["model"] not in ("mlp", "transformer", "act", "diffusion")
        or c["replay"] not in ("episode", "frame", "shuffle")
        or c["width"] % 4
        or c["diffusion_steps"] < 2
        or not finite(c["lr"])
        or c["lr"] <= 0
        or not finite(c["kl_weight"])
        or c["kl_weight"] < 0
        or type(c["anchor"]) is not bool
    ):
        raise ValueError("invalid visual policy options")
    if c["fusion"] == "state":
        c.update(encoder="none", views=[], warmup=0, anchor=False)
    else:
        if c["encoder"] not in ("resnet_tiny", "vit_tiny", "resnet18", "vit_b_16"):
            raise ValueError("unsupported image encoder")
        if c["encoder"] in ("resnet18", "vit_b_16") and c["warmup"]:
            raise ValueError("use warmup=0 with a local pretrained backbone")
        if c["encoder"] == "vit_tiny" and meta["size"] % 16:
            raise ValueError("vit_tiny needs images divisible by 16")
        v = c["views"]
        if v is None:
            v = list(range(len(meta["cameras"])))
        if (
            not isinstance(v, list)
            or not v
            or not all(natural(x) and x < len(meta["cameras"]) for x in v)
            or len(v) != len(set(v))
        ):
            raise ValueError("views must be ordered, distinct camera indices")
        c["views"] = v
    return c


def _build(cfg, data, encoder):
    f = encoder.out_dim * (1 + int(cfg["anchor"])) if encoder is not None else 1
    return VisualPolicy(
        f,
        max(1, len(cfg["views"])),
        len(data.meta["states"]),
        len(data.meta["actions"]),
        cfg["history"],
        cfg["horizon"],
        model=cfg["model"],
        width=cfg["width"],
        fusion=cfg["fusion"],
        diffusion_steps=cfg["diffusion_steps"],
        kl_weight=cfg["kl_weight"],
    )


def _fit(model, cfg, train, features, *, replay=None):
    if replay is None:
        replay = SequenceReplay(train, cfg["replay"], cfg["seed"] + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    trace = []
    model.train()
    for step in range(1, cfg["steps"] + 1):
        idx = replay.draw(cfg["batch_size"])
        past, future, valid = train.indices(idx)
        x = None if features is None else features[past]
        target = train.u[future].masked_fill(~valid[..., None], 0.0)
        loss = model.loss(train.q[past], x, target, valid)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 50 == 0 or step == cfg["steps"]:
            trace.append(dict(step=step, loss=loss.item()))
    return trace


def _check_domain(data, trials, trial_seed):
    if not natural(trials) or not natural(trial_seed) or trial_seed < 1_000_000:
        raise ValueError("use nonnegative trial count and fresh simulation seeds >=1000000")
    m = data.meta
    if m["kind"] == "lerobot":
        if trials:
            raise ValueError("physical demonstrations support offline validation only")
        return
    from . import grasp as g

    if (
        m["scene"] != hashlib.sha256(g.XML.encode()).hexdigest()
        or m["cameras"] != list(g.CAMERAS)
        or m["states"] != [*g.STATE_NAMES, "phase"]
        or m["actions"] != list(g.ACTION_NAMES)
        or m["horizon"] != g.HORIZON
        or m["fps"] != g.FPS
        or m["lift"] != g.LIFT
        or m["hold_steps"] != g.HOLD_STEPS
        or max(m["train_ids"] + m["validation_ids"]) >= 1_000_000
    ):
        raise ValueError("simulation schema, scene or seed split changed")


def _report(data, runs, title, root, out, trials, trial_seed, controls=None):
    # Every offline replay shows the same first validation episode. Store its pixels just once.
    if data.meta["kind"] == "lerobot":
        for r in runs[1:]:
            r["offline"]["images"] = None
    report = dict(
        title=title,
        meta=data.meta,
        digest=data.digest,
        train_frames=len(data.images),
        validation_frames=len(data.val_images),
        runs=runs,
        controls=controls,
        trials=trials,
        trial_seed=trial_seed,
        environment=dict(
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
            device="cpu",
            mujoco=version("mujoco") if trials else None,
            torchvision=version("torchvision")
            if any(r["config"]["encoder"] in ("resnet18", "vit_b_16") for r in runs)
            else None,
        ),
    )
    write_standalone(
        report, root, out / "report.json", out / "report.html", "vision.html", "___VISION_JSON___"
    )
    return report


def _job(controller, data, feature_val, val, record, trials, trial_seed):
    return {**record, **measure(data, val, feature_val, controller, trials, trial_seed)}


def _weight_digest(path):
    if path is None:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_visual(root, output, plan, *, weights=None):
    with cpu_run():
        data = read_corpus(root)
        if not isinstance(plan, dict) or plan.keys() - {
            "title",
            "common",
            "cases",
            "trials",
            "trial_seed",
        }:
            raise ValueError("use title, common, cases, trials, trial_seed")
        trials, trial_seed = plan.get("trials", 0), plan.get("trial_seed", 2000000)
        _check_domain(data, trials, trial_seed)
        common = plan.get("common", {})
        cases = plan.get("cases")
        title = plan.get("title", "Visual policy evaluation")
        if (
            not isinstance(title, str)
            or not isinstance(common, dict)
            or not isinstance(cases, list)
            or not cases
            or not all(isinstance(c, dict) for c in cases)
        ):
            raise ValueError("expected named visual cases")
        configs = [settings({**common, **case}, data.meta) for case in cases]
        if len({json.dumps(c, sort_keys=True) for c in configs}) != len(configs):
            raise ValueError("duplicate visual configuration")
        weights = weights or {}
        for c in configs:
            if c["encoder"] in ("resnet18", "vit_b_16") and not weights.get(c["encoder"]):
                raise ValueError("provide local torchvision weights for large encoders")
        out = _new_output(root, output)
        stats = fit_stats(data.train)
        results = []
        key = cache = None
        for i, cfg in enumerate(configs, 1):
            train = Windows(data.train, stats, cfg["history"], cfg["horizon"])
            val = Windows(data.validation, stats, cfg["history"], cfg["horizon"])
            next_key = (cfg["encoder"], tuple(cfg["views"]), cfg["warmup"], cfg["encoder_seed"])
            if next_key != key:
                cache = prepare_features(cfg, data, train, weights.get(cfg["encoder"]))
                key = next_key
            encoder, norm, x, y, warm = cache
            torch.random.default_generator.manual_seed(cfg["seed"])
            model = _build(cfg, data, encoder)
            trace = _fit(model, cfg, train, anchor_features(x, train, cfg["anchor"]))
            name = f"{i:02d}-{cfg['encoder']}-{cfg['model']}-{cfg['fusion']}"
            record = dict(
                name=name,
                config=cfg,
                trace=trace,
                warmup_trace=warm,
                external_weights_sha256=_weight_digest(weights.get(cfg["encoder"])),
                params=sum(p.numel() for p in model.parameters()),
            )
            _save(
                out / (name + ".pt"),
                dict(
                    format=FORMAT,
                    digest=data.digest,
                    record=record,
                    stats=stats,
                    norm=norm,
                    encoder=None if encoder is None else encoder.state_dict(),
                    model=model.state_dict(),
                    trials=trials,
                    trial_seed=trial_seed,
                ),
            )
            controller = VisionController(model, encoder, norm, stats, cfg, data.meta)
            result = _job(
                controller, data, anchor_features(y, val, cfg["anchor"]), val, record, trials, trial_seed
            )
            results.append(result)
            with (out / "progress.jsonl").open("a", encoding="utf-8") as f:
                simple = {**record, "metrics": result["metrics"]}
                if result["rollout"]:
                    simple["successes"] = {k: v["successes"] for k, v in result["rollout"].items()}
                print(json.dumps(simple, allow_nan=False), file=f)
        controls = None
        if trials:
            from .vision_rollout import evaluate_grasp

            controls = {
                k: evaluate_grasp(k, size=data.meta["size"], trials=trials, seed=trial_seed)
                for k in ("expert", "open")
            }
        return _report(data, results, title, root, out, trials, trial_seed, controls)


def _restore(data, path):
    try:
        ck = torch.load(path, weights_only=True, map_location="cpu")
    except (pickle.UnpicklingError, EOFError, IndexError, RuntimeError) as exc:
        raise ValueError("unreadable vision checkpoint") from exc
    if not isinstance(ck, dict) or ck.get("format") != FORMAT or ck.get("digest") != data.digest:
        raise ValueError("checkpoint format or dataset fingerprint differs")
    cfg = settings(ck["record"]["config"], data.meta)
    encoder = None
    if cfg["fusion"] != "state":
        encoder = build_encoder(cfg["encoder"], size=data.meta["size"])
        encoder.load_state_dict(ck["encoder"])
        encoder.eval().requires_grad_(False)
    model = _build(cfg, data, encoder)
    model.load_state_dict(ck["model"])
    return VisionController(model, encoder, ck["norm"], ck["stats"], cfg, data.meta), ck


def load_visual_policy(root, checkpoint):
    """Call reset() before each episode. Supply raw state and uint8 RGB in manifest order."""
    with cpu_run():
        return _restore(read_corpus(root), checkpoint)[0]


def evaluate_visual(root, output, checkpoint, *, trials=None, trial_seed=None):
    with cpu_run():
        data = read_corpus(root)
        controller, ck = _restore(data, checkpoint)
        cfg = controller.cfg
        trials = ck["trials"] if trials is None else trials
        trial_seed = ck["trial_seed"] if trial_seed is None else trial_seed
        _check_domain(data, trials, trial_seed)
        dest = _new_output(root, output)
        val = Windows(data.validation, controller.stats, cfg["history"], cfg["horizon"])
        y = None
        if controller.encoder is not None:
            y = standardize(encode(controller.encoder, data.val_images, cfg["views"]), controller.norm)
        result = _job(
            controller,
            data,
            anchor_features(y, val, cfg["anchor"]),
            val,
            ck["record"],
            trials,
            trial_seed,
        )
        return _report(data, [result], "Visual policy reevaluation", root, dest, trials, trial_seed)
