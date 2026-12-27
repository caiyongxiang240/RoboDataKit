"""Replicate each six-condition block with a shared visual initialization and fresh policies."""

import numpy as np
import torch

from .grasp import GraspEnv
from .study_data import CHUNK, treatment, validate_plan
from .study_stats import DOMAINS, VARIANTS
from .training import cpu_run
from .training_data import Windows, fit_stats
from .vision_corpus import read_corpus
from .vision_features import prepare_features
from .vision_inference import VisionController, measure
from .vision_rollout import _episode
from .visual import _build, _check_domain, _fit, settings


class PhaseReplay:
    """Half uniform, half from annotated starts. Draw identical random numbers in every arm."""

    def __init__(self, windows, priority, seed):
        self.w = windows
        self.priority = torch.tensor(priority)
        self.rng = torch.Generator().manual_seed(seed)

    def draw(self, count):
        w = self.w
        ep = torch.randint(len(w.lengths), (count,), generator=self.rng)
        offsets = torch.randint(int(w.lengths[0]), (count // 2,), generator=self.rng)
        label = torch.randint(len(self.priority), (count // 2,), generator=self.rng)
        return w.start[ep] + torch.cat((offsets, self.priority[label]))


def suite(env, controller, plan):
    trials = range(plan["trial_seed"], plan["trial_seed"] + plan["trials"])
    return {
        domain: [_episode(env, controller, i, domain == "shifted", capture=False)[0] for i in trials]
        for domain in DOMAINS
    }


def _block(data, plan, seed, env):
    runs = []
    audits = []
    cache = {}
    policy_seed, encoder_seed, replay_seed = [
        int(i) for i in np.random.SeedSequence(seed, spawn_key=(141,)).generate_state(3) % 2**31
    ]
    for variant in VARIANTS:
        dataset, info = treatment(data, plan, seed, variant)
        audits.append(info)
        stats = fit_stats(dataset.train)
        train = Windows(dataset.train, stats, 3, CHUNK)
        val = Windows(dataset.validation, stats, 3, CHUNK)
        # Warmup is image -> standardized action only. Neither q nor phase annotations enter.
        key = (info["images_sha256"], info["action_sha256"])
        cfg = settings(
            dict(
                steps=plan["steps"],
                batch_size=plan["batch_size"],
                warmup=plan["warmup"],
                history=3,
                horizon=CHUNK,
                seed=policy_seed,
                encoder_seed=encoder_seed,
                anchor=False,
            ),
            data.meta,
        )
        if key not in cache:
            cache[key] = prepare_features(cfg, dataset, train)
        encoder, norm, x, y, warm = cache[key]
        for name in plan["models"]:
            cfg = dict(cfg, model=name)
            torch.random.default_generator.manual_seed(policy_seed)
            model = _build(cfg, dataset, encoder)
            replay = PhaseReplay(train, info["priority"], replay_seed)
            trace = _fit(model, cfg, train, x, replay=replay)
            controller = VisionController(model, encoder, norm, stats, cfg, data.meta)
            metrics = measure(dataset, val, y, controller, 0, plan["trial_seed"])["metrics"]
            runs.append(
                dict(
                    seed=seed,
                    model=name,
                    variant=variant,
                    metrics=metrics,
                    trace=trace,
                    warmup_trace=warm,
                    rollout=suite(env, controller, plan),
                )
            )
    return dict(
        seed=seed,
        policy_seed=policy_seed,
        encoder_seed=encoder_seed,
        replay_seed=replay_seed,
        audits=audits,
        runs=runs,
    )


def run_seed(root, digest, plan, seed):
    data = read_corpus(root)
    if data.digest != digest or seed not in plan["seeds"]:
        raise ValueError("dataset or requested seeds changed during study")
    validate_plan(plan, data)
    _check_domain(data, plan["trials"], plan["trial_seed"])
    with cpu_run(), GraspEnv(data.meta["size"]) as env:
        return _block(data, plan, seed, env)
