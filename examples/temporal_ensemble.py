"""Paired MuJoCo comparison of first-action control and causal temporal ensembling."""

from argparse import ArgumentParser
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np


class TemporalEnsemble:
    """For time t average prediction k from the chunk produced at t-k, newest first."""

    def __init__(self, controller, decay=0.25):
        if type(decay) not in (float, int) or not math.isfinite(decay) or decay < 0:
            raise ValueError("decay must be nonnegative and finite")
        self.controller = controller
        horizon = controller.cfg["horizon"]
        if type(horizon) is not int or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        self.pending = deque(maxlen=horizon)
        self.weights = np.exp(-decay * np.arange(horizon, dtype=float))

    def reset(self):
        self.pending.clear()
        self.controller.reset()

    def __call__(self, state, images):
        chunk = np.asarray(self.controller.predict_chunk(state, images))
        if (
            chunk.ndim != 2
            or len(chunk) != self.pending.maxlen
            or not chunk.shape[1]
            or (self.pending and chunk.shape != self.pending[0].shape)
            or not np.isfinite(chunk).all()
        ):
            raise ValueError("expected finite chunks with fixed shape [horizon, action_dim]")
        self.pending.appendleft(chunk.copy())
        current = np.stack([previous[k] for k, previous in enumerate(self.pending)])
        return np.average(current, axis=0, weights=self.weights[: len(current)]).astype(np.float32)


def summarize(suite):
    records = suite["records"]
    return dict(
        successes=suite["successes"],
        trials=suite["trials"],
        rate=suite["rate"],
        ci95=suite["ci95"],
        ever_bilateral=sum(int(r["ever_bilateral"]) for r in records),
        lost=sum(int(r["lost"]) for r in records),
        records=records,
    )


def paired(base, ensemble):
    a, b = base["records"], ensemble["records"]
    ids = [r["seed"] for r in a]
    if ids != [r["seed"] for r in b] or len(ids) != len(set(ids)) or not ids:
        raise ValueError("expected the same distinct, ordered scenario seeds")
    delta = [int(y["success"]) - int(x["success"]) for x, y in zip(a, b)]
    return dict(
        wins=delta.count(1),
        ties=delta.count(0),
        losses=delta.count(-1),
        rate_difference=sum(delta) / len(delta),
    )


def compare(root, checkpoint, *, trials=20, seed=3_000_000, decay=0.25):
    import mujoco
    from robodatakit.training import cpu_run
    from robodatakit.visual import load_visual_policy, _check_domain
    from robodatakit.vision_rollout import evaluate_grasp

    with cpu_run():
        policy = load_visual_policy(root, checkpoint)
        _check_domain(policy, trials, seed)
        wrapper = TemporalEnsemble(policy, decay)
        # evaluate_grasp resets the policy before each scenario. Both controllers therefore
        # start from the same sampling stream and consume exactly one chunk per decision.
        options = dict(size=policy.meta["size"], trials=trials, seed=seed)
        first = evaluate_grasp(policy, **options)
        averaged = evaluate_grasp(wrapper, **options)
    domains = {
        k: dict(
            base=summarize(first[k]),
            ensemble=summarize(averaged[k]),
            paired=paired(first[k], averaged[k]),
        )
        for k in first
    }
    file = Path(checkpoint)
    return dict(
        checkpoint=file.name,
        checkpoint_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
        mujoco=mujoco.__version__,
        config=policy.cfg,
        trial_seed=seed,
        trials=trials,
        decay=decay,
        interpretation="Paired wins and rate differences are for ensemble relative to base.",
        domains=domains,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3_000_000)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--decay", type=float, default=0.25)
    args = parser.parse_args()
    try:
        result = compare(
            args.root, args.checkpoint, trials=args.trials, seed=args.seed, decay=args.decay
        )
    except (OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
