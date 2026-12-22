"""Run a state-to-action regression sanity check on a RoboDataKit v0.8 export."""

import argparse
import json

from robodatakit.offline import (
    ClipPolicy,
    EpisodeReplay,
    FrameReplay,
    IdentityPolicy,
    MeanModel,
    OfflineLearner,
    RidgeModel,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", help="Existing directory containing curation.json, train and validation"
    )
    parser.add_argument("--model", choices=("ridge", "mean"), default="ridge")
    parser.add_argument("--policy", choices=("identity", "clip"), default="identity")
    parser.add_argument("--replay", choices=("episode", "frame"), default="episode")
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("seed must be a nonnegative integer")
    learner = OfflineLearner(
        model=RidgeModel(alpha=args.alpha) if args.model == "ridge" else MeanModel(),
        policy=ClipPolicy() if args.policy == "clip" else IdentityPolicy(),
        replay=(EpisodeReplay if args.replay == "episode" else FrameReplay)(seed=args.seed),
        samples=args.samples,
    )
    try:
        metrics = learner.run(args.output)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
