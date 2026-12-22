"""Measure the hold-position baseline on an audited export with matching joint position axes."""

import argparse
import json

from torch import nn

from robodatakit.training_data import Windows, fit_stats, load_data
from robodatakit.training_eval import offline_metrics


class CopyState(nn.Module):
    def __init__(self, stats, horizon):
        super().__init__()
        self.stats = stats
        self.horizon = horizon

    def predict(self, obs):
        # Observation and action channels have separate training moments.
        s = self.stats
        q_now = obs[:, -1:] * s["q_std"] + s["q_mean"]
        action = (q_now - s["u_mean"]) / s["u_std"]
        return action.expand(-1, self.horizon, -1)


def evaluate(data, horizon=6):
    state, action = data.schema["state"], data.schema["action"]
    axes = state.get("names")
    if (
        not isinstance(axes, list)
        or not axes
        or axes != action.get("names")
        or not all(isinstance(axis, str) and axis.endswith(".pos") for axis in axes)
        or len(set(axes)) != len(axes)
        or state.get("shape") != [len(axes)]
        or action.get("shape") != [len(axes)]
        or len(data.scale) != len(axes)
    ):
        raise ValueError(
            "hold-position requires identical ordered joint position (.pos) axes and shapes"
        )
    stats = fit_stats(data.train)
    windows = Windows(data.validation, stats, history=1, horizon=horizon)
    return offline_metrics(CopyState(stats, horizon), windows, stats, data.scale)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Directory containing curation.json, train and validation")
    parser.add_argument("--horizon", type=int, default=6)
    args = parser.parse_args(argv)
    if args.horizon < 1:
        parser.error("horizon must be positive")
    try:
        metrics = evaluate(load_data(args.dataset), args.horizon)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
