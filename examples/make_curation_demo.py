"""Build 84 demonstrations and withhold the three sets of injected cases from the selector."""

import argparse
from pathlib import Path

import numpy as np

from robodatakit.clean_tables import save_json

if __package__:
    from .make_distribution_demo import COUNTS, MODES, SEED, _trajectory, write_records
else:
    from make_distribution_demo import COUNTS, MODES, SEED, _trajectory, write_records


def make_demo(root):
    rng = np.random.default_rng(SEED)
    plan = [(task, i % len(MODES)) for task, count in enumerate(COUNTS) for i in range(count)]
    rng.shuffle(plan)
    data = [(task, mode, *_trajectory(rng, task, mode)) for task, mode in plan]
    # Same clean trajectories as v0.7. Only append copies or corrupted commands.
    notes = []
    for i, kind in enumerate(["exact"] * 3 + ["near"] * 6 + ["jump"] * 3):
        task, mode, q, u = data[i]
        q, u = q.copy(), u.copy()
        if kind == "near":
            q[:, 0] += 0.006
            u[:, 0] += 0.006
        if kind == "jump":
            u[10:61:2, 0] += 0.36
        notes.append(dict(episode=len(data), source=i, injected=kind))
        data.append((task, mode, q, u))
    write_records(Path(root), data)
    save_json(Path(root) / "robodatakit/injections.json", notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    make_demo(parser.parse_args().out)
