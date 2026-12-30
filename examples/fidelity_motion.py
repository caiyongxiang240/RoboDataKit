"""Fit the body motion profile on JEPLO EIL Box and evaluate it on EIL Mix."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from robodatakit import fidelity_motion as motion
from robodatakit.mining_runs import write

if __package__:
    from .jeplo_motion import SHA256, body_gravity
else:
    from jeplo_motion import SHA256, body_gravity

MIX = "9d454102d5d9049434b722c15516ffe2644a2766e57c421637129da75d6d96ad"


def window(path, expected, start):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("expected the pinned JEPLO trajectory")
    poses = np.loadtxt(path)
    t = poses[:, 0] - poses[0, 0]
    data = poses[(t >= start) & (t < start + 25)]
    values = motion.residuals(data[:, 0], body_gravity(data[:, 4:8]))
    if len(values) != motion.CLIP:
        raise ValueError("expected a contiguous 25 second walk")
    return values, dict(
        recording=path.stem,
        sha256=expected,
        start_s=start,
        stop_s=start + 25,
        samples=len(data),
        ticks=len(values),
    )


def run(folder):
    series, source = window(folder / "EIL_Box.txt", SHA256, 55)
    model = motion.fit(series)
    observed, holdout = window(folder / "EIL_Mix.txt", MIX, 0)
    return dict(
        format="robodatakit.motion-profile/1",
        model=model,
        calibration=source,
        evaluation=dict(source=holdout, **motion.compare(model, observed)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, run(args.folder))
