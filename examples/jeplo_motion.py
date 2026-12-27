"""Convert the measured EIL Box pose sequence to timestamped body gravity for local replay."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

SHA256 = "b2cb8912628ac66ddae72acd7a969b20ac74d5542796000ab94a8597a2a96674"


def body_gravity(xyzw):
    """Transform vertical down from the lab frame to the LiDAR, then to the robot base."""
    norms = np.linalg.norm(xyzw, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-8):
        raise ValueError("expected finite, nonzero orientation quaternions")
    x, y, z, w = (xyzw / norms).T
    # The published base-to-LiDAR rotation is a half turn about x.
    return np.column_stack((2 * (w * y - x * z), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))


def convert(source, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA256:
        raise ValueError("expected the pinned JEPLO gt/EIL_Box.txt file")
    rows = np.loadtxt(source)
    times = rows[:, 0] - rows[0, 0]
    # This contiguous interval avoids the two long recording gaps after 86 seconds.
    clip = rows[(times >= 55) & (times < 80)]
    gravity = body_gravity(clip[:, 4:8])
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "gx", "gy", "gz", "nj1", "nj2", "head_joint"])
        for t, vector in zip(clip[:, 0], gravity):
            writer.writerow([t, *vector, 0.0, 0.0, 0.0])
    return len(clip)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"Wrote {convert(args.source, args.output)} measured body orientations with a fixed neck.")
