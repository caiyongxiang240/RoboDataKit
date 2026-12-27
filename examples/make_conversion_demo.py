"""Generate an external HDF5 recording with two cameras on independent clocks.

At t=5.000 s the latest overhead frame is at 4.970 s, but the closest one is
at 5.020 s. The red marker moves right every frame, so the selected image
identifies which time the converter chose even after a video round trip.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def _images(count, side):
    images = np.full((count, 48, 64, 3), [18, 34, 54], dtype=np.uint8)
    for i, frame in enumerate(images):
        x = 4 + i * (8 if side else 4)
        frame[18:30, x : x + 8] = [60, 212, 196] if side else [248, 96, 74]
    return images


def make_demo(folder):
    import h5py

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    mapping = {
        "fps": 10,
        "robot_type": "demo-arm",
        "source_episode": 7,
        "task": "Pick up the block",
        "control_mode": "position",
        "timestamp": "/timestamp",
        "state_timestamp": "/state_time",
        "state": "/observations/qpos",
        "action": "/action",
        "state_names": ["shoulder", "elbow"],
        "action_names": ["shoulder", "elbow"],
        "state_units": ["rad", "rad"],
        "action_units": ["rad", "rad"],
        "cameras": {
            "observation.images.up": {"rgb": "/observations/images/top", "timestamp": "/time/top"},
            "observation.images.side": {"rgb": "/observations/images/side", "timestamp": "/time/side"},
        },
        "calibration": {
            "observation.images.up": {"intrinsics": [[60, 0, 31.5], [0, 60, 23.5], [0, 0, 1]]}
        },
    }
    # Seconds since the same acquisition epoch. The first action starts at 5 s.
    ticks = np.arange(6)
    with h5py.File(folder / "source.h5", "x") as f:
        f["timestamp"] = (5000 + 100 * ticks) / 1000
        f["state_time"] = (4990 + 100 * ticks) / 1000
        f["time/top"] = (4970 + 50 * np.arange(12)) / 1000
        f["time/side"] = (4995 + 100 * ticks) / 1000
        state = np.column_stack((0.1 * ticks, 0.8 - 0.05 * ticks))
        f["observations/qpos"] = state
        f["action"] = (state + [0.1, -0.05]).astype(np.float32)
        f["observations/images/top"] = _images(12, side=False)
        f["observations/images/side"] = _images(6, side=True)
    (folder / "mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new output directory")
    args = parser.parse_args()
    try:
        make_demo(args.folder)
    except (OSError, ImportError) as exc:
        parser.error(str(exc))
    print(f"Created {args.folder / 'source.h5'} and {args.folder / 'mapping.json'}")
