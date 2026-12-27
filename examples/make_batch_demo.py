"""Write independent two-camera HDF5 recordings and a batch plan."""

import argparse
import json
from pathlib import Path

import numpy as np


def make_batch_demo(root, count=8, frames=24):
    import h5py

    if count < 1 or frames < 2:
        raise ValueError("use at least one recording and two frames")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    files = []
    tick = np.arange(frames)
    t = 1 + tick / 10
    names = ["shoulder", "elbow"]
    for index in range(count):
        label = f"arm-{index:06d}"
        mapping = dict(
            source_episode=index,
            robot_type="demo-arm",
            task="Move to the target",
            fps=10,
            state="/q",
            action="/u",
            timestamp="/time",
            state_names=names,
            action_names=names,
            state_units=["rad", "rad"],
            action_units=["rad", "rad"],
            cameras={
                "observation.images." + view: {"rgb": "/" + view, "timestamp": "/" + view + "_time"}
                for view in ("top", "side")
            },
        )
        angle = 2 * np.pi * tick / frames + index / 10
        pos = np.column_stack((np.sin(angle), np.cos(angle)))
        with h5py.File(root / (label + ".h5"), "x") as file:
            file["time"] = t
            file["q"] = pos.astype(np.float32)
            file["u"] = (pos + [0.05, -0.01]).astype(np.float32)
            # Before and after each command, the marker moves one pixel.
            for axis, view in enumerate(("top", "side")):
                file[view + "_time"] = (t[:, None] + [-0.030, 0.020]).ravel()
                rgb = file.create_dataset(view, shape=(2 * frames, 48, 64, 3), dtype=np.uint8)
                for i in range(2 * frames):
                    x = 27 + round(20 * pos[i // 2, axis]) + i % 2
                    image = np.full((48, 64, 3), [18, 34, 54], dtype=np.uint8)
                    image[18:30, x : x + 8] = [63, 211, 180] if axis else [240, 96, 74]
                    rgb[i] = image
        (root / (label + ".json")).write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
        files.append(dict(id=label, source=label + ".h5", mapping=label + ".json"))
    plan = root / "plan.json"
    plan.write_text(
        json.dumps(dict(to="lerobot", alignment="causal", recordings=files), indent=2) + "\n",
        encoding="utf-8",
    )
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--recordings", type=int, default=8)
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    print(make_batch_demo(args.folder, args.recordings, args.frames))
