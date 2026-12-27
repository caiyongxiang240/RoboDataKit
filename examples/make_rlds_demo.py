"""Make two external TFDS episodes, each with six decisions and a final observation."""

import argparse
import json
from pathlib import Path
import numpy as np


def make_rlds_demo(path):
    import tensorflow_datasets as tfds

    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    f = tfds.features
    schema = f.FeaturesDict(
        {
            "steps": f.Dataset(
                {
                    "is_first": np.bool_,
                    "is_last": np.bool_,
                    "is_terminal": np.bool_,
                    "observation": {
                        "joints": f.Tensor(shape=(2,), dtype=np.float64, encoding="bytes"),
                        "top": f.Image(shape=(48, 64, 3), encoding_format="png"),
                        "side": f.Image(shape=(48, 64, 3), encoding_format="png"),
                        "state_ms": np.int64,
                        "top_ms": np.int64,
                        "side_ms": np.int64,
                        "ambient": np.float32,
                    },
                    "control_ms": np.int64,
                    "command": f.Tensor(shape=(2,), dtype=np.float32),
                    "reward": np.float32,
                    "discount": np.float32,
                }
            )
        }
    )

    def sample(ep):
        for i in range(7):
            t = 5000 + i * 100
            state = np.array([i * 0.1, 0.8 - i * 0.05 + 0.01 * ep], np.float64)
            img = np.full((48, 64, 3), [18, 34, 54], np.uint8)
            top, side = img.copy(), img.copy()
            x = 4 + 8 * i
            top[18:30, x : x + 8] = [248, 96, 74]
            side[18:30, x : x + 8] = [60, 212, 196]
            yield dict(
                is_first=i == 0,
                is_last=i == 6,
                is_terminal=i == 6 and ep == 0,
                observation=dict(
                    joints=state,
                    top=top,
                    side=side,
                    state_ms=t - 10,
                    top_ms=t - 30,
                    side_ms=t - 5,
                    ambient=np.float32(23),
                ),
                command=(state + [0.1, -0.05]).astype(np.float32)
                if i < 6
                else np.full(2, 999, np.float32),
                control_ms=t,
                reward=np.float32(1 if i == 5 and ep == 0 else 0),
                discount=np.float32(0 if i >= 5 and ep == 0 else 1),
            )

    builder = tfds.dataset_builders.AdhocBuilder(
        name="capture",
        version="1.0.0",
        features=schema,
        data_dir=str(path),
        disable_shuffling=True,
        split_datasets={
            "train": [(0, {"steps": list(sample(0))})],
            "validation": [(1, {"steps": list(sample(1))})],
        },
    )
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(try_download_gcs=False))
    mapping = {
        "fps": 10,
        "task": "Pick up the block",
        "robot_type": "demo-arm",
        "control_mode": "position",
        "state": "observation/joints",
        "action": "command",
        "timestamp": "control_ms",
        "time_unit": "ms",
        "state_timestamp": "observation/state_ms",
        "state_names": ["shoulder", "elbow"],
        "state_units": ["rad", "rad"],
        "action_names": ["shoulder", "elbow"],
        "action_units": ["rad", "rad"],
        "cameras": {
            "observation.images.up": {"rgb": "observation/top", "timestamp": "observation/top_ms"},
            "observation.images.side": {"rgb": "observation/side", "timestamp": "observation/side_ms"},
        },
    }
    (path / "mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return builder.data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new directory for the TFDS demo and mapping")
    args = parser.parse_args()
    try:
        print(make_rlds_demo(args.folder))
    except (OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))
