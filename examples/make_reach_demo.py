"""Export 80 planar reaching demonstrations with a fixed validation set of 16 episodes."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from robodatakit.clean_tables import numeric_stats, pool, save_json
from robodatakit.curation import curate_dataset
from robodatakit.reach import (
    ACTION_NAMES,
    FPS,
    HORIZON,
    ROBOT_TYPE,
    STATE_NAMES,
    TRAIN_SIZE,
    demonstrations,
)

if __package__:
    from .make_demo import DATA_PATH, SCHEMA
else:
    from make_demo import DATA_PATH, SCHEMA

TASK = "Move the point to the target and stop."


def _write_raw(root: Path) -> None:
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    states, commands = demonstrations()
    n = len(states)
    frame = np.arange(HORIZON * n)
    table = pa.Table.from_pydict(
        {
            "index": frame,
            "episode_index": frame // HORIZON,
            "frame_index": frame % HORIZON,
            "task_index": np.zeros_like(frame),
            "timestamp": (frame % HORIZON) / FPS,
            "observation.state": states.reshape(len(frame), -1).tolist(),
            "action": commands.reshape(len(frame), -1).tolist(),
        },
        schema=SCHEMA,
    )
    pq.write_table(table, root / DATA_PATH.format(chunk_index=0, file_index=0))
    episodes, stats = [], []
    for ep in range(n):
        start = ep * HORIZON
        row = {
            "episode_index": ep,
            "tasks": [TASK],
            "length": HORIZON,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": start,
            "dataset_to_index": start + HORIZON,
        }
        stats.append(numeric_stats(table.slice(start, HORIZON)))
        for key, values in stats[-1].items():
            row.update({f"stats/{key}/{k}": v for k, v in values.items()})
        episodes.append(row)
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": [0]}, index=[TASK]).to_parquet(root / "meta/tasks.parquet", index=True)
    features = {}
    channels = {"observation.state": STATE_NAMES, "action": ACTION_NAMES}
    for field in SCHEMA:
        names = channels.get(field.name)
        features[field.name] = {
            "dtype": "int64" if pa.types.is_integer(field.type) else "float32",
            "shape": [len(names) if names else 1],
            "names": list(names) if names else None,
        }
    info = {
        "codebase_version": "v3.0",
        "robot_type": ROBOT_TYPE,
        "fps": FPS,
        "total_episodes": n,
        "total_frames": len(table),
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "splits": {"train": f"0:{TRAIN_SIZE}", "validation": f"{TRAIN_SIZE}:{n}"},
        "data_path": DATA_PATH,
        "video_path": None,
        "features": features,
    }
    save_json(root / "meta/info.json", info)
    save_json(root / "meta/stats.json", {k: pool([s[k] for s in stats]) for k in SCHEMA.names})


def make_demo(root: Path) -> dict:
    """Publish raw/ and subsets/ together, after all checks have passed."""
    root = Path(root).absolute()
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"Please choose a new output directory: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)

    def config(name):
        return json.loads(Path(__file__).with_name(f"reach_{name}.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "demo"
        _write_raw(stage / "raw")
        report = curate_dataset(
            stage / "raw",
            config("quality"),
            config("curate"),
            analysis=config("analysis"),
            output=stage / "subsets",
            title="Planar reaching · Fixed training and validation sets",
        )
        stage.rename(root)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    args = parser.parse_args()
    try:
        report = make_demo(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report["summary"], indent=2))
    print(args.out / "subsets")
