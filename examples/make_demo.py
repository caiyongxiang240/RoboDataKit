"""Generate a small, table-only LeRobot v3 fixture for RoboDataKit."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


FPS = 30
LENGTH = 6
SHARDS = ((0, 1), (2,))
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
SCHEMA = pa.schema(
    {
        "index": pa.int64(),
        "episode_index": pa.int64(),
        "frame_index": pa.int64(),
        "task_index": pa.int64(),
        "timestamp": pa.float32(),
        "action": pa.list_(pa.float32()),
        "observation.state": pa.list_(pa.float32()),
    }
)


def make_demo(root: Path, broken: bool = False) -> None:
    """Write three six-frame episodes into a new or empty directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {root}")
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)

    episodes = []
    for shard, ids in enumerate(SHARDS):
        rows = []
        for ep in ids:
            start = ep * LENGTH
            episodes.append(
                {
                    "episode_index": ep,
                    "data/chunk_index": 0,
                    "data/file_index": shard,
                    "dataset_from_index": start,
                    "dataset_to_index": start + LENGTH,
                    "length": LENGTH,
                }
            )
            for frame in range(LENGTH):
                action = [(frame + 1) / 10, ep / 10]
                if broken and ep == 1 and frame == 2:
                    action[0] = float("nan")
                # Duplicate one timestamp and keep subsequent intervals regular.
                tick = frame - 1 if broken and ep == 2 and frame >= 3 else frame
                rows.append(
                    {
                        "index": start + frame,
                        "episode_index": ep,
                        "frame_index": frame,
                        "task_index": 0,
                        "timestamp": tick / FPS,
                        "action": action,
                        "observation.state": [frame / 10, ep / 10],
                    }
                )
        path = root / DATA_PATH.format(chunk_index=0, file_index=shard)
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), path)

    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    info = {
        "codebase_version": "v3.0",
        "fps": FPS,
        "data_path": DATA_PATH,
        "total_episodes": len(episodes),
        "total_frames": len(episodes) * LENGTH,
        "total_tasks": 1,
        "robot_type": "demo",
        "features": {
            field.name: {"dtype": "float32", "shape": [2], "names": ["x", "y"]}
            if pa.types.is_list(field.type)
            else {
                "dtype": "float32" if field.name == "timestamp" else "int64",
                "shape": [1],
                "names": None,
            }
            for field in SCHEMA
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new or empty output directory")
    parser.add_argument("--broken", action="store_true", help="inject a NaN and a repeated timestamp")
    args = parser.parse_args()
    try:
        make_demo(args.out, args.broken)
    except OSError as exc:
        parser.error(str(exc))
