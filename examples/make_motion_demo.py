"""Generate three trajectories for the four checks in examples/motion.json."""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .make_demo import make_demo
else:
    from make_demo import make_demo


FPS = 10


def make_motion_demo(root: Path) -> None:
    root = Path(root)
    make_demo(root)  # Refuses nonempty directories before writing anything.
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["fps"] = FPS
    for feature in info["features"].values():
        feature["fps"] = FPS
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    for path in sorted(root.glob("data/chunk-*/file-*.parquet")):
        table = pq.read_table(path)
        rows = table.to_pylist()
        for row in rows:
            ep, frame = row["episode_index"], row["frame_index"]
            # Episode 0 ends with a speed and acceleration spike.
            # Episode 1 has a single command step. Episode 2 stays still.
            position = frame / FPS
            if ep == 0 and frame == 5:
                position = 0.8
            elif ep == 2:
                position = 0.5
            command = 0.9 if ep == 1 and frame >= 3 else 0.2
            row["timestamp"] = frame / FPS
            row["observation.state"] = [position, 0.0]
            row["action"] = [command, 0.0]
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new or empty output directory")
    args = parser.parse_args()
    try:
        make_motion_demo(args.out)
    except OSError as exc:
        parser.error(str(exc))
