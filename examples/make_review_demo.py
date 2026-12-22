"""Create an offline review exercise with synthetic signals in episode 1.

The videos are timing test cards, not recordings of a physical robot. The
position and command changes below are deliberately injected for review.
Use examples/review_demo.json to flag seven events across four rules.
"""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .make_replay_demo import DATA_PATH, FPS, make_replay_demo
else:
    from make_replay_demo import DATA_PATH, FPS, make_replay_demo


def make_review_demo(root: Path) -> None:
    """Preserve episode 0 as a clean comparison and modify only episode 1."""
    root = Path(root)
    make_replay_demo(root)  # Rejects nonempty directories.
    path = root / DATA_PATH.format(chunk_index=0, file_index=0)
    table = pq.read_table(path)
    rows = table.to_pylist()
    for row in rows:
        if row["episode_index"] != 1:
            continue
        frame = row["frame_index"]
        # At frame 6, a position step spikes speed and adjacent accelerations.
        # Hold both axes over frames 14–19 so the idle interval closes at EOF.
        t = min(frame, 14) / FPS
        row["observation.state"] = [t + (0.6 if frame >= 6 else 0.0), 1.0 + t]
        # Independent command steps on the second axis at frames 2, 9 and 12.
        row["action"] = [t, 1.0 if 2 <= frame < 9 or frame >= 12 else 0.2]
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new or empty output directory")
    args = parser.parse_args()
    try:
        make_review_demo(args.out)
    except OSError as exc:
        parser.error(str(exc))
