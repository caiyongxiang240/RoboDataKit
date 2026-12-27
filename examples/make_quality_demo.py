"""Generate ten episodes with two synthetic test patterns, each with 20 frames at 10 Hz.

EP0 is the control. EP1 has a NaN at F7. EP2 has a +0.6 position spike at F10.
EP3 has a +1 action spike at F10. EP4 has a frozen black side view at F5–12.
EP5 delays side-view presentation by 40 ms. EP6 holds position from F3 onward.
EP7 and EP8 have identical numeric traces. EP9 has a simulated confirmation at F8–9.
"""

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path

import av
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from robodatakit.replay import build_replay

if __package__:
    from . import make_replay_demo as cards
else:
    import make_replay_demo as cards

EPISODES = 10
FPS, N = cards.FPS, cards.LENGTH


def _row(ep, frame):
    # Distinct offsets isolate exact cross-episode duplication to the intended pair.
    offset = 7 if ep == 8 else ep
    t = frame / FPS
    q = min(frame, 3) / FPS if ep == 6 else t
    state = [q, offset + q]
    action = [t, offset - t]
    if ep == 1 and frame == 7:
        state[0] = float("nan")
    if ep == 2 and frame == 10:
        state[0] += 0.6
    if ep == 3 and frame == 10:
        action[1] += 1
    return {
        "index": ep * N + frame,
        "episode_index": ep,
        "frame_index": frame,
        "task_index": 0,
        "timestamp": t,
        "observation.state": state,
        "action": action,
    }


def _video(path, key, padding):
    side = key.endswith(".side")
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as dst:
        stream = dst.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height = cards.WIDTH, cards.HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.gop_size = FPS
        # A 10 ms encoder time base preserves the 40 ms offset within one frame.
        clock = Fraction(1, 100)
        stream.codec_context.time_base = clock
        for tick in range(padding + EPISODES * N):
            ep, i = divmod(tick - padding, N)
            if side and ep == 4 and 5 <= i <= 12:
                image = Image.new("RGB", (cards.WIDTH, cards.HEIGHT), "black")
            else:
                image = cards._card(key, tick, padding)
            frame = av.VideoFrame.from_image(image)
            frame.pts = tick * (100 // FPS) + (4 if side and ep == 5 else 0)
            frame.time_base = clock
            dst.mux(stream.encode(frame))
        dst.mux(stream.encode())


def _simulated_review(root):
    config = json.loads(Path(__file__).with_name("quality_demo.json").read_text())["trajectory"]
    config.pop("max_jerk", None)  # v0.4 detector configuration
    data = build_replay(root, episode=9, review_config=config)
    now = datetime.now(timezone.utc).isoformat()
    doc = dict(data["review"], schema="robodatakit.review/1", episode=9, exported_at=now)
    if doc["events"]:
        raise ValueError("expected a clean detector baseline at EP9")
    doc["events"].append(
        dict(
            id=f"{doc['run_id']}:9:8:9:manual:0",
            episode=9,
            rule="manual",
            frame=8,
            end_frame=9,
            slot=8,
            end_slot=9,
            start_s=data["times"][8],
            end_s=data["times"][9],
            axes=[0],
            axis_names=[data["axes"][0]],
            values=[],
            limits=[],
            review=dict(
                status="confirmed",
                note="Simulated confirmation for the scoring exercise",
                updated_at=now,
            ),
        )
    )
    return doc


def make_quality_demo(dest: Path):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    root = dest / "raw"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    features = {}
    for field in cards.SCHEMA:
        if pa.types.is_list(field.type):
            feature = dict(dtype="float32", shape=[2], names=["x", "y"])
        else:
            feature = dict(
                dtype="float32" if field.name == "timestamp" else "int64", shape=[1], names=None
            )
        features[field.name] = dict(feature, fps=FPS)
    episodes = [
        dict(
            episode_index=ep,
            length=N,
            dataset_from_index=ep * N,
            dataset_to_index=(ep + 1) * N,
            tasks=["Follow the moving marker"],
            **{"data/chunk_index": 0, "data/file_index": 0},
        )
        for ep in range(EPISODES)
    ]
    for key, (part, padding) in cards.CAMERAS.items():
        path = cards.VIDEO_PATH.format(video_key=key, chunk_index=0, file_index=part)
        _video(root / path, key, padding)
        features[key] = dict(
            dtype="video",
            shape=[cards.HEIGHT, cards.WIDTH, 3],
            names=["height", "width", "channels"],
            info={
                "video.width": cards.WIDTH,
                "video.height": cards.HEIGHT,
                "video.fps": FPS,
                "video.channels": 3,
                "video.codec": "mpeg4",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        )
        prefix = f"videos/{key}/"
        for ep, meta in enumerate(episodes):
            meta[prefix + "chunk_index"] = 0
            meta[prefix + "file_index"] = part
            meta[prefix + "from_timestamp"] = (ep * N + padding) / FPS
            meta[prefix + "to_timestamp"] = ((ep + 1) * N + padding) / FPS
    rows = [_row(ep, i) for ep in range(EPISODES) for i in range(N)]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=cards.SCHEMA),
        root / cards.DATA_PATH.format(chunk_index=0, file_index=0),
    )
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    info = dict(
        codebase_version="v3.0",
        robot_type="demo",
        fps=FPS,
        total_tasks=1,
        total_episodes=EPISODES,
        total_frames=len(rows),
        features=features,
        video_path=cards.VIDEO_PATH,
        data_path=cards.DATA_PATH,
        splits={"train": f"0:{EPISODES}"},
    )
    (root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (dest / "simulated-review.json").write_text(
        json.dumps(_simulated_review(root), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="a new directory")
    args = parser.parse_args()
    try:
        make_quality_demo(args.dest)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Created {args.dest}/raw and {args.dest}/simulated-review.json")
