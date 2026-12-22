"""Build two LeRobot v3 replay episodes with different per-camera time offsets."""

import argparse
import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .make_demo import DATA_PATH, SCHEMA
else:
    from make_demo import DATA_PATH, SCHEMA


FPS, LENGTH, EPISODES = 10, 20, 2
WIDTH, HEIGHT = 512, 288
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
# Each camera has its own shard number and count of leading calibration frames.
CAMERAS = {"observation.images.up": (0, 0), "observation.images.side": (1, 5)}


@lru_cache(maxsize=4)
def _font(size):
    return ImageFont.load_default(size=size)


def _card(key, tick, padding):
    """Show the file clock, local frame number, and a moving alignment marker."""
    name = key.split(".")[-1].upper()
    bg, accent = ("#0E2037", "#60F1C0") if name == "UP" else ("#241D38", "#FFAA69")
    image = Image.new("RGB", (WIDTH, HEIGHT), bg)
    draw = ImageDraw.Draw(image)
    draw.text((484, 30), f"VIDEO   {tick / FPS:.1f} s", "#E5ECF6", font=_font(22), anchor="rm")
    draw.line((28, 57, 484, 57), "#59667B", width=2)
    if tick < padding:
        draw.text((256, 146), "PRE-ROLL", accent, font=_font(66), anchor="mm")
        return image

    ep, frame = divmod(tick - padding, LENGTH)
    for x, label, value in ((130, "EPISODE", str(ep)), (382, "FRAME", f"{frame:02d}")):
        draw.text((x, 86), label, "#BAC9DF", font=_font(22), anchor="mm")
        draw.text((x, 150), value, "white", font=_font(92), anchor="mm")
    draw.line((256, 78, 256, 192), "#59667B", width=2)
    draw.line((28, 232, 484, 232), "#718096", width=3)
    for x in range(28, 485, 24):
        draw.line((x, 244, x, 252), "#97A5B8", width=2)
    x = 28 + 24 * frame
    draw.line((28, 232, x, 232), accent, width=4)
    draw.ellipse((x - 12, 220, x + 12, 244), fill=accent)
    return image


def _write_video(path, key, padding):
    path.parent.mkdir(parents=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=FPS)
        stream.width, stream.height = WIDTH, HEIGHT
        stream.pix_fmt = "yuv420p"
        stream.gop_size = FPS
        for tick in range(padding + EPISODES * LENGTH):
            frame = av.VideoFrame.from_image(_card(key, tick, padding))
            frame.pts, frame.time_base = tick, Fraction(1, FPS)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def make_replay_demo(root: Path) -> None:
    """Create an offline replay fixture in a new or empty directory."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty directory: {root}")
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    features = {}
    for field in SCHEMA:
        if pa.types.is_list(field.type):
            feature = {"dtype": "float32", "shape": [2], "names": ["x", "y"]}
        else:
            dtype = "float32" if field.name == "timestamp" else "int64"
            feature = {"dtype": dtype, "shape": [1], "names": None}
        features[field.name] = {**feature, "fps": FPS}

    for key, (file_id, padding) in CAMERAS.items():
        path = VIDEO_PATH.format(video_key=key, chunk_index=0, file_index=file_id)
        _write_video(root / path, key, padding)
        features[key] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": HEIGHT,
                "video.width": WIDTH,
                "video.channels": 3,
                "video.fps": FPS,
                "video.codec": "mpeg4",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    episodes, rows = [], []
    for ep in range(EPISODES):
        start = ep * LENGTH
        episode = {
            "episode_index": ep,
            "length": LENGTH,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "dataset_from_index": start,
            "dataset_to_index": start + LENGTH,
            "tasks": ["Follow the moving marker"],
        }
        for key, (file_id, padding) in CAMERAS.items():
            prefix = f"videos/{key}/"
            episode[prefix + "chunk_index"] = 0
            episode[prefix + "file_index"] = file_id
            episode[prefix + "from_timestamp"] = (padding + start) / FPS
            episode[prefix + "to_timestamp"] = (padding + start + LENGTH) / FPS
        episodes.append(episode)
        for frame in range(LENGTH):
            t, target = frame / FPS, (frame + 1) / FPS
            rows.append(
                {
                    "index": start + frame,
                    "episode_index": ep,
                    "frame_index": frame,
                    "timestamp": t,
                    "task_index": 0,
                    "observation.state": [t**2, ep + t],
                    "action": [target**2, ep + target],
                }
            )
    data = root / DATA_PATH.format(chunk_index=0, file_index=0)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), data)
    pq.write_table(pa.Table.from_pylist(episodes), root / "meta/episodes/chunk-000/file-000.parquet")
    info = {
        "codebase_version": "v3.0",
        "robot_type": "demo",
        "fps": FPS,
        "total_episodes": EPISODES,
        "total_frames": len(rows),
        "total_tasks": 1,
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "features": features,
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new or empty output directory")
    args = parser.parse_args()
    try:
        make_replay_demo(args.out)
    except OSError as exc:
        parser.error(str(exc))
