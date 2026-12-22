"""Cut one RGB view using source presentation times and verify the packed MP4."""

from contextlib import closing
from fractions import Fraction
from itertools import groupby
from pathlib import Path
import math

import numpy as np

from .audit import finite, natural
from .replay import EPS, VIDEO_LAYOUT, _nearest


def _source(root, key, meta):
    prefix = f"videos/{key}/"
    chunk, part, start, stop = (
        meta.get(prefix + name)
        for name in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    )
    if not (natural(chunk) and natural(part) and finite(start) and finite(stop) and 0 <= start < stop):
        raise ValueError(f"{key}: invalid source video span")
    path = root / VIDEO_LAYOUT.format(video_key=key, chunk_index=chunk, file_index=part)
    if not path.is_file():
        raise FileNotFoundError(f"{key}: missing source video {path}")
    return path, start, stop


def _frames(path, start, stop):
    """Same shard clock as replay._decode_clip, without JPEG conversion."""
    import av

    with av.open(str(path)) as src:
        if len(src.streams.video) != 1 or src.streams.audio:
            raise ValueError(f"{path}: expected one silent RGB video stream")
        stream = src.streams.video[0]
        base = stream.time_base
        origin = (stream.start_time or 0) * base
        if start > 0:
            offset = (stream.start_time or 0) + math.floor(start / float(base))
            src.seek(offset, stream=stream, backward=True, any_frame=False)
        last = None
        for frame in src.decode(video=0):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f"{path}: missing PTS")
            stamp = float(frame.pts * frame.time_base - origin)
            if stamp < start - EPS:
                continue  # discard keyframe pre-roll
            if stamp >= stop - EPS:
                break  # never borrow the next episode's first image
            if last is not None and stamp <= last:
                raise ValueError(f"{path}: non-increasing video PTS")
            last = stamp
            yield stamp, frame


def _select(root, key, pieces, limit):
    """Keep two decoded neighbours, even when several cuts share one long episode."""
    seen = set()

    def source(piece):
        return _source(root, key, piece["meta"])

    for (path, start, stop), group in groupby(pieces, key=source):
        with closing(_frames(path, start, stop)) as frames:
            left, right = None, next(frames, None)
            previous = None
            for piece in group:
                for i, t in enumerate(piece["times"]):
                    if not finite(t) or t < 0 or start + t >= stop - EPS:
                        raise ValueError(f"{key}: source timestamp {t} outside episode")
                    target = start + t
                    if previous is not None and target <= previous:
                        raise ValueError(f"{key}: selected times must increase inside an episode")
                    previous = target
                    while right is not None and right[0] < target:
                        left, right = right, next(frames, None)
                    pair = [item for item in (left, right) if item is not None]
                    k = _nearest([item[0] for item in pair], target, limit)
                    if k is None:
                        raise ValueError(f"{key}: no matching PTS for {target:.9f}s in {path}")
                    stamp, frame = pair[k]
                    if (path, stamp) in seen:
                        raise ValueError(f"{key}: reused PTS {stamp:.9f}s in {path}")
                    seen.add((path, stamp))
                    yield frame, i == 0, stamp, (stamp - target) * 1000


def _rgb_stats(hist, length):
    """Exact pixel histogram of decoded 8-bit frames, per channel on [0, 1]."""
    levels = np.arange(256) / 255
    weights = hist / hist.sum(axis=1, keepdims=True)
    mean = weights @ levels
    std = np.sqrt((weights * (levels - mean[:, None]) ** 2).sum(axis=1))
    low = np.argmax(hist > 0, axis=1)
    high = 255 - np.argmax(hist[:, ::-1] > 0, axis=1)
    values = {"min": levels[low], "max": levels[high], "mean": mean, "std": std}
    return {**{name: v[:, None, None].tolist() for name, v in values.items()}, "count": [length]}


def _verify(target, fps, width, height, lengths):
    """Reopen after encoder flush. Statistics describe the delivered pixels."""
    import av

    stats = []
    with av.open(str(target)) as src:
        stream = src.streams.video[0]
        if stream.codec_context.name != "h264":
            raise ValueError("unexpected output video codec")
        frames = iter(src.decode(video=0))
        index = 0
        for n in lengths:
            hist = np.zeros((3, 256), dtype=np.int64)
            for _ in range(n):
                frame = next(frames, None)
                if (
                    frame is None
                    or frame.pts is None
                    or frame.time_base is None
                    or abs(float(frame.pts * frame.time_base) - index / fps) > EPS
                ):
                    raise ValueError(f"{target}: missing or misaligned output frame {index}")
                if (frame.width, frame.height, frame.format.name) != (width, height, "yuv420p"):
                    raise ValueError(f"{target}: unexpected output geometry or pixel format")
                pixels = frame.to_ndarray(format="rgb24").reshape(-1, 3)
                for c in range(3):
                    hist[c] += np.bincount(pixels[:, c], minlength=256)
                index += 1
            stats.append(_rgb_stats(hist, n))
        if next(frames, None) is not None:
            raise ValueError(f"{target}: unexpected trailing video frames")
    return stats


def write_camera(root: Path, target: Path, key: str, info: dict, pieces: list, *, max_skew_ms=None):
    """Pack one view. Source times stay episode-local, destination PTS span all pieces.

    Each piece holds the source episode metadata in 'meta' and the retained
    original timestamps in 'times'. The output is a silent H.264 MP4.
    """
    import av

    root, target = Path(root).resolve(), Path(target)
    if target.resolve().is_relative_to(root) or target.suffix.lower() != ".mp4":
        raise ValueError("choose a new MP4 outside the source dataset")
    if (
        not key
        or "/" in key
        or "\\" in key
        or key in (".", "..")
        or info.get("video_path") != VIDEO_LAYOUT
    ):
        raise ValueError("invalid camera key or unsupported video layout")
    feature = info["features"].get(key, {})
    video = feature.get("info") or {}
    shape = feature.get("shape", [])
    if (
        feature.get("dtype") != "video"
        or not isinstance(shape, list)
        or len(shape) != 3
        or shape[-1] != 3
        or not all(natural(x) and x > 0 and x % 2 == 0 for x in shape[:2])
        or video.get("video.is_depth_map")
        or video.get("has_audio")
    ):
        raise ValueError(f"{key}: expected silent RGB video with even height and width")
    height, width, _ = shape
    fps = info.get("fps")
    source_fps = video.get("video.fps", fps)
    if not (finite(fps) and fps > 0 and int(fps) == fps and finite(source_fps) and source_fps > 0):
        raise ValueError(f"{key}: expected positive video fps and integer dataset fps")
    fps = int(fps)
    if max_skew_ms is not None and (not finite(max_skew_ms) or max_skew_ms < 0):
        raise ValueError("max_skew_ms must be finite and nonnegative")
    limit = 0.5 / source_fps + EPS if max_skew_ms is None else max_skew_ms / 1000
    lengths = [len(p["times"]) for p in pieces]
    if not lengths or not all(lengths):
        raise ValueError("empty video selection")

    target.parent.mkdir(parents=True, exist_ok=True)
    frame_map = []
    output = target.open("xb")  # never overwrite or remove a pre-existing file
    try:
        with output, av.open(output, "w", format="mp4") as dst:
            stream = dst.add_stream("libx264", rate=fps)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            stream.gop_size = fps
            stream.options = {"crf": "12", "preset": "veryfast", "bf": "0", "forced-idr": "1"}
            for frame, first, pts, skew in _select(root, key, pieces, limit):
                if (frame.width, frame.height) != (width, height):
                    raise ValueError(f"{key}: decoded dimensions differ from metadata")
                frame = frame.reformat(format="yuv420p")
                frame.pts, frame.time_base = len(frame_map), Fraction(1, fps)
                frame.pict_type = 1 if first else 0  # I frame at every new episode
                dst.mux(stream.encode(frame))
                frame_map.append((pts, skew))
            dst.mux(stream.encode())
        stats = _verify(target, fps, width, height, lengths)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return dict(
        codec="h264",
        pix_fmt="yuv420p",
        written=len(frame_map),
        stats=stats,
        max_abs_skew_ms=max(abs(skew) for _, skew in frame_map),
        frame_map=frame_map,
    )
