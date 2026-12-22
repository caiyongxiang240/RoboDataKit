"""Per-camera file-clock and image diagnostics on the same unique PTS matches."""

from contextlib import closing
from pathlib import Path

import numpy as np

from .audit import finite, natural
from .clean_video import _frames, _source
from .replay import EPS, VIDEO_LAYOUT, _nearest


def _matches(path, start, stop, times, half_period):
    """One result per expected slot. Decode in order with two adjacent candidates."""
    with closing(_frames(path, start, stop)) as frames:
        left, right = None, next(frames, None)
        last_pts = last_target = -float("inf")
        for t in times:
            if not finite(t) or t < 0 or start + t >= stop - EPS or start + t <= last_target:
                yield None
                continue
            target = last_target = start + t
            while right is not None and right[0] < target:
                left, right = right, next(frames, None)
            pair = [item for item in (left, right) if item is not None and item[0] > last_pts]
            match = _nearest([item[0] for item in pair], target, half_period + EPS)
            if match is None:
                yield None
                continue
            last_pts, frame = pair[match]
            residual = abs(last_pts - target)
            yield last_pts, frame, 0.0 if residual <= EPS else residual * 1000


def _thumbnail(frame, width):
    """Use signed floating point for both differences and the Laplacian."""
    height = max(3, round(frame.height * width / frame.width))
    return frame.reformat(width=width, height=height, format="gray").to_ndarray().astype(np.float32)


def _laplacian_variance(y):
    laplace = y[1:-1, :-2] + y[1:-1, 2:] + y[:-2, 1:-1] + y[2:, 1:-1] - 4 * y[1:-1, 1:-1]
    return float(laplace.var(dtype=np.float64))


def inspect_camera(root: Path, key: str, info: dict, meta: dict, times: list, config: dict):
    """Inspect one episode using the camera's shard-local start and end times.

    Exposure and blur count images. Freeze counts comparable adjacent transitions
    in sustained low-change runs, identified by their right-hand frame. A gap
    breaks a run. File-clock errors cannot establish physical synchronization.
    """
    from av.error import FFmpegError

    try:
        return _inspect(root, key, info, meta, times, config)
    except FFmpegError as exc:
        raise ValueError(f"{key}: video decode failed: {exc}") from exc


def _inspect(root, key, info, meta, times, config):
    if (
        info.get("video_path") != VIDEO_LAYOUT
        or not key
        or "/" in key
        or "\\" in key
        or key in (".", "..")
    ):
        raise ValueError("unsupported camera layout or key")
    feature = info["features"].get(key, {})
    if not isinstance(feature, dict) or not isinstance(feature.get("info", {}), dict):
        raise ValueError(f"{key}: invalid camera metadata")
    video = feature.get("info", {})
    shape = feature.get("shape")
    if (
        feature.get("dtype") != "video"
        or not isinstance(shape, list)
        or len(shape) != 3
        or shape[-1] != 3
        or not all(natural(x) and x for x in shape[:2])
        or video.get("video.is_depth_map")
        or video.get("has_audio")
    ):
        raise ValueError(f"{key}: expected a silent RGB view")
    fps = info.get("fps")
    camera_fps = video.get("video.fps", fps)
    if not all(finite(f) and f > 0 for f in (fps, camera_fps)):
        raise ValueError(f"{key}: expected positive dataset and camera FPS")
    width = config["width"]
    if not natural(width) or width < 3:
        raise ValueError("thumbnail width must be at least 3")
    path, start, stop = _source(Path(root), key, meta)
    half_period = 0.5 / camera_fps
    gap_limit = 1.5 / min(fps, camera_fps) + EPS
    residuals, sharpness = [], []
    examples = {name: [] for name in ("missing", "exposure", "blur", "freeze")}

    def record(kind, index):
        if len(examples[kind]) < 5:
            examples[kind].append(index)

    previous = run_start = None
    prev_pts = 0.0
    exposure = blurry = frozen = windows = 0
    eligible = chain_length = 0
    chain_origin = None
    # Only store a run's start and count. Once long enough, count its full prefix.
    run_count = 0
    run_qualified = False
    matches = _matches(path, start, stop, times, half_period)
    with closing(matches):
        for i, match in enumerate(matches):
            if match is None:
                record("missing", i)
                previous = None
                run_start = None
                continue
            pts, frame, error = match
            if (frame.height, frame.width) != tuple(shape[:2]):
                raise ValueError(f"{key}: decoded dimensions differ from declared shape")
            residuals.append(error)
            y = _thumbnail(frame, width)
            clipped = np.mean((y <= config["dark"]) | (y >= config["bright"]))
            if clipped >= config["clipped_fraction"]:
                exposure += 1
                record("exposure", i)
            sharpness.append(_laplacian_variance(y))
            if sharpness[-1] < config["min_laplacian"]:
                blurry += 1
                record("blur", i)

            consecutive = previous is not None and pts - prev_pts <= gap_limit
            windows += int(consecutive)
            if not consecutive:
                chain_origin, chain_length = pts, 0
            else:
                chain_length += 1
                if pts - chain_origin + EPS >= config["freeze_seconds"]:
                    eligible += (
                        1 if prev_pts - chain_origin + EPS >= config["freeze_seconds"] else chain_length
                    )
            if consecutive and float(np.abs(y - previous).mean()) <= config["freeze_mad"]:
                if run_start is None:
                    run_start, run_count, run_qualified = prev_pts, 0, False
                run_count += 1
                if pts - run_start + EPS >= config["freeze_seconds"]:
                    added = 1 if run_qualified else run_count
                    frozen += added
                    for k in range(i - added + 1, i + 1):
                        record("freeze", k)
                    run_qualified = True
            else:
                run_start = None
            prev_pts, previous = pts, y

    p95 = float(np.percentile(residuals, 95)) if residuals else None
    return dict(
        camera=key,
        expected=len(times),
        matched=len(residuals),
        missing=len(times) - len(residuals),
        exposure_bad=exposure,
        blur_bad=blurry,
        freeze_bad=frozen,
        freeze_windows=windows,
        eligible_freeze_windows=eligible,
        examples=examples,
        laplacian_median=float(np.median(sharpness)) if sharpness else None,
        p95_ms=p95,
        p95_half_frames=p95 * camera_fps / 500 if p95 is not None else None,
    )
