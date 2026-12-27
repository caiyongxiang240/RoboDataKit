"""One LeRobot v3 episode -> PTS-matched, self-contained, offline replay."""

from bisect import bisect_left
import base64
import hashlib
from importlib.resources import files
from io import BytesIO
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

from .audit import COLUMNS, EPISODE, LAYOUT, finite, load_info, natural, normalize_vectors
from .trajectory import TrajectoryMonitor, _vector

VIDEO_LAYOUT = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPS = 1e-6


def _manifest(root, episode, keys):
    # Data, video and metadata shards can all have different file numbers.
    fields = list(EPISODE) + [
        f"videos/{k}/{field}"
        for k in keys
        for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ]
    matches = []
    for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(path) as pf:
            absent = set(fields) - set(pf.schema_arrow.names)
            if absent:
                raise ValueError(f"{path.name}: missing {sorted(absent)}")
        matches.extend(
            pq.read_table(path, columns=fields, filters=[("episode_index", "=", episode)]).to_pylist()
        )
    if len(matches) != 1:
        raise ValueError(f"expected one manifest row for episode {episode}, found {len(matches)}")
    row = matches[0]
    if not all(natural(row[k]) for k in EPISODE) or row["length"] <= 0:
        raise ValueError("invalid episode manifest")
    if row["dataset_to_index"] - row["dataset_from_index"] != row["length"]:
        raise ValueError("episode length differs from declared span")
    return row


def _traces(root, info, meta, tolerance, review_config=None):
    path = LAYOUT.format(chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"])
    ep = meta["episode_index"]
    rows = pq.read_table(
        root / path, columns=list(COLUMNS), filters=[("episode_index", "=", ep)]
    ).to_pylist()
    if not rows:
        raise ValueError(f"episode {ep} has no frames in {path}")
    n = len(rows)
    frames, times, q = [], [], []
    v, a = [None] * n, [None] * n
    reviewing = review_config is not None
    flags = []
    if reviewing:
        u, du = [None] * n, [None] * n

    def flag(rule, detail, **event):
        # The audit CLI truncates its examples. The reviewer needs EVERY hit.
        flags.append(dict(rule=rule, detail=detail, **event))

    def collect(rule, sample, value):
        # v0.2 assigns velocity to the right frame and acceleration to the middle.
        if rule == "joint_speed":
            v[sample.loc["slot"]] = value.tolist()
        elif rule == "joint_acceleration":
            a[sample.loc["slot"]] = value.tolist()
        elif reviewing and rule == "action_jump":
            du[sample.loc["slot"]] = value.tolist()

    motion = TrajectoryMonitor(
        review_config if reviewing else {}, info, tolerance, flag, on_measure=collect
    )
    for i, row in enumerate(rows):
        normalize_vectors(row, info)
        t, fid = row["timestamp"], row["frame_index"]
        if not finite(t) or t < 0 or (i and t <= times[-1]):
            raise ValueError(f"invalid/non-increasing timestamp at episode {ep}, row {i}")
        if not natural(fid) or (i and fid <= frames[-1]):
            raise ValueError(f"invalid/non-increasing frame_index at row {i}")
        if (
            not natural(row["index"])
            or fid >= meta["length"]
            or row["index"] != meta["dataset_from_index"] + fid
        ):
            raise ValueError(f"inconsistent global index at episode {ep}, row {i}")
        times.append(float(t))
        frames.append(fid)
        values = _vector(row["observation.state"], motion.nq)
        q.append(None if values is None else values.tolist())
        if reviewing:
            action = _vector(row["action"], motion.nu)
            u[i] = None if action is None else action.tolist()
        motion.push(row, {"file": path, "episode": ep, "frame": fid, "slot": i})
    motion.reset()  # Flush a qualified stationary segment ending on the last sample.
    names = motion.names.get("observation.state", [f"axis {i}" for i in range(motion.nq)])
    result = dict(
        episode=ep,
        fps=info["fps"],
        frames=frames,
        times=times,
        q=q,
        v=v,
        a=a,
        axes=names,
        data_file=path,
        missing_rows=meta["length"] - n,
        tolerance=tolerance,
        global_start=meta["dataset_from_index"],
    )
    if reviewing:
        result.update(
            u=u,
            du=du,
            flags=flags,
            action_axes=motion.names.get("action", [f"action {i}" for i in range(motion.nu)]),
        )
    return result


def _nearest(pts, target, limit_s):
    """Match within a half-open clip already isolated by the decoder. Earlier wins ties."""
    k = bisect_left(pts, target)
    if not pts:
        return None
    if k == len(pts) or (k and target - pts[k - 1] <= pts[k] - target + 1e-12):
        k -= 1
    return k if abs(pts[k] - target) <= limit_s + 1e-12 else None


def _decode_clip(path, start, stop, width):
    try:
        import av
        import PIL.Image  # noqa: F401 - frame.to_image() requires Pillow
    except ImportError as exc:
        raise ImportError("install the video extras with pip install '.[replay]'") from exc
    stamps, images = [], []
    invalid_pts = 0
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"no video stream in {path}")
        stream = container.streams.video[0]
        clock = stream.time_base
        origin = (stream.start_time or 0) * clock
        # Seek can land before the clip. Decode in presentation order and trim.
        offset = (stream.start_time or 0) + math.floor(start / float(clock))
        if start > 0:
            container.seek(offset, stream=stream, backward=True, any_frame=False)
        for frame in container.decode(video=0):
            if frame.pts is None or frame.time_base is None:
                invalid_pts += 1
                continue
            stamp = float(frame.pts * frame.time_base - origin)
            if stamp < start - EPS:
                continue
            if stamp >= stop - EPS:
                break
            if stamps and stamp <= stamps[-1]:
                invalid_pts += 1
                continue
            if width is None:  # Clean preflight only needs the clock, never preview JPEGs.
                images.append(None)
                stamps.append(stamp)
                continue
            w = min(width, frame.width)
            h = max(1, round(frame.height * w / frame.width))
            image = frame.reformat(width=w, height=h, format="rgb24").to_image()
            with BytesIO() as fp:
                image.save(fp, format="JPEG", quality=83)
                images.append(base64.b64encode(fp.getvalue()).decode("ascii"))
            stamps.append(stamp)
        return stamps, images, str(clock), float(origin), invalid_pts


def _camera(root, info, meta, key, times, width, max_skew_ms):
    prefix = f"videos/{key}/"
    chunk, part, start, stop = (
        meta[prefix + x] for x in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    )
    if (
        not natural(chunk)
        or not natural(part)
        or not (finite(start) and finite(stop) and 0 <= start < stop)
    ):
        raise ValueError(f"invalid video mapping for {key}")
    relative = VIDEO_LAYOUT.format(video_key=key, chunk_index=chunk, file_index=part)
    path = root / relative
    if not path.is_file():
        raise FileNotFoundError(f"missing {relative}. Download the video shards as well as the tables.")
    video_info = info["features"][key].get("info") or {}
    fps = video_info.get("video.fps", info["fps"])
    if not finite(fps) or fps <= 0:
        raise ValueError(f"invalid video fps for {key}")
    limit = 500 / fps + EPS * 1000 if max_skew_ms is None else max_skew_ms
    stamps, imgs, base, origin, invalid = _decode_clip(path, start, stop, width)
    pts, images, residuals = [], [], []
    for t in times:
        target = start + t
        k = _nearest(stamps, target, limit / 1000) if target < stop - EPS else None
        pts.append(None if k is None else stamps[k])
        images.append(None if k is None else imgs[k])
        residuals.append(None if k is None else (stamps[k] - target) * 1000)
    return dict(
        key=key,
        path=relative,
        start=start,
        stop=stop,
        pts=pts,
        images=images,
        skew_ms=residuals,
        limit_ms=limit,
        time_base=base,
        stream_origin_s=origin,
        missing=pts.count(None),
        invalid_pts=invalid,
        decoded=len(stamps),
    )


def build_replay(
    root, episode=1, *, max_skew_ms=None, width=400, tolerance=0.2, cameras=None, review_config=None
):
    """Return aligned arrays for one episode, each entry keyed by the same row slot."""
    root = Path(root).resolve()
    if not natural(episode) or not natural(width) or width == 0:
        raise ValueError("episode must be a nonnegative integer and width must be positive")
    if max_skew_ms is not None and (not finite(max_skew_ms) or max_skew_ms < 0):
        raise ValueError("max_skew_ms must be nonnegative and finite")
    if not finite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("tolerance must be between 0 and 1")
    info = load_info(root)
    known = [
        k
        for k, feature in info["features"].items()
        if isinstance(feature, dict) and feature.get("dtype") == "video"
    ]
    keys = known if cameras is None else list(dict.fromkeys(cameras))
    if not keys or any(
        k not in known or not k or "/" in k or "\\" in k or k in (".", "..") for k in keys
    ):
        raise ValueError(f"choose at least one valid video feature from {known}")
    if info.get("video_path") != VIDEO_LAYOUT:
        raise ValueError("only the default v3.0 video layout is supported")
    meta = _manifest(root, episode, keys)
    result = _traces(root, info, meta, tolerance, review_config)
    result["cameras"] = [_camera(root, info, meta, k, result["times"], width, max_skew_ms) for k in keys]
    if review_config is not None:
        _attach_review(root, result, review_config, {})
    return result


def _attach_review(root, result, config, digests):
    """Use the exact v0.4 identity for previews and clean preflight."""
    from .review import prepare_review

    for cam in result["cameras"]:
        path = root / cam["path"]
        if path not in digests:
            digest = hashlib.sha256()
            with path.open("rb") as src:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    digest.update(chunk)
            digests[path] = digest.hexdigest()
        cam["source_id"] = digests[path]
    result["review"] = prepare_review(result, config, result.pop("flags"))


def write_replay(root, output, episode=1, **options):
    """Write one offline replay. Never overwrite a file or write into the input dataset."""
    dest = Path(output)
    if dest.resolve().is_relative_to(Path(root).resolve()) or dest.suffix.lower() != ".html":
        raise ValueError("choose a new .html file outside the dataset")
    if dest.exists():
        raise FileExistsError(f"output exists: {dest}")
    data = build_replay(root, episode=episode, **options)
    template = files("robodatakit").joinpath("player.html").read_text(encoding="utf-8")
    if "review" in data:
        for asset in ("review.css", "review.html", "review_store.js", "review.js"):
            source = files("robodatakit").joinpath(asset).read_text(encoding="utf-8")
            template = template.replace("/*" + asset + "*/", source)
        template = template.replace("Synchronized replay", "Anomaly review")
    else:
        template = template.replace("/*review.html*/", "")
    payload = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    with dest.open("x", encoding="utf-8") as out:
        out.write(template.replace("___REPLAY_PAYLOAD___", payload))
    return data
