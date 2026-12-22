"""Publish two independent local LeRobot v3 datasets after both pass validation."""

from pathlib import Path
import shutil
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq

from .audit import check, load_info, natural
from .clean import _destination
from .clean_tables import (
    MAP,
    make_piece,
    read_episode,
    save_json,
    source_meta,
    source_tasks,
    write_tables,
)
from .clean_video import write_camera
from .conversion_lineage import preserve_conversion
from .curate_split import lineage_origins
from .replay import VIDEO_LAYOUT


def _selected(report, meta, origins):
    """Recheck the actual selection before materializing either split."""
    if report.get("leakage", {}).get("passed") is not True:
        raise ValueError("export requires a passed leakage audit")
    records = {}
    for row in report["episodes"]:
        ep = row["episode"]
        if not natural(ep) or ep in records or ep not in meta:
            raise ValueError("duplicate or unknown episode in curation report")
        records[ep] = row
    splits = {}
    seen, groups, parents = set(), set(), set()
    for split in ("train", "validation"):
        ids = report[split + "_ids"]
        if (
            not ids
            or not all(natural(ep) and ep in records for ep in ids)
            or ids != sorted(set(ids))
            or seen.intersection(ids)
        ):
            raise ValueError("expected disjoint nonempty sorted episode IDs for both splits")
        current = [records[ep].get("group") for ep in ids]
        if not all(natural(group) for group in current) or groups.intersection(current):
            raise ValueError("unknown group or shared group across splits")
        sources = {origins.get(ep, ep) for ep in ids}
        if parents & sources:
            raise ValueError("shared origin episode across splits")
        for ep in ids:
            if records[ep].get("frames", meta[ep]["length"]) != meta[ep]["length"]:
                raise ValueError(f"episode {ep}: source length differs from plan")
        seen.update(ids)
        groups.update(current)
        parents.update(sources)
        splits[split] = ids
    return splits


def _origin_frames(root, origins, meta):
    """Follow v0.5 or v0.8 frame-level links when present. Never infer missing ancestry."""
    if not origins:
        return None
    with pq.ParquetFile(root / MAP) as pf:
        names = pf.schema_arrow.names
        prefix = "origin_" if "origin_episode" in names else "source_"
        columns = ["episode_index", "frame_index", prefix + "frame", prefix + "index"]
        if not set(columns).issubset(names):
            return {}
        rows = {}
        data = pf.read(columns=columns).to_pydict()
        for ep, frame, old_frame, old_idx in zip(*(data[k] for k in columns)):
            if (
                not natural(old_frame)
                or not natural(old_idx)
                or frame >= meta[ep]["length"]
                or (ep, frame) in rows
            ):
                raise ValueError("invalid parent frame lineage")
            rows[ep, frame] = (old_frame, old_idx)
    return rows


def _finish_lineage(out, ids, meta, origins, frames):
    """Retain both the immediate input (source_*) and earliest known origin (origin_*)."""
    table = pq.read_table(out / MAP)
    source = table["source_episode"].to_pylist()
    local = table["source_frame"].to_pylist()
    if source != [ep for ep in ids for _ in range(meta[ep]["length"])]:
        raise ValueError("exported episode mapping disagrees with plan")
    table = table.append_column("origin_episode", pa.array([origins.get(ep, ep) for ep in source]))
    if frames is None:
        for suffix in ("frame", "index"):
            table = table.append_column("origin_" + suffix, table["source_" + suffix])
    elif frames:
        pairs = [frames[ep, i] for ep, i in zip(source, local)]
        for j, suffix in enumerate(("frame", "index")):
            table = table.append_column("origin_" + suffix, pa.array([p[j] for p in pairs]))
    pq.write_table(table, out / MAP)
    if not pq.read_table(out / MAP).equals(table):
        raise ValueError("extended lineage did not round-trip")


def _materialize(root, out, split, ids, info, meta, cameras, tasks, origins, frames, seen_pts):
    # A fresh task vocabulary, offsets, videos and statistical moments for each split.
    vocab, pieces, offset = {}, [], 0
    for number, ep in enumerate(ids):
        row = meta[ep]
        table = read_episode(root, info, row, tasks, infer_names=True)
        piece = make_piece(
            table,
            row,
            0,
            row["length"],
            number,
            offset,
            int(info["fps"]),
            tasks,
            vocab,
            info["features"],
        )
        pieces.append(piece)
        offset += row["length"]
    videos = {}
    for key in cameras:
        target = out / VIDEO_LAYOUT.format(video_key=key, chunk_index=0, file_index=0)
        video = write_camera(root, target, key, info, pieces)
        # PTS alone is not a unique source key when there are multiple video shards.
        for piece in pieces:
            m, segment = piece["meta"], piece["segment"]
            src = root / VIDEO_LAYOUT.format(
                video_key=key,
                chunk_index=m[f"videos/{key}/chunk_index"],
                file_index=m[f"videos/{key}/file_index"],
            )
            file = src.resolve()
            for i in range(segment["dataset_from_index"], segment["dataset_to_index"]):
                ref = file, video["frame_map"][i][0]
                if ref in seen_pts:
                    raise ValueError(f"{key}: source video frame shared by multiple samples")
                seen_pts.add(ref)
        videos[key] = video
    splits = {split: f"0:{len(ids)}"}
    write_tables(out, info, pieces, vocab, videos, dict(output_frames=offset, splits=splits))
    _finish_lineage(out, ids, meta, origins, frames)
    preserve_conversion(root, out)
    audit = check(out)
    if audit["status"] != "PASS":
        raise ValueError(f"{split} table audit failed: {audit['examples'][:2]}")
    return dict(
        episodes=len(ids),
        frames=offset,
        source_ids=ids,
        cameras=cameras,
        tasks=list(vocab),
        table_audit=audit["status"],
        video={
            key: dict(written=v["written"], max_abs_skew_ms=v["max_abs_skew_ms"])
            for key, v in videos.items()
        },
    )


def export_subsets(root, output, report):
    """Create OUTPUT/{train,validation,curation.json} or leave OUTPUT absent on failure.

    Each split has its own local IDs. Train and evaluate using training statistics,
    resolving task IDs by text via the split's task list.
    """
    root = Path(root).resolve()
    out = _destination(root, output)
    info = load_info(root)
    cameras, meta = source_meta(root, info, allow_table_only=True)
    if not cameras:
        info["video_path"] = None
    origins = lineage_origins(root, info)
    splits = _selected(report, meta, origins)
    frames = _origin_frames(root, origins, meta)
    tasks, seen_pts = source_tasks(root), set()
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".robodatakit-", dir=out.parent))
    try:
        exports = {
            name: _materialize(
                root, stage / name, name, ids, info, meta, cameras, tasks, origins, frames, seen_pts
            )
            for name, ids in splits.items()
        }
        save_json(stage / "curation.json", {**report, "export": exports})
        _destination(root, out)
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return exports
