"""Review-driven v3 export. Plan first, verify in a sibling directory, then publish."""

from pathlib import Path
import tempfile
import shutil

from .audit import check, finite, load_info
from .clean_plan import plan_episode
from .clean_review import read_reviews, verify_snapshot
from .clean_tables import (
    REPORT,
    make_piece,
    read_episode,
    remap_splits,
    save_json,
    source_meta,
    source_tasks,
    write_tables,
)
from .clean_video import write_camera
from .conversion_lineage import preserve_conversion
from .replay import VIDEO_LAYOUT


def _destination(root, output):
    if not output:
        raise ValueError("provide --output NEW_DIR, or use --dry-run")
    out = Path(output)
    if out.is_symlink() or out.exists() or out.resolve().is_relative_to(root):
        raise ValueError("output must be a new directory outside the source dataset")
    return out.resolve()


def clean_dataset(
    root,
    reviews,
    output=None,
    *,
    dry_run=False,
    mode="trim",
    pad=0,
    min_frames=2,
    drop_fraction=None,
    unresolved="error",
    unreviewed="exclude",
    tolerance=0.2,
    max_skew_ms=None,
    review_cameras=None,
    config=None,
):
    """Validate one v0.4 JSON per reviewed episode. All report ranges are [start, stop).

    By default export only reviewed episodes, require resolved candidates, and split
    around confirmed spans. A dry run can return an empty plan. An export cannot.
    """
    root = Path(root).resolve()
    if dry_run and output is not None:
        raise ValueError("choose dry_run or an export directory")
    if not dry_run:
        out = _destination(root, output)
    if unreviewed not in ("error", "exclude", "keep"):
        raise ValueError("expected unreviewed=exclude, error or keep")
    if not finite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("tolerance must be between 0 and 1")
    if max_skew_ms is not None and (not finite(max_skew_ms) or max_skew_ms < 0):
        raise ValueError("invalid PTS tolerance")
    docs = read_reviews(reviews)
    info = load_info(root)
    keys, source = source_meta(root, info)
    views = keys if review_cameras is None else list(dict.fromkeys(review_cameras))
    if not views or not set(views) <= set(keys):
        raise ValueError("unknown review camera")
    if not docs.keys() <= source.keys():
        raise ValueError("review references a missing episode")
    missing = sorted(source.keys() - docs.keys())
    if missing and unreviewed == "error":
        raise ValueError(f"missing reviews for {len(missing)} episodes")
    knobs = dict(
        mode=mode, pad=pad, min_frames=min_frames, drop_fraction=drop_fraction, unresolved=unresolved
    )
    policy = dict(
        knobs,
        unreviewed=unreviewed,
        tolerance=tolerance,
        max_skew_ms=max_skew_ms,
        review_cameras=views,
        exported_cameras=keys,
    )
    report = dict(
        schema="robodatakit.clean/1",
        intervals="[start,stop)",
        policy=policy,
        source_frames=info["total_frames"],
        source_episodes=len(source),
        reviewed_episodes=len(docs),
        unreviewed_episodes=missing,
        plans=[],
        segments=[],
        output_frames=0,
        dry_run=dry_run,
    )
    tasks, vocab, pieces, digests = source_tasks(root), {}, [], {}
    for ep in sorted(source):
        meta = source[ep]
        if ep not in docs:
            if unreviewed == "exclude":
                continue
            plan = plan_episode(meta["length"], [], **knobs)
            plan.update(reviewed=False)
        else:
            doc, fingerprint = docs[ep]
            verify_snapshot(
                root,
                info,
                meta,
                doc,
                views,
                digests,
                tolerance=tolerance,
                max_skew_ms=max_skew_ms,
                config=config,
            )
            try:
                plan = plan_episode(meta["length"], doc["events"], **knobs)
            except ValueError as exc:
                raise ValueError(f"episode {ep}: {exc}") from exc
            plan.update(reviewed=True, run_id=doc["run_id"], review_sha256=fingerprint)
        plan.update(source_episode=ep)
        report["plans"].append(plan)
        if not plan["kept"]:
            continue
        table = read_episode(root, info, meta, tasks)
        for lo, hi in plan["kept"]:
            item = make_piece(
                table,
                meta,
                lo,
                hi,
                len(pieces),
                report["output_frames"],
                int(info["fps"]),
                tasks,
                vocab,
                info["features"],
            )
            pieces.append(item)
            report["segments"].append(item["segment"])
            report["output_frames"] += hi - lo
    report["output_episodes"] = len(pieces)
    report["splits"] = remap_splits(info, report["segments"])
    report["selected_frames"] = sum(p["length"] for p in report["plans"])
    report["excluded_by_scope"] = report["source_frames"] - report["selected_frames"]
    report["cut_frames"] = report["selected_frames"] - report["output_frames"]
    report["dropped_episodes"] = [p["source_episode"] for p in report["plans"] if not p["kept"]]
    if dry_run:
        return report
    if not pieces:
        raise ValueError("no frames remain. Use --dry-run to inspect the empty plan")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".robodatakit-", dir=out.parent))
    try:
        videos = {}
        for key in keys:
            path = stage / VIDEO_LAYOUT.format(video_key=key, chunk_index=0, file_index=0)
            videos[key] = write_camera(root, path, key, info, pieces, max_skew_ms=max_skew_ms)
        report["video"] = {
            key: {k: v for k, v in result.items() if k not in ("stats", "frame_map")}
            for key, result in videos.items()
        }
        write_tables(stage, info, pieces, vocab, videos, report)
        preserve_conversion(root, stage)
        audit = check(stage)
        if audit["status"] != "PASS":
            raise ValueError(f"output validation failed: {audit['examples'][:2]}")
        report["table_audit"] = audit["status"]
        save_json(stage / REPORT, report)
        _destination(root, out)
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return report
