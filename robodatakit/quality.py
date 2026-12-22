"""Compute episode diagnostics without changing source data or review snapshots."""

from collections import Counter
from pathlib import Path

from .audit import finite, natural
from .reports import write_standalone
from .clean_plan import plan_episode
from .clean_review import read_reviews, verify_snapshot
from .quality_data import inspect_rows, manifest, read_shards
from .quality_motion import inspect_motion
from .quality_score import (
    VERSION,
    LABELS,
    dimension,
    metric,
    pooled_scores,
    profile_id,
    resolve_profile,
    summarize,
)
from .quality_video import inspect_camera


def _fraction(x, n):
    return x / n if n else 0.0


def _integrity(p, data):
    n = data["expected"]
    invalid = data["invalid"] + data["extra"]
    total = n + data["extra"]
    windows = data["intervals"]
    return dimension(
        metric(p, "invalid", invalid / total, 1, f"{invalid} / {total}，含额外行 {data['extra']}"),
        metric(
            p,
            "jitter",
            _fraction(data["jitter"], windows),
            _fraction(windows, n - 1),
            f"{data['jitter']} / {windows} 个可比较间隔，容差 ±{p['tolerance']:.0%}",
        ),
    )


def _motion(p, motion, n):
    result = {}
    for key, width in (("speed", 2), ("acceleration", 3), ("jerk", 4), ("action", 2)):
        entry = motion[key]
        count, bad = entry["total"], entry["bad"]
        cov = _fraction(count, max(0, n - width + 1)) if entry["enabled"] else 0
        desc = f"{bad} / {count} 个有效窗口" if entry["enabled"] else "未设置物理量阈值"
        if bad:
            desc += "，示例帧 " + "、".join(map(str, entry["examples"][:4]))
        result[key] = metric(p, key, _fraction(bad, count), cov, desc)
    return (
        dimension(result["speed"], result["acceleration"], result["jerk"]),
        dimension(result["action"]),
    )


def _redundancy(p, motion, n, group_size, references):
    idle = motion["idle"]
    seconds = idle["eligible_seconds"]
    enough = idle["enabled"] and seconds > 0
    idle_m = metric(
        p,
        "idle",
        min(1.0, _fraction(idle["bad"], seconds)),
        _fraction(idle["eligible_windows"], n - 1) if enough else 0,
        f"{idle['bad']:.3f} / {seconds:.3f} 秒" if enough else "未配置静止检测或有效时长不足",
    )
    comparable = bool(group_size and references >= 2)
    duplicate = metric(
        p,
        "duplicate",
        1 - 1 / group_size if comparable else None,
        int(comparable),
        f"本次 {references} 条可比较轨迹中有 {group_size} 条完全相同（含本条）"
        if comparable
        else "需要至少两条可比较的完整轨迹",
    )
    return dimension(idle_m, duplicate)


def _cameras(root, keys, info, meta, times, p):
    data = []
    for key in keys:
        try:
            view = inspect_camera(root, key, info, meta, times, p["video"])
        except (OSError, ValueError, KeyError) as e:
            # Missing required views cannot be silently removed from the sync denominator.
            view = dict(
                camera=key,
                expected=len(times),
                matched=0,
                missing=len(times),
                error=f"{type(e).__name__} · 相机文件、元数据或解码异常",
                freeze_windows=0,
                eligible_freeze_windows=0,
                p95_half_frames=None,
            )
        data.append(view)
    return data


def _views(p, cams, n):
    """Use the worst observed camera per risk, and all declared cameras for coverage."""
    matched = sum(c["matched"] for c in cams)
    total = n * len(cams)

    def worst(key, hits, trials, capacity):
        available = [c for c in cams if c[trials]]
        if not available or not capacity:
            return metric(p, key, None, 0, "没有可比较的画面或时长不足")
        view = max(available, key=lambda c: c[hits] / c[trials])
        return metric(
            p,
            key,
            view[hits] / view[trials],
            sum(c[trials] for c in cams) / capacity,
            f"{view['camera']} · {view[hits]} / {view[trials]}",
        )

    video = dimension(
        worst("exposure", "exposure_bad", "matched", total),
        worst("blur", "blur_bad", "matched", total),
        worst("freeze", "freeze_bad", "eligible_freeze_windows", (n - 1) * len(cams)),
    )
    unsynced = worst("missing", "missing", "expected", total)
    peak = max((c for c in cams if c["matched"]), key=lambda c: c["p95_half_frames"], default=None)
    skew = metric(
        p,
        "skew",
        peak["p95_half_frames"] if peak else None,
        _fraction(matched, total),
        f"{peak['camera']} · {peak['p95_ms']:.4f} ms，按相机半帧归一化"
        if peak
        else "没有可计算时间偏差的画面",
    )
    return video, dimension(unsynced, skew)


def _review(p, n, snapshot):
    if snapshot is None:
        return dimension(metric(p, "confirmed", None, 0, "没有审核快照")), None
    doc, digest = snapshot
    plan = plan_episode(n, doc["events"], min_frames=1, unresolved="keep")
    counts, total = plan["counts"], len(doc["events"])
    done = counts["confirmed"] + counts["dismissed"]
    bad = plan["removed_frames"]
    detail = f"已判定 {done} / {total} 条，确认区间并集覆盖 {bad} / {n} 帧" if total else "无审核事件"
    m = metric(p, "confirmed", bad / n, _fraction(done, total), detail)
    return dimension(m), dict(
        counts=counts,
        total=total,
        decided=done,
        confirmed_frames=bad,
        intervals=plan["removed"],
        review_sha256=digest,
        run_id=doc["run_id"],
    )


def _status(row, p):
    raw = row["evidence"]
    g = p["gates"]
    a = raw["integrity"]
    hard, soft = [], []
    if a["error"]:
        hard.append(a["error"])
    if a["invalid"] or a["extra"]:
        hard.append(f"无效或缺失 {a['invalid']} 个帧位，额外 {a['extra']} 行")
    if a["jitter"]:
        soft.append(f"有 {a['jitter']} 个采样间隔超出容差")
    for view in raw["cameras"]:
        if view.get("error"):
            hard.append(f"{view['camera']} · {view['error']}")
        elif view["missing"]:
            target = hard if view["missing"] / row["frames"] > g["block_missing"] else soft
            target.append(f"{view['camera']} 有 {view['missing']} 帧未匹配")
        if view["matched"] and view["p95_half_frames"] > g["review_skew"]:
            soft.append(f"{view['camera']} P95 时间误差超过复核线")
    if raw["duplicate_group_size"] > 1:
        soft.append("存在完全相同的数值轨迹，请核对来源")
    review = raw["review"]
    if review:
        if review["confirmed_frames"]:
            soft.append(f"人工确认覆盖 {review['confirmed_frames']} 帧")
        if review["total"] > review["decided"]:
            soft.append(f"待审或存疑 {review['total'] - review['decided']} 条")
    if row["coverage"] < g["min_coverage"] or row["score"] is None:
        soft.append("评分证据覆盖率不足")
    if row["score"] is not None and row["score"] < g["min_score"]:
        soft.append("综合分低于初筛线")
    for key, d in row["dimensions"].items():
        if p["weights"][key] and d["score"] is not None and d["score"] < g["min_dimension"]:
            soft.append(f"{LABELS[key]}低于单项初筛线")
        elif p["weights"][key]:
            soft.extend(f"{m['label']}达到零分阈值" for m in d["metrics"] if m["score"] == 0)
    return ("blocked" if hard else "review" if soft else "ok"), hard + soft


def score_dataset(
    root,
    profile,
    *,
    reviews=None,
    episodes=None,
    title=None,
    note="",
    review_cameras=None,
    review_max_skew_ms=None,
    review_config=None,
    review_tolerance=0.2,
):
    """Scan all or selected episodes. Supplied v0.4 reviews must verify against the raw data."""
    root = Path(root).resolve()
    p = resolve_profile(profile)
    info, meta, paths = manifest(root, p["tolerance"])
    ids = list(meta) if episodes is None else list(episodes)
    if not ids or any(not natural(ep) or ep not in meta for ep in ids) or len(ids) != len(set(ids)):
        raise ValueError("select distinct, available episode IDs")
    ids.sort()
    keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    if any(not k or "/" in k or "\\" in k or k in (".", "..") for k in keys):
        raise ValueError("invalid camera identifier")
    review_keys = keys if review_cameras is None else list(review_cameras)
    if set(review_keys) - set(keys) or len(set(review_keys)) != len(review_keys):
        raise ValueError("unknown or duplicate review camera")
    if (
        not finite(review_tolerance)
        or not 0 <= review_tolerance <= 1
        or (
            review_max_skew_ms is not None and (not finite(review_max_skew_ms) or review_max_skew_ms < 0)
        )
    ):
        raise ValueError("invalid review time settings")
    snapshots = read_reviews(reviews) if reviews else {}
    if snapshots.keys() - set(ids):
        raise ValueError("review for an episode outside this scoring run")
    digests, records, fingerprints = {}, {}, {}
    for ep, rows, error in read_shards(root, info, paths, ids):
        manifest_row = meta[ep]
        n = manifest_row["length"]
        dense, times, fp, audit = inspect_rows(rows, info, manifest_row, p["tolerance"], error)
        if fp:
            fingerprints[ep] = fp
        if ep in snapshots:
            verify_snapshot(
                root,
                info,
                manifest_row,
                snapshots[ep][0],
                review_keys,
                digests,
                tolerance=review_tolerance,
                max_skew_ms=review_max_skew_ms,
                config=review_config,
            )
        review_dim, decision = _review(p, n, snapshots.get(ep))
        motion = inspect_motion(dense, info, p["trajectory"], p["tolerance"])
        cams = _cameras(root, keys, info, manifest_row, times, p)
        motion_dim, action_dim = _motion(p, motion, n)
        video_dim, sync_dim = _views(p, cams, n)
        dims = dict(
            integrity=_integrity(p, audit),
            motion=motion_dim,
            action=action_dim,
            video=video_dim,
            sync=sync_dim,
            redundancy=None,
            review=review_dim,
        )
        records[ep] = dict(
            episode=ep,
            frames=n,
            dimensions=dims,
            evidence=dict(integrity=audit, motion=motion, cameras=cams, review=decision),
        )

    counts = Counter(fingerprints.values())
    output = []
    for ep in ids:
        row = records[ep]
        size = counts.get(fingerprints.get(ep), 0)
        row["evidence"].update(duplicate_group_size=size, comparable_episodes=len(fingerprints))
        row["dimensions"]["redundancy"] = _redundancy(
            p, row["evidence"]["motion"], row["frames"], size, len(fingerprints)
        )
        row.update(pooled_scores(row["dimensions"], p["weights"]))
        row["status"], row["reasons"] = _status(row, p)
        output.append(row)
    return dict(
        schema=VERSION,
        title=title or root.name,
        note=note,
        fps=info["fps"],
        profile_id=profile_id(p),
        profile=p,
        weights=p["weights"],
        cameras=keys,
        summary=summarize(output, p["weights"]),
        episodes=output,
    )


def write_report(report, root, *, json_path=None, html_path=None):
    """Write new files only. Embed a script-safe JSON payload, never frame pixels or notes."""
    write_standalone(report, root, json_path, html_path, "score.html", "___QUALITY_JSON___")
