"""Plan cuts in a verified, dense episode without reading or writing any files."""

from .audit import natural


def _merge(spans):
    """Union half-open intervals, including those sharing an endpoint."""
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return merged


def _complement(length, removed):
    cursor = 0
    for lo, hi in removed:
        if cursor < lo:
            yield [cursor, lo]
        cursor = hi
    if cursor < length:
        yield [cursor, length]


def plan_episode(
    length, events, *, mode="trim", pad=0, min_frames=2, drop_fraction=None, unresolved="error"
):
    """Plan one source episode whose frame IDs are exactly 0 .. length-1.

    The caller verifies the snapshot against the source before planning. Review
    endpoints are inclusive. All returned spans are half-open local frame ranges.
    Each kept span must become a separate output episode.

    removed_frames counts only the union of padded confirmed spans, even for an
    episode dropped in full. The total number excluded is length - kept_frames.
    Setting unresolved='keep' allows open reviews but never overrides a cut.
    """
    if not natural(length) or not length:
        raise ValueError("length must be a positive frame count")
    if not natural(pad) or not natural(min_frames) or not min_frames:
        raise ValueError("pad must be a nonnegative integer and min_frames a positive integer")
    if mode not in ("trim", "drop") or unresolved not in ("error", "keep"):
        raise ValueError("expected mode trim/drop and unresolved error/keep")
    if drop_fraction is not None and (
        type(drop_fraction) not in (int, float) or not 0 < drop_fraction <= 1
    ):
        raise ValueError("drop_fraction must be in (0, 1]")

    counts = dict(confirmed=0, dismissed=0, pending=0, uncertain=0)
    spans, confirmed_ids, seen = [], [], set()
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("review"), dict):
            raise ValueError("expected an event with a review")
        key = event.get("id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("missing or duplicate review event ID")
        seen.add(key)
        start, end = event.get("frame"), event.get("end_frame")
        if not natural(start) or not natural(end) or not start <= end < length:
            raise ValueError(f"invalid review frame range for {key}")
        status = event["review"].get("status")
        if not isinstance(status, str) or status not in counts:
            raise ValueError(f"invalid review status for {key}")
        counts[status] += 1
        if status == "confirmed":
            spans.append((max(0, start - pad), min(length, end + 1 + pad)))
            confirmed_ids.append(key)

    if unresolved == "error" and (counts["pending"] or counts["uncertain"]):
        raise ValueError(
            f"unresolved reviews: {counts['pending']} pending, {counts['uncertain']} uncertain"
        )

    removed = _merge(spans)
    removed_frames = sum(hi - lo for lo, hi in removed)
    kept, too_short, reason = [], [], None
    if mode == "drop" and removed:
        reason = "confirmed"
    elif drop_fraction is not None and removed_frames / length >= drop_fraction:
        reason = "drop_fraction"
    else:
        for lo, hi in _complement(length, removed):
            if hi - lo < min_frames:
                too_short.append([lo, hi])
            else:
                kept.append([lo, hi])
        if not kept:
            reason = "too_short" if too_short else "fully_removed"

    return dict(
        length=length,
        counts=counts,
        confirmed_ids=sorted(confirmed_ids),
        removed=removed,
        removed_frames=removed_frames,
        kept=kept,
        kept_frames=sum(hi - lo for lo, hi in kept),
        too_short=too_short,
        drop_reason=reason,
    )
