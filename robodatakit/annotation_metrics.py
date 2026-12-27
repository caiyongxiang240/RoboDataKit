"""Compare a phase timeline against a review on the same episode clock."""

from collections import Counter

from .audit import finite, natural


def _trace(labels, times):
    """Expand start-inclusive phases and retain the time of each change of label."""
    phases = labels.get("phases") if isinstance(labels, dict) else None
    if (
        not phases
        or not isinstance(phases, list)
        or labels.get("outcome") not in ("success", "failure", "unknown")
    ):
        raise ValueError("expected a nonempty phase list and an outcome")
    trace, edges = [], []
    previous, left = None, -1
    for item in phases:
        if not isinstance(item, dict):
            raise ValueError("expected phase and start for each interval")
        phase, start = item.get("phase"), item.get("start")
        if not natural(start) or not left < start < len(times) or (previous is None and start != 0):
            raise ValueError("phase starts must increase from frame zero within the episode")
        if not isinstance(phase, str) or not phase.strip() or phase == previous:
            raise ValueError("phase labels must be nonempty and change at each boundary")
        if previous is not None:
            trace.extend([previous] * (start - left))
            edges.append(((previous, phase), times[start]))
        previous, left = phase, start
    trace.extend([previous] * (len(times) - left))
    return trace, edges


def _align(predicted, reference):
    """Match ordered boundaries, maximizing (pair count, negative total timing error)."""
    if predicted == reference:
        return len(predicted), 0.0
    # A cell holds the best alignment of two prefixes. A step can skip either
    # boundary or pair two equal transitions. Only the previous row is needed.
    row = [(0, 0.0)] * (len(reference) + 1)
    for transition, timestamp in predicted:
        previous, row = row, [(0, 0.0)]
        for j, (target, time) in enumerate(reference):
            best = max(previous[j + 1], row[j])
            if transition == target:
                count, score = previous[j]
                best = max(best, (count + 1, score - abs(timestamp - time)))
            row.append(best)
    count, score = row[-1]
    return count, abs(score)


def compare_labels(prediction, reference, times):
    """Count frame agreement and time errors for matched directed transitions."""
    if (
        not len(times)
        or not all(finite(t) and t >= 0 for t in times)
        or any(a >= b for a, b in zip(times, times[1:]))
    ):
        raise ValueError("expected increasing frame times in seconds")
    draft, proposed = _trace(prediction, times)
    truth, actual = _trace(reference, times)
    matching = sum(a == b for a, b in zip(draft, truth))
    matched, error = _align(proposed, actual)
    return dict(
        frames=len(times),
        matching_frames=matching,
        frame_accuracy=matching / len(times),
        matched=matched,
        extra=len(proposed) - matched,
        missed=len(actual) - matched,
        boundary_mae_s=error / matched if matched else None,
        outcome_agreement=prediction["outcome"] == reference["outcome"],
    )


_COUNTS = ("frames", "matching_frames", "matched", "extra", "missed")


def _validate_counts(metrics):
    if not isinstance(metrics, dict) or not all(natural(metrics.get(k)) for k in _COUNTS):
        raise ValueError("expected nonnegative integer comparison counts")
    frames, matching, matched, extra, missed = (metrics[k] for k in _COUNTS)
    mae = metrics.get("boundary_mae_s")
    if (
        matching > frames
        or matched + max(extra, missed) >= frames
        or not isinstance(metrics.get("outcome_agreement"), bool)
        or not finite(metrics.get("frame_accuracy"))
        or metrics["frame_accuracy"] != matching / frames
        or (matched and (not finite(mae) or mae < 0))
        or (not matched and mae is not None)
    ):
        raise ValueError("inconsistent frame or boundary comparison")


def review_summary(records):
    """Pool by frame, paired boundary and approved episode, respectively.

    The edit fraction counts all review decisions. A rejection supplies no
    reference labels and contributes only to the decision counts.
    """
    seen, totals = set(), Counter()
    error = 0.0
    for record in records:
        draft = record.get("draft_id") if isinstance(record, dict) else None
        if not isinstance(draft, str) or not draft.strip() or draft in seen:
            raise ValueError("missing or duplicate draft_id")
        seen.add(draft)
        decision = record.get("decision")
        metrics = record.get("comparison")
        if decision not in ("accepted", "edited", "rejected"):
            raise ValueError("expected a finalized decision")
        totals[decision] += 1
        if decision == "rejected":
            if metrics is not None:
                raise ValueError("a rejection cannot supply a reference comparison")
            continue
        _validate_counts(metrics)
        totals.update({k: metrics[k] for k in _COUNTS})
        totals["agreed"] += metrics["outcome_agreement"]
        if metrics["matched"]:
            error += metrics["matched"] * metrics["boundary_mae_s"]
    if not seen:
        raise ValueError("expected at least one finalized review")
    approved = totals["accepted"] + totals["edited"]
    return dict(
        total=len(seen),
        accepted=totals["accepted"],
        edited=totals["edited"],
        rejected=totals["rejected"],
        edit_fraction=totals["edited"] / len(seen),
        frame_accuracy=totals["matching_frames"] / totals["frames"] if approved else None,
        boundary_mae_s=error / totals["matched"] if totals["matched"] else None,
        outcome_agreement=totals["agreed"] / approved if approved else None,
        **{k: totals[k] for k in _COUNTS},
    )
