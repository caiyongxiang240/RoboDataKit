"""Compare person detections and physical estimates on a fixed sequence of annotated views."""

from math import ceil, degrees, fsum, pi, sqrt, tau

from .audit import finite, natural


def _objects(items, *, predictions):
    if not isinstance(items, list):
        raise ValueError("expected a list of objects per frame")
    ids = set()
    for item in items:
        box = item.get("box") if isinstance(item, dict) else None
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(map(finite, box)):
            raise ValueError("expected four finite box coordinates")
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1)
        if x2 <= x1 or y2 <= y1 or not finite(area) or area <= 0:
            raise ValueError("expected a box with positive width, height and finite area")
        bearing = item.get("bearing_rad")
        distance = item.get("range_m")
        if bearing is not None and not finite(bearing):
            raise ValueError("expected a finite bearing in radians")
        if distance is not None and (not finite(distance) or distance <= 0):
            raise ValueError("expected a positive range in meters")
        if predictions:
            if not finite(item.get("score")) or not 0 <= item["score"] <= 1:
                raise ValueError("expected a prediction score in [0, 1]")
        else:
            if not natural(item.get("id")) or item["id"] in ids:
                raise ValueError("expected distinct nonnegative truth IDs within each frame")
            ids.add(item["id"])


def _iou(a, b):
    """Intersect continuous boxes. Shared edges have zero area."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    common = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return common / (area_a + (area_b - common))


def _match(frame, score_threshold, iou_threshold):
    truth, predictions = frame.get("truth"), frame.get("predictions")
    _objects(truth, predictions=False)
    _objects(predictions, predictions=True)
    candidates = [i for i, p in enumerate(predictions) if p["score"] >= score_threshold]
    available = list(range(len(truth)))
    matches, extras = [], []
    # Stable sorting and a strict improvement rule break both ties in source order.
    for i in sorted(candidates, key=lambda i: -predictions[i]["score"]):
        p = predictions[i]
        best, overlap = None, 0.0
        for j in available:
            value = _iou(p["box"], truth[j]["box"])
            if value > overlap:
                best, overlap = j, value
        if overlap < iou_threshold:
            extras.append(i)
            continue
        available.remove(best)
        t = truth[best]
        bearing = distance = None
        if p.get("bearing_rad") is not None and t.get("bearing_rad") is not None:
            delta = (p["bearing_rad"] % tau) - (t["bearing_rad"] % tau)
            bearing = degrees((delta + pi) % tau - pi)
        if p.get("range_m") is not None and t.get("range_m") is not None:
            distance = p["range_m"] - t["range_m"]
        matches.append(
            dict(
                prediction=i, truth=best, iou=overlap, bearing_error_deg=bearing, range_error_m=distance
            )
        )
    return dict(
        sequence=frame["sequence"],
        frame=frame["frame"],
        tp=len(matches),
        fp=len(extras),
        fn=len(available),
        matches=matches,
        unmatched_truth=available,
        unmatched_predictions=extras,
    )


def _errors(values):
    """Pool valid pairs independently for each quantity and use the nearest-rank percentile."""
    errors = [v for v in values if v is not None]
    n = len(errors)
    if not n:
        return dict(count=0, mae=None, bias=None, rmse=None, p95_abs=None)
    absolute = sorted(map(abs, errors))
    scale = absolute[-1] or 1
    return dict(
        count=n,
        mae=fsum(v / n for v in absolute),
        bias=fsum(v / n for v in errors),
        rmse=scale * sqrt(fsum((v / scale) ** 2 for v in errors) / n),
        p95_abs=absolute[ceil(0.95 * n) - 1],
    )


def _misses(missing):
    """End a run at a match, a gap in the frame numbers or a break in visibility."""
    runs = []
    expected = None
    for sequence, identity, frame in sorted(missing):
        if expected == (sequence, identity, frame):
            runs[-1]["stop"] += 1
            runs[-1]["length"] += 1
        else:
            runs.append(dict(sequence=sequence, id=identity, start=frame, stop=frame + 1, length=1))
        expected = sequence, identity, frame + 1
    return runs


def evaluate_frames(frames, *, score_threshold=0.5, iou_threshold=0.5):
    """Match boxes by confidence and intersection over union on the original frame clock.

    Both cutoffs are inclusive. Each detection claims the best remaining annotation.
    Prediction identities play no role. Results point to the original object indices.
    Errors are prediction minus reference, with bearings wrapped to [-180, 180) degrees.
    Undefined ratios and missing measurements use JSON null. Miss runs exclude their stop.
    """
    if not finite(score_threshold) or not 0 <= score_threshold <= 1:
        raise ValueError("expected a score threshold in [0, 1]")
    if not finite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("expected an IoU threshold in (0, 1]")
    if not isinstance(frames, list):
        raise ValueError("expected a list of annotated frames")
    seen, rows, missing = set(), [], []
    for frame in frames:
        sequence = frame.get("sequence") if isinstance(frame, dict) else None
        if not isinstance(sequence, str) or not sequence.strip() or not natural(frame.get("frame")):
            raise ValueError("expected a sequence name and a nonnegative integer frame number")
        key = sequence, frame["frame"]
        if key in seen:
            raise ValueError(f"duplicate frame {key}")
        seen.add(key)
        row = _match(frame, score_threshold, iou_threshold)
        rows.append(row)
        for j in row["unmatched_truth"]:
            missing.append((sequence, frame["truth"][j]["id"], frame["frame"]))

    tp, fp, fn = (sum(row[k] for row in rows) for k in ("tp", "fp", "fn"))
    matches = [match for row in rows for match in row["matches"]]
    misses = _misses(missing)
    summary = dict(
        frames=len(rows),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        bearing_deg=_errors(m["bearing_error_deg"] for m in matches),
        range_m=_errors(m["range_error_m"] for m in matches),
        longest_miss=max((r["length"] for r in misses), default=0),
        miss_runs=len(misses),
    )
    return dict(summary=summary, frames=rows, misses=misses)
