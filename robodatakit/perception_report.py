"""Publish a self-contained comparison of recorded detections and closed-loop outcomes."""

from pathlib import Path

from .reports import write_standalone


def write_perception_report(report, path):
    """Join selected simulation views to scores by packet ID, preserving the full summary."""
    fixed = report["fixed"]
    index = {(r["sequence"], r["frame"]): r for r in fixed["frames"]}
    if len(index) != len(fixed["frames"]):
        raise ValueError("duplicate scored frame")
    views = []
    for view in report["views"]:
        key = view["sequence"], view["frame"]
        if key not in index:
            raise ValueError("expected a unique scored frame for each preview")
        score = index.pop(key)
        # Embed only the fields needed to inspect a simulation view.
        row = {k: view[k] for k in ("sequence", "frame", "capture_s", "truth", "predictions", "image")}
        row.update({k: score[k] for k in ("matches", "tp", "fp", "fn")})
        views.append(row)
    conditions = report["conditions"]
    if len({(c["method"], c["inference_ms"]) for c in conditions}) != len(conditions):
        raise ValueError("duplicate method and inference delay")
    payload = dict(
        views=views,
        conditions=conditions,
        summary=fixed["summary"],
        score_threshold=report["score_threshold"],
        iou_threshold=report["iou_threshold"],
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_standalone(
        payload, Path(__file__).parent, None, output, "perception.html", "___PERCEPTION_JSON___"
    )
    return output
