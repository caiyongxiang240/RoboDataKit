"""Turn sparse visual observations into auditable lift-and-hold proposals."""

from bisect import bisect_right

from .audit import natural, finite
from .vlm import ANOMALIES, OBJECTS, PHASES


def text(value, allow_empty=False):
    if not isinstance(value, str) or len(value) > 500 or (not allow_empty and not value.strip()):
        raise ValueError("expected text of at most 500 characters")
    return value


def fields(row, names):
    if not isinstance(row, dict) or set(row) != set(names.split()):
        raise ValueError(f"expected fields: {names}")


def observations(answer, keys, boxes):
    names = [f"F{k['frame']}" for k in keys]
    fields(answer, "task target " + " ".join(names))
    text(answer["task"])
    text(answer["target"])
    if len(boxes) != len(keys):
        raise ValueError("missing localization response")
    rows = []
    for name, key, box in zip(names, keys, boxes):
        row = answer[name]
        fields(row, "phase object note anomaly")
        text(row["note"])
        if (
            row["phase"] not in PHASES
            or row["object"] not in OBJECTS
            or row["anomaly"] not in ("none", *ANOMALIES)
        ):
            raise ValueError(f"invalid observation at {name}")
        if box is not None and not (
            isinstance(box, list)
            and len(box) == 4
            and all(finite(v) for v in box)
            and 0 <= box[0] < box[2] <= 1000
            and 0 <= box[1] < box[3] <= 1000
        ):
            raise ValueError(f"invalid box at {name}")
        rows.append(dict(row, frame=key["frame"], box=box))
    return rows


def pose_phases(data, axes):
    """Optional prior for a vertical lift with a measured height and finger separation."""
    if axes is None:
        return {}
    if len(axes) != 2 or len(set(axes)) != 2 or any(data["axes"].count(a) != 1 for a in axes):
        raise ValueError("choose two distinct, named height and jaw gap axes")
    z, gap = ([q[data["axes"].index(a)] for q in data["q"]] for a in axes)
    dz, dg = (0.01 * (max(x) - min(x)) for x in (z, gap))
    hints = {}
    for i in range(1, len(z)):
        if abs(gap[i] - gap[i - 1]) > dg:
            hints[i] = "close" if gap[i] < gap[i - 1] else "release"
        elif abs(z[i] - z[i - 1]) > dz:
            hints[i] = "lift" if z[i] > z[i - 1] else "approach"
        elif dz and z[i] > min(z) + 50 * dz and gap[i] <= min(gap) + dg:
            hints[i] = "hold"
    return hints


def _timeline(rows, times, hints):
    """Nearest sampled phase in time. The earlier sample wins ties."""
    phases = []
    for i, row in enumerate(rows):
        f = row["frame"]
        phase = hints.get(f, row["phase"])
        if not phases or phases[-1]["phase"] != phase:
            start = bisect_right(times, (times[rows[i - 1]["frame"]] + times[f]) / 2) if i else 0
            phases.append(dict(start=start, phase=phase))
    return phases


def _flags(rows):
    flags = []
    for i, row in enumerate(rows):
        kind = row["anomaly"]
        if kind == "none":
            continue
        if i and rows[i - 1]["anomaly"] == kind:
            flags[-1]["end"] = row["frame"]
        else:
            flags.append(dict(kind=kind, start=row["frame"], end=row["frame"], reason=row["note"]))
    return flags


def _result(rows, times, hints, flags):
    """Only assess a lift above the original support plane in a fixed side view."""
    anchor = rows[0]
    last = rows[-1]
    frames = [r["frame"] for r in rows]

    def verdict(outcome, why, *ids):
        return dict(outcome=outcome, reason=why, evidence=sorted(set([0, frames[-1], *ids])))

    def unknown(why):
        return verdict("unknown", why)

    if anchor["box"] is None or anchor["object"] != "supported":
        return unknown(
            "The fixed side view must show the object resting on the support surface at the start."
        )
    # Dense sampling must not shorten the required observation interval.
    start = next(
        (i for i in range(len(rows) - 2, 0, -1) if times[frames[-1]] - times[frames[i]] >= 0.2 - 1e-6),
        None,
    )
    if start is None or any(r["box"] is None or r["object"] == "obscured" for r in rows[start:]):
        return unknown(
            "The final observations do not locate the object clearly over at least 0.2 seconds."
        )

    # A gripper may open and reclose between two keyframes.
    def opened_since(i):
        return any(hints.get(f) == "release" for f in range(frames[i], frames[-1] + 1))

    rise = [anchor["box"][3] - r["box"][3] if r["box"] is not None else None for r in rows]
    high = [i for i, y in enumerate(rise) if y is not None and y >= 120]
    phase = [hints.get(r["frame"], r["phase"]) for r in rows]
    if (
        all(y >= 120 for y in rise[start:])
        and all(r["object"] == "held" and r["anomaly"] == "none" for r in rows[start:])
        and phase[-1] == "hold"
        and all(p in ("lift", "hold") for p in phase[start:])
        and not opened_since(start)
    ):
        return verdict(
            "success",
            "Consecutive observations show the object above the surface between the fingers. The final phase is a hold.",
            frames[start],
        )
    if all(abs(y) <= 60 for y in rise[start:]):
        if high:
            j = high[-1]
            if (
                rows[j]["object"] == "held"
                and all(p in ("lift", "hold") for p in phase[j:])
                and all(v is not None for v in rise[j:])
                and not opened_since(j)
            ):
                fall = next(i for i in range(j + 1, len(rows)) if abs(rise[i]) <= 60)
                a, b = frames[j], frames[fall]
                why = "The lower edge of the box returns near its initial height during a lift or hold. Check for a slip."
                if not any(x["kind"] == "slip" and a <= x["end"] and b >= x["start"] for x in flags):
                    flags.append(dict(kind="slip", start=a, end=b, reason=why))
                return verdict("failure", why, a, b, frames[start])
        elif last["anomaly"] == "miss" and last["object"] == "supported" and not opened_since(start):
            return verdict(
                "failure",
                "The final frame suggests an empty grasp. The object remains near the surface.",
                frames[start],
            )
    return unknown(
        "Review the original frames. The observations do not establish whether the gripper retained the object."
    )


def propose(task, rows, times, hints):
    anomalies = _flags(rows)
    result = _result(rows, times, hints, anomalies)
    return dict(task=task, phases=_timeline(rows, times, hints), anomalies=anomalies, **result)


def validate_labels(labels, n):
    fields(labels, "task phases outcome evidence reason anomalies")
    text(labels["task"])
    text(labels["reason"])
    if labels["outcome"] not in ("success", "failure", "unknown"):
        raise ValueError("invalid outcome")

    def valid(f):
        return natural(f) and f < n

    evidence = labels["evidence"]
    if (
        not isinstance(evidence, list)
        or not all(valid(f) for f in evidence)
        or evidence != sorted(set(evidence))
        or len(evidence) < (1 if labels["outcome"] == "unknown" else 2)
    ):
        raise ValueError("insufficient, unsorted or out-of-range evidence")
    if not isinstance(labels["phases"], list) or not labels["phases"]:
        raise ValueError("empty timeline")
    prev = -1
    name = None
    for p in labels["phases"]:
        fields(p, "start phase")
        if (
            not valid(p["start"])
            or p["start"] <= prev
            or (prev < 0 and p["start"] != 0)
            or p["phase"] not in PHASES
            or name == p["phase"]
        ):
            raise ValueError("invalid phase boundary or label")
        prev, name = p["start"], p["phase"]
    if not isinstance(labels["anomalies"], list):
        raise ValueError("expected a list of anomalies")
    seen = set()
    for a in labels["anomalies"]:
        fields(a, "start end kind reason")
        text(a["reason"])
        left, right, kind = a["start"], a["end"], a["kind"]
        if (
            not valid(left)
            or not valid(right)
            or left > right
            or kind not in ANOMALIES
            or (left, right, kind) in seen
        ):
            raise ValueError("invalid or duplicate anomaly")
        seen.add((left, right, kind))
