"""Partition verified latency traces before constructing overlapping training windows."""

from collections import Counter, defaultdict

import numpy as np

from .audit import finite, natural
from .batch_store import digest
from .trajectory_alignment import _selection, observation_state


def _route(scene):
    """Identify the planned ground path independent of timing, dwell and camera settings."""
    start = scene["distance"]
    points = [(start, 0)]
    if scene["waypoints"]:
        points.extend((x, y) for _, x, y in scene["waypoints"])
    else:
        points.append((start - scene["closing"], scene["lateral"]))

    # Use integer nanometers to absorb arithmetic roundoff and compare collinear
    # segments exactly. A reversal is a new leg, even on the same line.
    turns = []
    for x, y in points:
        point = round(x * 1e9), round(y * 1e9)
        if turns and turns[-1] == point:
            continue
        if len(turns) >= 2:
            (a, b), (c, d) = turns[-2:]
            dx, dy = c - a, d - b
            ex, ey = point[0] - c, point[1] - d
            if dx * ey == dy * ex and dx * ex + dy * ey > 0:
                turns.pop()
        turns.append(point)
    return digest(turns)


def _observations(trace):
    """Identify identical observation streams even if the planned routes diverge later."""
    decisions = trace["decisions"]
    if not decisions:
        raise ValueError("a trajectory must include at least one decision")
    previous = decisions[0]["start"]
    states, images = [], []
    for row in decisions:
        rgb, depth = (_selection(trace, row, k) for k in ("rgb", "depth"))
        states.append(observation_state(row, rgb, depth, trace["hz"], previous))
        previous = row["start"]
        # Compare projected landmarks at source pixel resolution before rendering.
        pixels = rgb["pixels"] if rgb and not rgb["masked"] else ()
        images.append([None if p is None else (int(p[0]), int(p[1])) for p in pixels])
    values = np.asarray(states, dtype=np.float32)
    values[values == 0] = 0  # Canonicalize signed zeros.
    return digest([values.tolist(), images])


def _groups(traces, sessions):
    """Connect routes through observed inputs, recording sessions and measured gait signals."""
    parent, first, routes = {}, {}, []

    def root(route):
        while route != parent[route]:
            parent[route] = parent[parent[route]]
            route = parent[route]
        return route

    for trace, session in zip(traces, sessions):
        route = _route(trace["scenario"])
        parent.setdefault(route, route)
        routes.append(route)
        for kind, key in (
            ("session", session),
            ("motion", trace["motion_sha256"]),
            ("observations", _observations(trace)),
        ):
            if key is not None:
                a, b = root(route), root(first.setdefault((kind, key), route))
                parent[a] = b

    # Group names depend only on the set of connected routes.
    members = defaultdict(list)
    for route in parent:
        members[root(route)].append(route)
    names = {key: digest(sorted(value)) for key, value in members.items()}
    return [names[root(route)] for route in routes]


def _holdout(groups, fraction, seed):
    """Find the nearest attainable episode count with a seeded tie break among subsets."""
    counts = Counter(groups)
    if len(counts) < 2:
        raise ValueError("need at least two independent trajectory groups for a validation split")

    # Record the last group for each reachable total. Snapshot the keys so that
    # a group contributes its entire episode count at most once.
    last = {0: None}
    for group in sorted(counts, key=lambda g: digest([seed, g])):
        for size in tuple(last):
            last.setdefault(size + counts[group], group)
    target = fraction * len(groups)
    size = min((n for n in last if 0 < n < len(groups)), key=lambda n: (abs(n - target), n))
    held = set()
    while size:
        group = last[size]
        held.add(group)
        size -= counts[group]
    return held


def split_sources(traces, sessions, *, validation_fraction=0.25, seed=25):
    """Assign each verified source to one partition, preserving the input order."""
    if not finite(validation_fraction) or not 0 < validation_fraction < 1 or not natural(seed):
        raise ValueError("choose a validation fraction in (0, 1) and a nonnegative integer seed")
    if (
        not isinstance(sessions, (list, tuple))
        or len(traces) != len(sessions)
        or any(s is not None and (not isinstance(s, str) or not s or s != s.strip()) for s in sessions)
    ):
        raise ValueError("supply one trimmed, nonempty session name or null per source")

    # Metadata such as a filename or a reviewer note cannot distinguish two
    # replays of the same deterministic configuration and activity sequence.
    fields = ("scenario", "timing", "camera", "motion_sha256", "controller", "tuning", "policy")
    seen = set()
    for trace in traces:
        key = digest([[trace[k] for k in fields], [d["action"] for d in trace["decisions"]]])
        if key in seen:
            raise ValueError("duplicate source trajectory")
        seen.add(key)

    groups = _groups(traces, sessions)
    validation = _holdout(groups, validation_fraction, seed)
    return [
        dict(
            source_id=digest(trace),
            group_id=group,
            session=session,
            split="validation" if group in validation else "train",
        )
        for trace, group, session in zip(traces, groups, sessions)
    ]


def validate_splits(traces, records, *, validation_fraction=0.25, seed=25):
    """Rebuild all links and assignments from verified traces and declared session names."""
    if not isinstance(records, (list, tuple)) or any(
        not isinstance(r, dict) or "session" not in r for r in records
    ):
        raise ValueError("expected a split record with a session field for every source")
    expected = split_sources(
        traces, [r["session"] for r in records], validation_fraction=validation_fraction, seed=seed
    )
    if list(records) != expected:
        raise ValueError("source, group or split mismatch in trajectory assignment")
