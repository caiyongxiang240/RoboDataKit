"""Keep related demonstrations in one split, then independently audit the boundary."""

from collections import Counter, defaultdict
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .audit import finite, natural
from .clean_tables import MAP


def lineage_origins(root, info):
    """Map local episodes to their oldest recorded source, rejecting partial lineage."""
    path = Path(root) / MAP
    if not path.exists() and not path.is_symlink():
        return {}
    origins, source_origins, counts = {}, {}, Counter()
    with pq.ParquetFile(path) as pf:
        names = pf.schema_arrow.names
        source = "origin_episode" if "origin_episode" in names else "source_episode"
        if not {"episode_index", source} <= set(names):
            raise ValueError("lineage must identify each episode and its origin")
        per_frame = "frame_index" in names
        columns = ["episode_index", source] + (["frame_index"] if per_frame else [])
        if source == "origin_episode" and "source_episode" in names:
            columns.append("source_episode")
        for batch in pf.iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                i, parent = row["episode_index"], row[source]
                if not natural(i) or not natural(parent) or origins.setdefault(i, parent) != parent:
                    raise ValueError("invalid or inconsistent lineage origin")
                if "source_episode" in row:
                    previous = row["source_episode"]
                    if not natural(previous) or source_origins.setdefault(previous, parent) != parent:
                        raise ValueError("inconsistent origin for shared lineage source")
                if per_frame and (not natural(row["frame_index"]) or row["frame_index"] != counts[i]):
                    raise ValueError("lineage frames must be complete and in order")
                counts[i] += 1
    if set(origins) != set(range(info["total_episodes"])):
        raise ValueError("lineage does not cover all source episodes")
    if per_frame and sum(counts.values()) != info["total_frames"]:
        raise ValueError("lineage frame count mismatch")
    return origins


def _validate(episodes, vectors, threshold):
    ids = [e["episode"] for e in episodes]
    x = np.asarray(vectors, dtype=np.float64)
    if (
        not all(natural(i) for i in ids)
        or len(set(ids)) != len(ids)
        or not finite(threshold)
        or threshold < 0
    ):
        raise ValueError("use distinct integer episode IDs and a nonnegative finite threshold")
    if x.ndim != 2 or len(x) != len(ids) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expected one finite fixed-scale vector per eligible episode")
    return ids, x


def _identity(ep):
    """Match the full state and command stream even under relabeling or a clock change."""
    digest = hashlib.sha256()
    for key in ("q", "u"):
        a = np.asarray(ep[key], dtype="<f8")
        if a.ndim != 2 or not a.size or not np.isfinite(a).all():
            raise ValueError("expected nonempty finite state and command matrices")
        digest.update(np.asarray(a.shape, dtype="<i8").tobytes())
        digest.update(np.where(a == 0, 0.0, a).astype("<f8", copy=False).tobytes())
    return digest.digest()


def _distances(row, others):
    # Linear workspace in cohort size, with exact (not approximate nearest-neighbor) search.
    with np.errstate(over="raise", invalid="raise"):
        return np.linalg.norm(others - row, axis=1)


def _validation_groups(group_of, tasks, target, seed, similarities):
    """Compare group-shuffled prefixes bracketing the target instead of picking big groups first.

    Prefer retaining training task support and approximate size, then validation task
    support, few redundant pairs inside the holdout and proportional task counts.
    Does not optimize against model results. Deterministic given sorted IDs and seed.
    """
    by_group = defaultdict(Counter)
    for i, group in group_of.items():
        by_group[group][tasks[i]] += 1
    totals = Counter(tasks.values())
    duplicates = Counter(group_of[i] for i, j in similarities)
    groups = sorted(by_group)
    rng = np.random.default_rng(seed)
    best, chosen = None, None
    for _ in range(256):
        order = rng.permutation(groups).tolist()
        held, size, repeated = Counter(), 0, 0
        for k, g in enumerate(order[:-1]):
            held.update(by_group[g])
            size += sum(by_group[g].values())
            repeated += duplicates[g]
            if (
                size < target
                and k + 2 < len(order)
                and size + sum(by_group[order[k + 1]].values()) <= target
            ):
                continue
            # Integer arithmetic avoids float tie breaks across platforms.
            cost = (
                sum(held[label] == v for label, v in totals.items()),
                abs(size - target),
                len(totals) - len(held),
                repeated,
                sum(abs(held[label] * len(tasks) - size * v) for label, v in totals.items()),
            )
            if best is None or cost < best:
                best, chosen = cost, set(order[: k + 1])
            if size >= target:
                break
    return chosen


def _check_ids(ids, allowed):
    ids = list(ids)
    if not ids or not all(natural(i) and i in allowed for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("expected nonempty, distinct eligible split IDs")
    return set(ids)


def group_and_split(
    root, info, episodes, vectors, threshold, val_fraction, seed, *, groups=None, validation_ids=None
):
    """Union lineage, session, exact content and close fixed-scale motion pairs.

    Every connected component is indivisible. Component IDs are its minimum
    eligible episode ID. A supplied validation partition must already be safe.
    """
    ids, x = _validate(episodes, vectors, threshold)
    if (
        len(ids) < 2
        or not finite(val_fraction)
        or not 0 < val_fraction < 1
        or not natural(seed)
        or any(i >= info["total_episodes"] for i in ids)
    ):
        raise ValueError("need two eligible episodes, a validation fraction in (0,1) and valid seed")
    tasks = {e["episode"]: e["primary"] for e in episodes}
    if not all(natural(t) for t in tasks.values()):
        raise ValueError("primary task IDs must be nonnegative integers")
    if groups is not None and (
        not isinstance(groups, dict)
        or not set(ids) <= groups.keys()
        or not all(
            natural(k)
            and k < info["total_episodes"]
            and (natural(v) or (isinstance(v, str) and v.strip()))
            for k, v in groups.items()
        )
    ):
        raise ValueError("supply a session ID for every eligible episode")
    origins = lineage_origins(root, info)
    parent = {i: i for i in ids}

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        left, right = find(a), find(b)
        parent[max(left, right)] = min(left, right)

    rows = {i: n for n, i in enumerate(ids)}
    ordered = sorted(ids)
    origin_of = {i: origins.get(i, i) for i in ordered}
    first_source, first_session, identical = {}, {}, defaultdict(list)
    session_of, exact_edges, near_edges = {}, [], []
    for i in ordered:
        union(i, first_source.setdefault(origin_of[i], i))
        if groups is not None:
            session_of[i] = first_session.setdefault(groups[i], i)
            union(i, session_of[i])
        same = identical[_identity(episodes[rows[i]])]
        if same:
            union(same[0], i)
            # Deduplication may keep any member, including one with a different clock.
            exact_edges.extend(dict(a=j, b=i) for j in same)
        same.append(i)

    x = x[[rows[i] for i in ordered]]
    for k, i in enumerate(ordered[:-1]):
        distances = _distances(x[k], x[k + 1 :])
        for j in np.flatnonzero(distances <= threshold):
            other = ordered[k + 1 + int(j)]
            union(i, other)
            near_edges.append(dict(a=i, b=other, distance=float(distances[j])))

    group_of = {i: find(i) for i in ordered}
    count = len(set(group_of.values()))
    if count < 2:
        raise ValueError("all eligible episodes belong to one indivisible group")
    target = min(len(ids) - 1, max(1, int(len(ids) * val_fraction + 0.5)))
    if validation_ids is None:
        links = {(e["a"], e["b"]) for e in near_edges + exact_edges}
        held_groups = _validation_groups(group_of, tasks, target, seed, links)
        val = {i for i in ids if group_of[i] in held_groups}
    else:
        val = _check_ids(validation_ids, rows)
    train = set(ids) - val
    if not train or not val:
        raise ValueError("need nonempty training and validation splits")
    overlap = {group_of[i] for i in train} & {group_of[i] for i in val}
    if overlap:
        raise ValueError(f"fixed split crosses indivisible leakage groups: {sorted(overlap)}")
    return dict(
        train_ids=sorted(train),
        validation_ids=sorted(val),
        fixed=validation_ids is not None,
        target_validation=target,
        group_of=group_of,
        group_count=count,
        origin_of=origin_of,
        session_of=session_of,
        exact_edges=exact_edges,
        near_edges=near_edges,
    )


def audit_split(plan, train_ids, validation_ids, episodes, vectors, threshold):
    """Check actual selected IDs, including every cross-boundary pair, independent of near_edges."""
    ids, x = _validate(episodes, vectors, threshold)
    rows = {i: n for n, i in enumerate(ids)}
    train = _check_ids(train_ids, rows)
    val = _check_ids(validation_ids, rows)
    used = train | val
    group_of, origins, sessions = plan["group_of"], plan["origin_of"], plan["session_of"]
    for mapping in (group_of, origins, sessions or group_of):
        if not all(natural(mapping.get(i)) for i in used):
            raise ValueError("split audit lacks valid group assignments")

    def shared(mapping):
        return sorted({mapping[i] for i in train} & {mapping[i] for i in val})

    # No side switching is allowed even when an entire connected component moves.
    moved_train = sorted(train - set(plan["train_ids"]))
    moved_val = sorted(val - set(plan["validation_ids"]))
    overlap_ids, overlap_groups = sorted(train & val), shared(group_of)
    overlap_origins, overlap_sessions = shared(origins), shared(sessions) if sessions else []
    identity = {i: _identity(episodes[rows[i]]) for i in used}
    val_counts = Counter(identity[i] for i in val)
    exact = sum(val_counts[identity[i]] for i in train)
    ordered = sorted(val)
    vx = x[[rows[i] for i in ordered]]
    near, best, pair = 0, float("inf"), None
    for i in sorted(train):
        dist = _distances(x[rows[i]], vx)
        near += int(np.count_nonzero(dist <= threshold))
        j = dist.argmin()
        if dist[j] < best:
            best = float(dist[j])
            pair = dict(train=i, validation=ordered[j])
    passed = not any(
        (
            overlap_ids,
            overlap_groups,
            overlap_origins,
            overlap_sessions,
            moved_train,
            moved_val,
            exact,
            near,
        )
    )
    return dict(
        passed=passed,
        overlap_ids=overlap_ids,
        overlap_groups=overlap_groups,
        overlap_origins=overlap_origins,
        overlap_sessions=overlap_sessions,
        unexpected_train_ids=moved_train,
        unexpected_validation_ids=moved_val,
        exact_count=exact,
        near_count=near,
        min_distance=best,
        closest_pair=pair,
        pairs_checked=len(train) * len(val),
        threshold=threshold,
    )
