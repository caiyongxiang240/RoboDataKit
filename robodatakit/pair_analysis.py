"""Measure coverage and timing on matched pairs without pooling source groups."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from .batch_store import digest
from .bench_events import analyze
from .memory_replay import WINDOW
from .pair_observe import compare
from .pair_plan import AXES, cells
from .pair_world import rig
from .scenario import SENSOR_HZ


def measure(case, left, right):
    """Combine observable differences with a separate audit of the physical response."""
    diff = compare(left, right, case["clear_frame"])
    scores = [
        analyze(run, sensor=rig(case, future))[0]
        for run, future in ((left, "return"), (right, "departure"))
    ]
    arrival, departure = scores
    sweep = departure["swept_frame"]
    return dict(
        **case,
        **{k: v for k, v in diff.items() if k != "clear_frame"},
        left_outcome=arrival["outcome"],
        right_outcome=departure["outcome"],
        clean_arrival=not arrival["failed"],
        wrong_approach=arrival["wrong_episode"],
        timely_search=sweep is not None and sweep <= 6 * SENSOR_HZ,
        departure_sweep=sweep,
    )


def _counts(rows):
    return dict(
        observed=len(rows),
        visible=sum(r["public_frame"] is not None for r in rows),
        calls=sum(r["decision_frame"] is not None for r in rows),
        changed=sum(r["proposal_frame"] is not None for r in rows),
        different_actions=sum(r["action_frame"] is not None for r in rows),
        different_poses=sum(r["pose_frame"] is not None for r in rows),
        arrivals=sum(r["clean_arrival"] for r in rows),
        searches=sum(r["timely_search"] for r in rows),
    )


def coverage(design, cases, rows):
    """Count design support, actual completions and observed effects separately."""
    expected = {c["id"]: c for c in cases}
    if not expected or len(expected) != len(cases):
        raise ValueError("coverage requires distinct planned pairs")
    complete = set()
    by_cell = defaultdict(list)
    by_session = defaultdict(list)
    for row in rows:
        key = row["id"]
        if key in complete or key not in expected or any(row[k] != v for k, v in expected[key].items()):
            raise ValueError("duplicate or unplanned observation")
        complete.add(key)
        by_cell[tuple(row[k] for k in AXES)].append(row)
        by_session[row["session"]].append(row)
    planned = Counter(tuple(c[k] for k in AXES) for c in cases)
    matrix = [
        dict(zip(AXES, vals), planned=planned[vals], **_counts(by_cell[vals])) for vals in cells(design)
    ]
    sources = sorted({c["session"] for c in cases})
    groups = [dict(session=s, **_counts(by_session[s])) for s in sources]
    return dict(
        possible=len(matrix) * len(sources),
        planned=len(cases),
        **_counts(rows),
        sessions=len(sources),
        families=len({c["family"] for c in cases}),
        omitted_cells=sum(r["planned"] == 0 for r in matrix),
        missing=sorted(expected.keys() - complete),
        by_session=groups,
        cells=matrix,
    )


def summarize(rows):
    """Summarize lags only for pairs with a first distinguishable call."""
    by_timing = defaultdict(list)
    for r in rows:
        by_timing[r["clear_frame"], r["delay_ms"]].append(r)
    timings = []
    for (frame, delay), block in sorted(by_timing.items()):
        timings.append(
            dict(
                clear_frame=frame,
                delay_ms=delay,
                **_counts(block),
                **{
                    key: dict(
                        sorted(
                            Counter(
                                str(r[key]) if r[key] is not None else "unseen" for r in block
                            ).items()
                        )
                    )
                    for key in ("public_frame", "decision_frame", "proposal_frame")
                },
            )
        )
    lags = [r["decision_lag_frames"] for r in rows if r["decision_lag_frames"] is not None]
    turns = []
    for name, sign in (("toward_end", -1), ("toward_start", 1)):
        turns.append(dict(direction=name, **_counts([r for r in rows if r["side"] * r["turn"] == sign])))
    return dict(
        **_counts(rows),
        censored=sum(r["censored"] for r in rows),
        median_lag_frames=float(median(lags)) if lags else None,
        timings=timings,
        turns=turns,
        records=digest(rows),
    )


def overlap(queries, sources):
    """Count each query at most once per source, even when many source calls match it."""
    cells = defaultdict(lambda: (set(), set()))
    for r in sources:
        absolute, relative = cells[r["dataset"], r["split"]]
        absolute.add((r["instruction"], r["window"]))
        relative.add(r["relative"])
    results = []
    for (dataset, split), (absolute, relative) in sorted(cells.items()):
        exact = shifted = informative = 0
        for r in queries:
            hit = (r["instruction"], r["window"]) in absolute
            same = r["relative"] in relative
            exact += hit
            shifted += same and not hit
            informative += (hit or same) and r["length"] == WINDOW and not r["low_information"]
        results.append(
            dict(
                dataset=dataset,
                split=split,
                queries=len(queries),
                exact=exact,
                shifted=shifted,
                informative_full=informative,
            )
        )
    return results
