"""Score event records without calling a policy or constructing sensor images."""

from math import isfinite

from .scenario import SENSOR_HZ


def evaluate(run, recovery_s=3.0):
    """Reconstruct physical outcomes and loss intervals independently of a saved score."""
    if type(recovery_s) not in (int, float) or not isfinite(recovery_s) or recovery_s <= 0:
        raise ValueError("expected a positive recovery duration")
    from .bench_engine import _outcome

    frames = run["frames"]
    end = _outcome(frames)
    if end != run["outcome"]:
        raise ValueError("reported arrival contradicts the final measurements")
    departure = run["scene"] == "departure"
    first_search = None
    losses = []
    recovered = wrong = switches = 0
    last = None
    for i, f in enumerate(frames):
        if i and frames[i - 1]["correct"] and not f["correct"]:
            losses.append(i)
        if i and not frames[i - 1]["correct"] and f["correct"] and losses:
            recovered += int(i - losses[-1] <= recovery_s * SENSOR_HZ)
        if f["actor"] in (1, 2):
            switches += int(last is not None and last != f["actor"])
            last = f["actor"]
        wrong += int(f["actor"] == 2 and f["action"] == "approach")
        if (
            first_search is None
            and f["proposal"] == "wander"
            and not f["tracked"]
            and (not departure or i >= 2 * SENSOR_HZ)
        ):
            first_search = i
    return dict(
        outcome=end,
        departure=departure,
        frames=len(frames),
        wrong_commands=wrong,
        failed=bool(wrong) or end != ("timeout" if departure else "verified"),
        losses=len(losses),
        recovered=recovered,
        first_loss=losses[0] if losses else None,
        first_search=first_search,
        switches=switches,
        expired=sum(f["status"] == "expired" for f in frames),
        busy=sum(f["status"] == "busy" for f in frames),
    )
