"""Publish timing profiles and matching baseline decisions in one offline viewer."""

from pathlib import Path

from .reports import write_standalone


def write_latency_report(report, output):
    """Keep the aggregate results and focused timelines, without the full trial logs."""
    payload = {key: report[key] for key in ("profiles", "summary", "focus")}
    profiles, runs = payload["profiles"], payload["focus"]
    if "Baseline" not in profiles or not runs or not payload["summary"]:
        raise ValueError("provide a Baseline profile, trial summaries and focused decisions")
    keys = set()
    for run in runs:
        key = run["profile"], run["controller"], run["pattern"]
        if key in keys or run["profile"] not in profiles:
            raise ValueError("each focused run must have a unique profile, controller and outage")
        starts = [d["start_ms"] for d in run["decisions"]]
        if starts and (starts[0] < 0 or any(b <= a for a, b in zip(starts, starts[1:]))):
            raise ValueError("expected decisions in increasing order of policy start time")
        keys.add(key)
    if any(("Baseline", controller, pattern) not in keys for _, controller, pattern in keys):
        raise ValueError("each focused run requires a matching Baseline timeline")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_standalone(payload, Path(__file__).parent, None, output, "latency.html", "___LATENCY_JSON___")
    return output
