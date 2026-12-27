"""Publish the diagnostic tables and frame-level comparisons as a standalone report."""

from pathlib import Path
import re

from .reports import write_standalone


def _replay(name, directory):
    """Only link to local HTML files below the report directory."""
    if not isinstance(name, str) or not re.fullmatch(
        r"(?:[\w-][\w.-]*/)*[\w-][\w.-]*\.html", name, re.ASCII
    ):
        return None
    if (directory / name).resolve().is_relative_to(directory.resolve()):
        return name
    return None


def write_failure_report(report, output):
    """Keep run identifiers and comparison order intact. Exclude unsafe replay links."""
    output = Path(output)
    runs = report["runs"]
    ids = {row["id"] for row in runs}
    if not runs or len(ids) != len(runs) or not all(isinstance(key, str) and key.strip() for key in ids):
        raise ValueError("provide runs with distinct, nonempty identifiers")
    pairs = []
    for pair in report["comparisons"]:
        if pair["left"] not in ids or pair["right"] not in ids:
            raise ValueError("each comparison must reference two recorded runs")
        pairs.append(dict(pair, replay=_replay(pair.get("replay"), output.parent)))
    payload = dict(runs=runs, comparisons=pairs)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_standalone(payload, Path(__file__).parent, None, output, "failure.html", "___FAILURE_JSON___")
    return output
