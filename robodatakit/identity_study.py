"""Compare target selection on paired crossings and retain each causal trace for verification."""

from __future__ import annotations

from dataclasses import asdict
import gzip
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import zlib

from .identity_policy import METHODS
from .identity_replay import approach
from .identity_scene import Crossing, SCHEDULES
from .reports import write_standalone
from .scenario import SENSOR_HZ

FORMAT = "robodatakit.identity/1"


def _encode(record):
    return json.dumps(record, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _matches(a, b):
    """Allow roundoff in physical quantities only. IDs, flags and image digests stay exact."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_matches(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return abs(a - b) <= 1e-9
    return a == b


def verify(path):
    """Recreate a run from its initial conditions. Labels in the input never drive the policy."""
    try:
        record = json.loads(gzip.decompress(Path(path).read_bytes()))
    except (OSError, EOFError, ValueError, zlib.error) as exc:
        raise ValueError("expected a compressed identity trace") from exc
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("expected an identity trace")
    scene = Crossing(**record["scene"])
    replay = approach(scene, record["method"], delay_ms=record["delay_ms"])
    expected = json.loads(_encode(dict(format=FORMAT, scene=asdict(scene), **replay)))
    if not _matches(expected, record):
        raise ValueError("identity trace differs from replay")
    return dict(verified=True, outcome=record["outcome"], frames=len(record["frames"]))


def aggregate(rows):
    """Pool counts over trials and losses over events. Retain zero-denominator cases."""
    result = []
    for method in METHODS:
        runs = [r for r in rows if r["method"] == method]
        if not runs:
            continue
        losses = sum(r["losses"] for r in runs)
        recovered = sum(r["recovered"] for r in runs)
        result.append(
            dict(
                method=method,
                trials=len(runs),
                **{
                    k: sum(r["outcome"] == k for r in runs)
                    for k in ("verified", "wrong_person", "false_stop", "timeout")
                },
                false_approaches=sum(r["false_approach"] for r in runs),
                switches=sum(r["switches"] for r in runs),
                losses=losses,
                recovered=recovered,
                unresolved=sum(r["unresolved"] for r in runs),
                recovery_rate=round(recovered / losses, 6) if losses else None,
                mean_band_s=round(sum(r["band_s"] for r in runs) / len(runs), 6),
            )
        )
    return result


def _compare(rows):
    comparisons = []
    # Every scene and delay uses the same initial reference and three independent controllers.
    for key in ("schedule", "uniform", "delay_ms"):
        for value in sorted({r[key] for r in rows}):
            subset = [r for r in rows if r[key] == value]
            comparisons.append(dict(factor=key, value=value, methods=aggregate(subset)))
    # The intended person stays absent on departure trials. Assess abstention separately.
    present = [r for r in rows if r["schedule"] != "departure"]
    departure = [r for r in rows if r["schedule"] == "departure"]
    return dict(
        methods=aggregate(rows),
        returning_or_visible=aggregate(present),
        departure=aggregate(departure),
        comparisons=comparisons,
    )


def _preview(scene, delay):
    return dict(
        name=SCHEDULES[scene.schedule]
        + (" · matching shirts" if scene.uniform else " · distinct shirts"),
        delay_ms=delay,
        hide_s=scene.hide_s,
        return_s=scene.return_s,
        runs=[],
    )


def _publish(root, delays):
    folder = root / "runs"
    folder.mkdir()
    rows, previews = [], []
    for delay, uniform, side, schedule in product(delays, (False, True), (1, -1), SCHEDULES):
        scene = Crossing(schedule, side, uniform)
        show = side == 1 and delay == max(delays)
        if show:
            preview = _preview(scene, delay)
            previews.append(preview)
        for method in METHODS:
            result = approach(scene, method, delay_ms=delay, preview=show)
            name = f"{schedule}-{'left' if side == 1 else 'right'}-{'same' if uniform else 'distinct'}-{delay}ms-{method}"
            path = folder / f"{name}.json.gz"
            if show:
                preview["reference_box"] = result["reference_box"]
                views = []
                for row in result["frames"]:
                    view = {
                        k: row[k]
                        for k in (
                            "t",
                            "boxes",
                            "selected",
                            "correct",
                            "state",
                            "gap_m",
                            "visible",
                            "actor",
                            "action",
                        )
                    }
                    views.append(dict(view, image=row.pop("image")))
                preview["runs"].append(dict(method=method, outcome=result["outcome"], frames=views))
            raw = _encode(dict(format=FORMAT, scene=asdict(scene), **result))
            path.write_bytes(gzip.compress(raw, compresslevel=3, mtime=0))
            rows.append(
                dict(
                    **asdict(scene),
                    method=method,
                    delay_ms=delay,
                    path=path.relative_to(root).as_posix(),
                    **result["summary"],
                )
            )
    summary = _compare(rows)
    for name, record in [
        ("summary", summary),
        ("report", dict(format=FORMAT, hz=SENSOR_HZ, runs=rows, **summary)),
    ]:
        (root / f"{name}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    write_standalone(
        dict(hz=SENSOR_HZ, cases=previews, summary=summary["methods"]),
        Path(__file__).parent,
        None,
        root / "report.html",
        "identity.html",
        "___IDENTITY_JSON___",
    )
    return summary


def study(output, *, delays=(0, 32)):
    """Publish a complete new directory only after every combination succeeds."""
    dest = Path(output)
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(f"output already exists: {dest}")
    if (
        not delays
        or any(type(d) is not int or d < 0 or d * SENSOR_HZ >= 1000 for d in delays)
        or len(set(delays)) != len(delays)
    ):
        raise ValueError("choose distinct integer delays in milliseconds from 0 to 66")
    with TemporaryDirectory(dir=dest.parent, prefix=".robodatakit-") as temp:
        folder = Path(temp) / "study"
        folder.mkdir()
        result = _publish(folder, delays)
        folder.rename(dest)
    return result
