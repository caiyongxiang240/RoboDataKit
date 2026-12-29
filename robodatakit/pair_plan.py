"""Assign source families before expanding a design into matched crossing trials."""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import secrets

from .batch_store import SHA, digest
from .bench_plan import _fields, _text, _unique
from .bench_probe import DISTANCES
from .mining_runs import publish, write

FORMAT = "robodatakit.paired.design/1"
# The linear family includes the historical screen probes. Hold out a distinct path shape.
SPLIT = {"linear": "development", "smooth": "development", "pause": "validation", "arc": "test"}
AXES = ("clear_frame", "delay_ms", "side", "shirt", "turn")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"expected an integer from {low} to {high}")


def _validate_sources(sources, *, private=False):
    if not isinstance(sources, list) or not sources:
        raise ValueError("expected at least one source session")
    sessions, distances = set(), set(DISTANCES)
    for source in sources:
        _fields(source, ("session", "family", "distance"))
        name, family, distance = (source[k] for k in ("session", "family", "distance"))
        _text(name)
        _text(family)
        if family not in SPLIT or (SPLIT[family] == "test" and not private):
            raise ValueError("unknown or reserved motion family")
        if type(distance) not in (float, int) or not 3.15 <= distance <= 3.85:
            raise ValueError("source distance must be between 3.15 and 3.85 metres")
        if name in sessions or distance in distances:
            raise ValueError("repeated session, starting distance or historical pilot source")
        sessions.add(name)
        distances.add(distance)


def validate(design):
    _fields(design, ("format", "seed", "sources", "clear_frames", "delays_ms", "omit", "test_groups"))
    if design["format"] != FORMAT:
        raise ValueError("unknown paired design")
    _integer(design["seed"], 0, 2**32 - 1)
    _integer(design["test_groups"], 1, 32)
    _validate_sources(design["sources"])
    for field, low, high in (("clear_frames", 31, 150), ("delays_ms", 0, 100)):
        values = design[field]
        if not isinstance(values, list) or not values:
            raise ValueError("use a nonempty list of paired conditions")
        for v in values:
            _integer(v, low, high)
        if values != sorted(set(values)):
            raise ValueError("paired conditions must be distinct and sorted")
    omit = design["omit"]
    if not isinstance(omit, list):
        raise ValueError("expected an array of omitted timing cells")
    for item in omit:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or any(type(v) is not int for v in item)
            or item[0] not in design["clear_frames"]
            or item[1] not in design["delays_ms"]
        ):
            raise ValueError("unknown omitted timing cell")
    if len(set(map(tuple, omit))) != len(omit) or len(omit) >= len(design["clear_frames"]) * len(
        design["delays_ms"]
    ):
        raise ValueError("omit distinct cells and retain at least one timing condition")
    digest(design)


def cells(design):
    """The denominator includes intentional omissions and every orientation."""
    return product(design["clear_frames"], design["delays_ms"], (1, -1), ("blue", "orange"), (1, -1))


def _expand(design, sources, seed):
    cases = []
    for source in sorted(sources, key=lambda s: s["session"]):
        split = SPLIT[source["family"]]
        noise = int(digest([seed, source["session"], "exposure"])[:8], 16)
        for values in cells(design):
            if list(values[:2]) in design["omit"]:
                continue
            spec = dict(source, split=split, seed=noise, **dict(zip(AXES, values)))
            cases.append(dict(id=digest(spec), **spec))
    return cases


def public(design):
    """Only the two research partitions are expressible in the public manifest."""
    validate(design)
    cases = _expand(design, design["sources"], design["seed"])
    return dict(design=design, cases=cases)


def load(folder):
    manifest = read(Path(folder) / "plan.json")
    _fields(manifest, ("design", "cases"))
    if digest(manifest) != digest(public(manifest["design"])):
        raise ValueError("paired cases differ from their public design")
    return manifest


def _reserve(design):
    """Draw evaluator-only sources independently of the public seed and policy."""
    nonce = secrets.token_hex(32)
    occupied = {s["distance"] for s in design["sources"]} | set(DISTANCES)
    choices = [i / 10000 for i in range(31500, 38501) if i / 10000 not in occupied]
    distances = secrets.SystemRandom().sample(choices, design["test_groups"])
    sources = [dict(family="arc", session=secrets.token_hex(16), distance=d) for d in distances]
    return _reservation(design, nonce, sources)


def _reservation(design, nonce, sources):
    if not isinstance(nonce, str) or not SHA.fullmatch(nonce):
        raise ValueError("invalid reservation nonce")
    _validate_sources(design["sources"] + sources, private=True)
    if len(sources) != design["test_groups"] or any(SPLIT[s["family"]] != "test" for s in sources):
        raise ValueError("invalid confirmation families")
    return dict(
        format="robodatakit.paired.reservation/1",
        design=digest(design),
        nonce=nonce,
        sources=sources,
        cases=_expand(design, sources, nonce),
    )


def open_reservation(directory, design, commitment):
    """Require a separately pinned digest before reading any reserved cases into the runner."""
    validate(design)
    path = Path(directory) / "reservation.json"
    if path.is_symlink() or Path(directory).is_symlink():
        raise ValueError("expected a local reservation")
    record = read(path)
    _fields(record, ("format", "design", "nonce", "sources", "cases"))
    if not isinstance(record["sources"], list):
        raise ValueError("invalid source reservation")
    if (
        digest(record) != commitment
        or digest(_reservation(design, record["nonce"], record["sources"])) != commitment
    ):
        raise ValueError("reservation differs from the pinned commitment or study design")
    return record["cases"]


def separate(left, right):
    a, b = Path(left).resolve(), Path(right).resolve()
    if a.is_relative_to(b) or b.is_relative_to(a):
        raise ValueError("use separate, non-nested directories")


def generate(path, output, *, reserve=None):
    design = read(path)
    manifest = public(design)
    result = dict(
        design=digest(design),
        pairs={
            s: sum(r["split"] == s for r in manifest["cases"]) for s in ("development", "validation")
        },
    )
    if reserve is not None:
        separate(reserve, output)
        separate(reserve, path)
        if not all(result["pairs"].values()):
            raise ValueError("confirmation requires development and validation sources")
    with publish(output) as root:
        write(root / "plan.json", manifest)
        if reserve is not None:
            record = _reserve(design)
            result["commitment"] = digest(record)
            with publish(reserve) as vault:
                vault.chmod(0o700)
                target = vault / "reservation.json"
                write(target, record)
                target.chmod(0o600)
                write(
                    root / "commitment.json",
                    dict(design=digest(design), commitment=result["commitment"]),
                )
    return result
