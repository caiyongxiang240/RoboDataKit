"""Generate bounded timer proposals and expose only aggregate development feedback."""

from __future__ import annotations

from http.client import HTTPConnection
from itertools import product
import json
from pathlib import Path
import random
from time import monotonic, sleep

from .batch_store import _encode, digest
from .bench_plan import _fields, _unique
from .search_policy import validate_timer

INSTRUCTIONS = (
    "Propose one recovery timer for a mobile robot. After losing an established track, "
    "the first request to search starts a cycle. Wait wait_calls times, scan scan_calls "
    "times, pause pause_calls times, then repeat the scan and pause until reacquisition. "
    "Each accepted call is one second apart in this study. Maximize the mean clean arrival "
    "rate across development sessions. Preserve every timely physical search after departure. "
    "Avoid new false stops, wrong-person stops, extra exposure and expired commands. "
    "Among feasible ties prefer less exposure, faster search, then fewer activity changes. "
    "Use your own earlier results. Explore distinct configurations. The restart number is a "
    "diversification cue. Respond with exactly one JSON object containing wait_calls (integer "
    "0 to 4), scan_calls and pause_calls (integers 1 to 3), hypothesis and prediction "
    "(one short English sentence each). No code, formatting or additional keys."
)


def _space(wait, scan, pause):
    return [dict(wait_calls=w, scan_calls=s, pause_calls=p) for w, s, p in product(wait, scan, pause)]


def grid():
    return _space(range(3), (1, 3), (1, 3))


def domain():
    return _space(range(5), range(1, 4), range(1, 4))


def fixed(method, seed, slot):
    if method == "grid":
        candidate = grid()[slot - 1]
    elif method == "random":
        candidates = domain()
        candidate = random.Random(seed).sample(candidates, len(candidates))[slot - 1]
    else:
        raise ValueError("unknown fixed method")
    return _encode(
        dict(
            **candidate,
            hypothesis="A fixed recovery cycle can preserve opportunities to reacquire the target.",
            prediction="Compare clean arrivals and timely searches with History.",
        )
    ).decode()


def parse(raw):
    if not isinstance(raw, str) or len(raw.encode()) > 4096:
        raise ValueError("expected a short JSON proposal")
    obj = json.loads(raw, object_pairs_hook=_unique)
    _fields(obj, ("wait_calls", "scan_calls", "pause_calls", "hypothesis", "prediction"))
    notes = {}
    for key in ("hypothesis", "prediction"):
        value = obj.pop(key)
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > 320
            or not value.isprintable()
        ):
            raise ValueError("expected one short line of plain text")
        notes[key] = value.strip()
    return dict(candidate=validate_timer(obj), **notes)


def aggregate(score):
    fields = (
        "pairs",
        "clean",
        "timely",
        "visible",
        "rate",
        "delta",
        "wrong_seconds",
        "latency_s",
        "transitions",
        "eligible",
        "reasons",
    )
    return {k: score[k] for k in fields}


def request(seed, slot, slots, controls, trials):
    """Build a fresh object from a small allowlist. It never includes another restart."""
    return dict(
        instructions=INSTRUCTIONS,
        restart=seed,
        slot=slot,
        slots=slots,
        controls={r["name"]: aggregate(r["score"]) for r in controls},
        trials=[
            dict(
                slot=r["slot"],
                timer=r["candidate"],
                status=r["status"],
                result=aggregate(r["score"]) if r["score"] else None,
            )
            for r in trials
        ],
    )


def local(request, port, model, timeout):
    """Use a loopback chat server without credentials, redirects or executable model output."""
    body = dict(
        model=model,
        messages=[
            dict(role="system", content=request["instructions"]),
            dict(
                role="user",
                content=_encode({k: v for k, v in request.items() if k != "instructions"}).decode(),
            ),
        ],
        seed=request["restart"] + request["slot"],
        max_tokens=256,
        temperature=0.7,
    )
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", _encode(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("local inference failed")
        data = json.loads(response.read(65537))
        message = data["choices"][0]["message"]["content"]
        tokens = data.get("usage", {}).get("total_tokens")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError("invalid usage record")
        return message, tokens
    finally:
        conn.close()


def exchange(folder, query, wait, create):
    """A separate model process may write one plain JSON reply for this request."""
    root = Path(folder) / str(query["restart"])
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink():
        raise ValueError("unexpected link in proposal directory")
    key = f"{query['slot']:02d}-{digest(query)}"
    path = root / (key + ".request.json")
    create(path, query)
    reply = root / (key + ".response.json")
    end = monotonic() + wait
    while not reply.exists():
        if monotonic() >= end:
            return None
        sleep(min(0.25, max(0, end - monotonic())))
    if reply.is_symlink() or not reply.is_file():
        raise ValueError("expected a regular proposal file")
    with reply.open("rb") as stream:
        return stream.read(4097).decode("utf-8", "replace")
