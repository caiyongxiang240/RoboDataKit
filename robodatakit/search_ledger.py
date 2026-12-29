"""Keep one append-only sequence of requests, responses and results per study."""

from __future__ import annotations

from contextlib import contextmanager
from http.client import HTTPException
from math import isfinite
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from time import perf_counter

from . import search_proposals as proposals
from .batch_store import SHA, _encode, digest
from .bench_plan import _fields, _text
from .pair_plan import read
from .search_plan import protocol

TRANSCRIPT = "robodatakit.search.transcript/1"


def check(path, expected):
    if path.is_symlink() or not path.is_file() or digest(read(path)) != digest(expected):
        raise ValueError(f"missing or changed search record {path.name}")


def create(path, data):
    """Publish a fully flushed record without replacing a concurrent publication."""
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
            staged = Path(stream.name)
            try:
                stream.write(_encode(data) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.link(staged, path)
            finally:
                staged.unlink(missing_ok=True)
    check(path, data)


@contextmanager
def exclusive(root):
    """A local database lock is released by the OS even if the driver dies."""
    if root.is_symlink() or (root / ".lock").is_symlink():
        raise ValueError("expected a local study directory")
    root.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(root / ".lock", timeout=0)
    try:
        try:
            connection.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise ValueError("a search driver already holds this directory") from exc
        yield
    finally:
        connection.close()


class Journal:
    """Accept only a contiguous prefix of the schedule. Bind each event to its predecessor."""

    def __init__(self, root, study, *, readonly):
        self.folder = root / "ledger"
        if self.folder.is_symlink():
            raise ValueError("unexpected ledger link")
        if not readonly:
            self.folder.mkdir(exist_ok=True)
        self.parent = digest(study)
        self.index = 0
        self.readonly = readonly
        names = sorted(p.name for p in self.folder.iterdir() if not p.name.startswith(".pending-"))
        if names != [f"{i:05}.json" for i in range(1, len(names) + 1)]:
            raise ValueError("noncontiguous ledger")
        self.length = len(names)

    def peek(self, kind, owner):
        if self.index == self.length:
            return None
        path = self.folder / f"{self.index + 1:05}.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError("expected a regular ledger record")
        event = read(path)
        _fields(event, ("parent", "kind", "owner", "data"))
        if (event["parent"], event["kind"], event["owner"]) != (self.parent, kind, owner):
            raise ValueError("unexpected event or broken ledger chain")
        return event["data"]

    def append(self, kind, owner, data):
        event = dict(parent=self.parent, kind=kind, owner=owner, data=data)
        path = self.folder / f"{self.index + 1:05}.json"
        if self.index < self.length:
            check(path, event)
        elif self.readonly:
            raise ValueError("incomplete search ledger")
        else:
            create(path, event)
            self.length += 1
        self.parent = digest(event)
        self.index += 1

    def finish(self):
        if self.index != self.length:
            raise ValueError("unexpected trailing search events")


def _response(reply):
    _fields(reply, ("query", "response", "seconds", "tokens"))
    seconds = reply["seconds"]
    tokens = reply["tokens"]
    raw = reply["response"]
    if (
        not isinstance(reply["query"], str)
        or not SHA.fullmatch(reply["query"])
        or type(seconds) not in (int, float)
        or not isfinite(seconds)
        or seconds < 0
        or (tokens is not None and (type(tokens) is not int or tokens < 0))
        or (raw is not None and (not isinstance(raw, str) or len(raw) > 4097))
    ):
        raise ValueError("invalid recorded model response")
    return reply


def source(config, *, recording=None, exchange=None, port=None, model=None, timeout=60):
    if sum(v is not None for v in (recording, exchange, port)) != 1:
        raise ValueError("select exactly one adaptive proposer")
    if recording is not None:
        tape = read(recording)
        _fields(tape, ("format", "model", "rounds", "protocol"))
        _text(tape["model"])

        if model or tape["format"] != TRANSCRIPT or tape["protocol"] != protocol(config):
            raise ValueError("incompatible proposal transcript")
        expected = [(s, i) for s in config["seeds"] for i in range(1, config["slots"] + 1)]
        if not isinstance(tape["rounds"], list) or len(tape["rounds"]) != len(expected):
            raise ValueError("incomplete proposal transcript")
        for row, key in zip(tape["rounds"], expected):
            _fields(row, ("seed", "slot", "query", "response", "seconds", "tokens"))
            copy = row.copy()
            if digest([copy.pop("seed", None), copy.pop("slot", None)]) != digest(key):
                raise ValueError("unexpected order in proposal transcript")
            _response(copy)
        return dict(mode="recording", model=tape["model"], transcript=tape)
    _text(model)
    if port is not None:
        if not 1 <= port <= 65535 or not 1 <= timeout <= 600:
            raise ValueError("invalid local inference port or timeout")
        return dict(mode="local", model=model, port=port, timeout=timeout)
    return dict(mode="exchange", model=model)


def bind_exchange(folder, controls):
    """The control event binds this mailbox to a model, a plan and this run's receipts."""
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / ".study.json"
    if not marker.exists() and any(folder.iterdir()):
        raise ValueError("a new search requires an empty proposal directory")
    create(marker, dict(controls=controls))


def propose(journal, owner, source, query, *, exchange, wait):
    """Never reissue a live request whose provider may already have accepted it."""
    mode = source["mode"]
    sent = journal.peek("request", owner) is not None
    journal.append("request", owner, query)
    prior = journal.peek("reply", owner)
    tokens = None
    key = digest(query)
    if mode == "recording":
        item = next(
            r
            for r in source["transcript"]["rounds"]
            if (r["seed"], r["slot"]) == (query["restart"], query["slot"])
        )
        reply = {k: v for k, v in item.items() if k not in ("seed", "slot")}
    elif prior is not None:
        reply = prior
    elif journal.readonly:
        raise ValueError("missing recorded proposal")
    else:
        start = perf_counter()
        if mode == "exchange":
            raw = proposals.exchange(exchange, query, wait, create)
            if raw is None:
                return None
        elif mode == "local":
            raw = None
            if not sent:
                try:
                    raw, tokens = proposals.local(
                        query, source["port"], source["model"], source["timeout"]
                    )
                except (
                    OSError,
                    HTTPException,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    AttributeError,
                ):
                    raw = None
        else:
            raise ValueError("unknown proposal mode")
        reply = dict(
            query=key,
            response=raw[:4097] if isinstance(raw, str) else None,
            tokens=tokens,
            seconds=perf_counter() - start,
        )
    if _response(reply)["query"] != key:
        raise ValueError("recorded response does not match development feedback")
    journal.append("reply", owner, reply)
    return reply
