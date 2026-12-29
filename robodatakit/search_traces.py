"""Publish each paired-search episode once and recover its original compute charge."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import gzip
from hashlib import sha256
from math import isfinite
from pathlib import Path
from time import perf_counter

from .batch_store import SHA, _encode, digest
from .bench_engine import unpack
from .bench_overlap import Index
from .bench_plan import _fields, _text
from .mining_runs import publish, write
from .pair_plan import read
from .pair_world import job_for, simulate
from .search_policy import make_policy, measure

_TRACE = "trace.json.gz"
_RECEIPT = "receipt.json"


def _metadata(folder):
    paths = (folder / _RECEIPT, folder / _TRACE)
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or any(p.is_symlink() or not p.is_file() for p in paths)
        or set(folder.iterdir()) != set(paths)
    ):
        raise ValueError("expected one regular receipt and trace per search job")
    receipt = read(paths[0])
    _fields(receipt, ("key", "owner", "sha256", "seconds"))
    _text(receipt["owner"])
    seconds = receipt["seconds"]
    if (
        receipt["key"] != folder.name
        or not isinstance(receipt["sha256"], str)
        or not SHA.fullmatch(receipt["sha256"])
        or type(seconds) not in (int, float)
        or not isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError("invalid search receipt")
    return receipt


def _verified(folder, receipt):
    raw = (folder / _TRACE).read_bytes()
    if sha256(raw).hexdigest() != receipt["sha256"]:
        raise ValueError("search trace digest mismatch")
    return raw


class Evidence:
    """Share immutable traces across slots under the study driver's exclusive lock.

    The job digest binds the scene, future, policy, training seed and simulator.
    The slot that first publishes the job owns its elapsed time, even if the
    driver stops before it can record the corresponding experiment.
    """

    def __init__(self, root, models, *, replay=False, readonly=False):
        self.root = Path(root)
        self.models = models
        self.replay = replay
        self.readonly = readonly
        self._rows = OrderedDict()
        self._replayed = OrderedDict()
        self._check_root()
        if not readonly:
            self.root.mkdir(parents=True, exist_ok=True)

    def _check_root(self):
        if (
            ".." in self.root.parts
            or self.root.is_symlink()
            or (self.root.exists() and not self.root.is_dir())
        ):
            raise ValueError("expected a local search trace directory")

    def _folder(self, key):
        if not isinstance(key, str) or not SHA.fullmatch(key):
            raise ValueError("invalid search job key")
        return self.root / key

    def _episode(self, candidate, case, seed, future, owner):
        spec, custom = make_policy(candidate, self.models, seed)
        key = digest(job_for(case, future, spec, custom=custom))
        folder = self._folder(key)
        if folder.exists() or folder.is_symlink():
            receipt = _metadata(folder)
            raw = _verified(folder, receipt)
            identity = (key, receipt["sha256"])
            if self.replay and identity not in self._replayed:
                actual = simulate(case, future, spec, custom=custom)
                if _encode(actual) != gzip.decompress(raw):
                    raise ValueError("search replay differs from the published trace")
                self._replayed[identity] = None
                if len(self._replayed) > 2048:
                    self._replayed.popitem(last=False)
        else:
            if self.readonly:
                raise ValueError(f"missing published search job {key}")
            start = perf_counter()
            run = simulate(case, future, spec, custom=custom)
            seconds = perf_counter() - start
            if run["key"] != key or digest(run["job"]) != key:
                raise ValueError("simulator returned a different search job")
            raw = gzip.compress(_encode(run), compresslevel=2, mtime=0)
            receipt = dict(key=key, owner=owner, sha256=sha256(raw).hexdigest(), seconds=seconds)
            with publish(folder) as staging:
                (staging / _TRACE).write_bytes(raw)
                write(staging / _RECEIPT, receipt)
        return raw, dict(receipt, hit=receipt["owner"] != owner)

    def panel(self, candidate, panel, *, owner):
        """Measure each return and departure in order. A retry retains its original receipts."""
        self._check_root()
        _text(owner)
        if not panel or len({(case["id"], seed) for case, seed in panel}) != len(panel):
            raise ValueError("expected distinct case and seed pairs in a nonempty panel")
        rows, receipts = [], []
        for case, seed in panel:
            pair = [
                self._episode(candidate, case, seed, future, owner) for future in ("return", "departure")
            ]
            # Recheck disk content on every access. Retain only small, derived measurements.
            identity = tuple((r["key"], r["sha256"]) for _, r in pair)
            if identity not in self._rows:
                left, right = (unpack(raw, r["key"]) for raw, r in pair)
                self._rows[identity] = measure(case, seed, left, right)
                if len(self._rows) > 1024:
                    self._rows.popitem(last=False)
            self._rows.move_to_end(identity)
            rows.append(deepcopy(self._rows[identity]))
            receipts.extend(r for _, r in pair)
        return rows, receipts

    def calls(self, receipts):
        """Yield verified policy input windows one episode at a time for overlap audits."""
        self._check_root()
        for receipt in receipts:
            _fields(receipt, ("key", "owner", "sha256", "seconds", "hit"))
            folder = self._folder(receipt["key"])
            original = _metadata(folder)
            if type(receipt["hit"]) is not bool or _encode(receipt) != _encode(
                dict(original, hit=receipt["hit"])
            ):
                raise ValueError("search receipt differs from the published record")
            run = unpack(_verified(folder, original), original["key"])
            yield from Index().add_run(run, "search")

    def account(self, owner, *, candidate=None, panel=None):
        """Recover published work for a failed slot, including an unpaired episode."""
        self._check_root()
        _text(owner)
        receipts = []
        if self.root.exists():
            for path in sorted(self.root.iterdir()):
                if path.name.startswith(".robodatakit-") and not path.is_symlink() and path.is_dir():
                    continue  # The worker may have stopped before the atomic rename.
                folder = self._folder(path.name)
                receipt = _metadata(folder)
                if receipt["owner"] == owner:
                    unpack(_verified(folder, receipt), receipt["key"])
                    receipts.append(dict(receipt, hit=False))
        if panel is not None:
            # Failed candidates never earn a score. Check the published prefix against
            # the same jobs a successful panel would have requested, in the same order.
            expected = []
            for case, seed in panel:
                for future in ("return", "departure"):
                    spec, custom = make_policy(candidate, self.models, seed)
                    expected.append(
                        (digest(job_for(case, future, spec, custom=custom)), case, seed, future)
                    )
            if {r["key"] for r in receipts} != {k for k, *_ in expected[: len(receipts)]}:
                raise ValueError("failed slot does not own the expected prefix")
            if self.replay:
                for _, case, seed, future in expected[: len(receipts)]:
                    self._episode(candidate, case, seed, future, owner)
        return receipts
