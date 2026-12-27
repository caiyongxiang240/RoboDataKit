"""Retain short incident windows and keep expert targets separate from policy proposals."""

from collections import deque
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
from queue import Full, Queue
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np

from .batch_store import SHA, atomic_json, digest
from .deployment import check_tensor, signature
from .experiment_record import file_sha256
from .feedback_drift import positive


def _save(root, event, frames):
    arrays = {k: np.stack([row[k] for row in frames]) for k in frames[0]}
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp) / "incident"
        folder.mkdir()
        payload = folder / "trajectory.npz"
        np.savez_compressed(payload, **arrays)
        record = dict(
            event, format="robodatakit.incident/1", frames=len(frames), sha256=file_sha256(payload)
        )
        record["id"] = digest(record)
        atomic_json(folder / "event.json", record)
        folder.rename(root / record["id"])


class Recorder:
    """Bound both the pre-trigger history and the number of pending disk writes."""

    def __init__(self, inbox, metrics, *, before, after, pending=2):
        self.inbox = Path(inbox)
        self.inbox.mkdir(exist_ok=True, parents=True)
        self.metrics = metrics
        self.history = deque(maxlen=positive(before, "before", 0))
        self.after = positive(after, "after", 0)
        self.current = None
        self.jobs = Queue(maxsize=positive(pending, "pending"))
        self.failed = None
        self.worker = Thread(target=self._write, name="feedback-writer", daemon=True)
        self.worker.start()

    def _write(self):
        while True:
            job = self.jobs.get()
            try:
                if job is None:
                    return
                event, frames = job
                _save(self.inbox, event, frames)
                self.metrics.capture(event["reason"])
            except Exception as error:
                self.failed = error
                self.metrics.reject("capture_error")
            finally:
                self.jobs.task_done()

    def push(self, frame, event):
        if self.current is not None:
            info, frames = self.current
            frames.append(frame)
            if event:
                info["additional"].append([len(frames) - 1, event["reason"]])
        elif event:
            info = dict(event, trigger=len(self.history), additional=[])
            frames = [*self.history, frame]
            self.current = (info, frames)
            self.history.clear()
        else:
            self.history.append(frame)
            return
        if len(frames) - info["trigger"] - 1 >= self.after:
            self.reset("complete")

    def reset(self, reason):
        self.history.clear()
        if self.current is not None:
            event, frames = self.current
            self.current = None
            try:
                self.jobs.put_nowait((dict(event, end=reason), frames))
            except Full:
                self.metrics.reject("capture_error")
                self.failed = RuntimeError("capture queue full")

    def close(self):
        self.reset("shutdown")
        self.jobs.put(None)
        self.worker.join()
        if self.failed is not None:
            raise RuntimeError("one or more incidents could not be saved") from self.failed


def _directory(inbox, capture):
    if not isinstance(capture, str) or not SHA.fullmatch(capture):
        raise ValueError("expected a full incident identifier")
    folder = Path(inbox) / capture
    if folder.is_symlink():
        raise ValueError("invalid incident directory")
    return folder


def _read(folder, name):
    path = folder / name
    if path.is_symlink():
        raise ValueError("incident files cannot be symbolic links")
    return path.read_bytes()


def read_capture(inbox, capture):
    folder = _directory(inbox, capture)
    record = json.loads(_read(folder, "event.json"))
    if (
        record.get("format") != "robodatakit.incident/1"
        or record.get("id") != capture
        or digest({k: v for k, v in record.items() if k != "id"}) != capture
    ):
        raise ValueError("incident metadata changed")
    payload = _read(folder, "trajectory.npz")
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError("incident trajectory changed")
    with np.load(BytesIO(payload), allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    n = positive(record["frames"], "frames")
    inputs, output = signature(record)
    for key, (dtype, shape) in {**inputs, "prediction": output}.items():
        check_tensor(key, arrays[key], (dtype, (n, *shape[1:])))
    stamps = arrays["stamps"]
    check_tensor("stamps", stamps, (np.dtype("int64"), (n,)))
    clocks = arrays["camera_stamps"]
    check_tensor("camera stamps", clocks, (np.dtype("int64"), (n, len(record["schema"]["cameras"]))))
    if (
        stamps[0] < 0
        or np.any(stamps[1:] <= stamps[:-1])
        or np.any(clocks < 0)
        or np.any(clocks > stamps[:, None])
        or not 0 <= record["trigger"] < n
    ):
        raise ValueError("invalid incident timing")
    return record, arrays


def _validate(decision, record, arrays):
    if not isinstance(decision, dict) or decision.get("capture") != record["id"]:
        raise ValueError("review must identify the incident")
    name = decision.get("reviewer")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("identify the reviewer")
    fields = {"capture", "reviewer", "decision"}
    if decision.get("decision") == "reject" and set(decision) == fields:
        return None
    if (
        set(decision) != fields | {"split", "stamps", "action"}
        or decision["decision"] != "approve"
        or decision["split"] not in ("train", "validation")
    ):
        raise ValueError("approve corrected commands with an explicit split, or reject the incident")
    stamps = decision["stamps"]
    if (
        not isinstance(stamps, list)
        or any(type(s) is not int for s in stamps)
        or stamps != arrays["stamps"].tolist()
    ):
        raise ValueError("expert timestamps must match all decisions exactly")
    targets = np.asarray(decision["action"])
    if targets.dtype.kind not in "iuf":
        raise ValueError("supply numeric expert commands")
    targets = targets.astype(np.float32)
    check_tensor(
        "expert commands",
        targets,
        (np.dtype("float32"), (record["frames"], record["schema"]["action_dim"])),
    )
    return targets


def review(inbox, decision):
    """Seal one explicit decision. A concurrent reviewer cannot replace the first review."""
    if not isinstance(decision, dict):
        raise ValueError("expected a review object")
    capture = decision.get("capture")
    record, arrays = read_capture(inbox, capture)
    _validate(decision, record, arrays)
    folder = _directory(inbox, capture)
    result = dict(format="robodatakit.incident-review/1", review=decision)
    result["id"] = digest(result)
    with TemporaryDirectory(dir=folder) as tmp:
        src = Path(tmp) / "review.json"
        atomic_json(src, result)
        os.link(src, folder / "review.json")
    return result


def reviewed(inbox, manifest):
    """Read only completed reviews for this parent. Verify the evidence again at training time."""
    for folder in sorted(Path(inbox).iterdir()):
        if not SHA.fullmatch(folder.name) or not (folder / "review.json").exists():
            continue
        record, arrays = read_capture(inbox, folder.name)
        if record["release"] != manifest["id"]:
            continue
        if record["schema"] != manifest["schema"] or record["model"] != manifest["model"]:
            raise ValueError("incident differs from parent schema")
        receipt = json.loads(_read(folder, "review.json"))
        if receipt.get("format") != "robodatakit.incident-review/1" or receipt.get("id") != digest(
            {k: v for k, v in receipt.items() if k != "id"}
        ):
            raise ValueError("review digest mismatch")
        accepted = receipt["review"]
        targets = _validate(accepted, record, arrays)
        if targets is not None:
            inputs = {k: arrays[k] for k in ("stamps", "camera_stamps", "state", "rgb") if k in arrays}
            yield dict(
                inputs,
                action=targets,
                release=record["release"],
                id=folder.name,
                session=record["session"],
                review_id=receipt["id"],
                split=accepted["split"],
            )
