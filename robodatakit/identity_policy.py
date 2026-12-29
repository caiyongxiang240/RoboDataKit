"""Bind a requested image region to a stream of temporary track numbers."""

from __future__ import annotations

from dataclasses import dataclass

from .identity_tracker import Tracker, distance
from .perception_metrics import _iou
from .scenario import Observation

METHODS = ("nearest", "motion", "appearance")


@dataclass(frozen=True)
class Selection:
    state: str
    observation: Observation

    @property
    def action(self):
        """Adapt target-aware states to the three existing activity commands."""
        if self.state in ("start", "follow"):
            return "approach"
        return "wander" if self.state == "search" else "wait"


class Follower:
    """Select from camera detections only. A reference box is supplied once at enrollment."""

    def __init__(self, method):
        if method not in METHODS:
            raise ValueError("choose nearest, motion or appearance")
        self.method = method
        self.tracker = Tracker("appearance" if method == "appearance" else "motion")
        self.lock = self.anchor = self.last_seen = None
        self.distinctive = False

    def _select(self, observations):
        if not observations:
            return None
        if self.method == "nearest":
            return min(observations, key=lambda obj: obj["range_m"])
        same = next((o for o in observations if o["track"] == self.lock), None)
        if self.method == "motion":
            return same
        # An identical shirt observed at enrollment disqualifies color-only rebinding.
        if not self.distinctive:
            return same
        candidates = sorted(
            ((distance(self.anchor, o["feature"]), i) for i, o in enumerate(observations))
        )
        best, idx = candidates[0]
        if best > 0.35 or (len(candidates) > 1 and candidates[1][0] - best < 0.08):
            return None
        return observations[idx]

    def step(self, time_s, detections, *, reference_box=None):
        """Return a selection and the visible numbered boxes, without modifying detections."""
        first = self.lock is None
        if first != (reference_box is not None):
            raise ValueError("supply the reference box exactly once on the first frame")
        if first:
            scores = [_iou(reference_box, d["box"]) for d in detections]
            if sum(s >= 0.5 for s in scores) != 1:
                raise ValueError("reference must identify exactly one initial detection")
        numbers = self.tracker.update(time_s, detections)
        objects = [dict(d, track=i) for d, i in zip(detections, numbers)]
        if first:
            chosen = objects[scores.index(max(scores))]
            self.anchor = chosen["feature"].copy()
            self.distinctive = all(
                distance(self.anchor, d["feature"]) > 0.43 for d in objects if d is not chosen
            )
        else:
            chosen = self._select(objects)
        if chosen is not None:
            self.lock, self.last_seen = chosen["track"], time_s
            state = "start" if first else "follow"
            obs = Observation(
                time_s, True, chosen["range_m"], self.lock, chosen["range_m"], chosen["bearing_rad"], ()
            )
        else:
            state = "lost" if time_s - self.last_seen <= 0.4 + 1e-9 else "search"
            obs = Observation(time_s, False, None, None, None, None, ())
        return Selection(state, obs), [dict(box=o["box"], track=o["track"]) for o in objects]
