"""Use one sensor clock for fixed-view scoring and freshly rendered closed-loop decisions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from math import atan2, hypot, remainder, tau

import numpy as np

from .scenario import Scenario
from .scenario_async import _EMPTY, _Episode, _outcome
from .scenario_control import PursuitConfig
from .scenario_sensor import Camera
from .scenario_timing import Timing
from .trajectory_alignment import FRONT, _image


@dataclass(frozen=True)
class Case:
    """Initial conditions for a new run. No recorded observations or commands cross this boundary."""

    scene: Scenario
    timing: Timing
    controller: str
    camera: Camera
    tuning: PursuitConfig | None = None
    motion: np.ndarray | None = None

    @classmethod
    def from_trace(cls, trace, motion=None):
        return cls(
            Scenario(**trace["scenario"]),
            Timing(**trace["timing"]),
            trace["controller"],
            Camera(**trace["camera"]),
            PursuitConfig(**trace["tuning"]) if trace["tuning"] else None,
            motion,
        )


class _Exposures(_Episode):
    """Reconstruct the robot pose at exposure separately from the later application pose."""

    def capture(self, now, channel, index):
        if channel == "rgb":
            self.poses.append(self.drive.pose)
        super().capture(now, channel, index)


def _truth(scene, pose, packet, hz):
    points = [p for p in packet["pixels"] if p]
    if not points:
        return []
    u, v = zip(*points)
    box = [
        max(0, min(u) / 4 - 1.5),
        max(0, min(v) / 4 - 1.5),
        min(160, max(u) / 4 + 1.5),
        min(120, max(v) / 4 + 1.5),
    ]
    x, y, _ = scene.person(packet["capture"] / hz)
    dx, dy = x - pose[0], y - pose[1]
    return [
        dict(id=0, box=box, bearing_rad=remainder(atan2(dy, dx) - pose[2], tau), range_m=hypot(dx, dy))
    ]


def fixed_views(case, trace, episode):
    """Yield one decoded view per distinct delivered, unmasked color packet in a verified episode."""
    tape = trace["decisions"]

    def recorded(obs, history):
        return tape[len(history)]["action"]

    replay = _Exposures(
        case.scene, case.timing, case.camera, case.motion, case.controller, case.tuning, recorded
    )
    replay.poses = []
    replay.run()
    if len(replay.poses) != len(trace["packets"]["rgb"]) or len(tape) != len(episode.time):
        raise ValueError("exposure replay differs from the recording")
    seen = set()
    for decision, (_, image) in zip(tape, episode.cameras[FRONT].frames()):
        idx = decision["rgb"]
        if idx is None or idx in seen:
            continue
        seen.add(idx)
        packet = trace["packets"]["rgb"][idx]
        if not packet["masked"]:
            truth = _truth(case.scene, replay.poses[idx], packet, trace["hz"])
            yield idx, image, packet, truth


def predictions(detector, image, camera, pan):
    """Convert a box center to a base-relative bearing using camera pan at exposure."""
    outputs = []
    for obj in detector(image):
        x1, _, x2, _ = obj["box"]
        bearing = pan + atan2(camera.cx / 4 - (x1 + x2) / 2, camera.fx / 4)
        outputs.append(dict(obj, bearing_rad=remainder(bearing, tau)))
    return outputs


class _VisualEpisode(_Episode):
    """Run the detector only on frames selected by the causal inbox."""

    def observe(self, now, selected, color, depth):
        if self.detector is None:
            return super().observe(now, selected, color, depth)
        idx = selected["rgb"]
        best = None
        if color and not color["masked"]:
            if idx != self.previous:
                image = _image(color)
                boxes = predictions(self.detector, image, self.camera, color["pan"])
                if self.edit is not None:
                    boxes = self.edit(idx, boxes)
                self.previous = idx
                self.frames[idx] = dict(
                    capture=color["capture"],
                    available=color["available"],
                    start=now,
                    sha256=sha256(image.tobytes()).hexdigest(),
                    predictions=boxes,
                )
            if idx not in self.drop:
                candidates = self.frames[idx]["predictions"]
                best = max(
                    (p for p in candidates if p["score"] >= self.threshold),
                    key=lambda p: p["score"],
                    default=None,
                )
        distance = depth.get("depth") if best is None else best["range_m"]
        bearing = None if best is None else best["bearing_rad"]
        # Retain the same depth fallback as the geometric baseline. The policy never receives boxes or pose.
        return self.tracker.observe(
            now / self.timing.hz, _EMPTY, best is not None, depth.get("depth"), distance, bearing
        )


def losses(decisions, hz, end):
    """Score track changes when inference completes, excluding pending observations."""
    events = []
    tracking = False
    for row in decisions:
        if row["complete"] > end:
            break
        current = row["track_id"] is not None
        if tracking and not current:
            events.append(dict(lost=row["complete"], recovered=None, within_one_second=False))
        if not tracking and current and events:
            event = events[-1]
            event.update(
                recovered=row["complete"], within_one_second=row["complete"] - event["lost"] <= hz
            )
        tracking = current
    return events


def run_visual(case, detector, *, delay_ms, threshold=0.5, drop=(), edit=None):
    """Start from the initial pose. With no detector use the original v2.4 landmark estimator."""
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("expected a score threshold in [0, 1]")
    timing = replace(case.timing, inference_ms=delay_ms)
    episode = _VisualEpisode(
        case.scene, timing, case.camera, case.motion, case.controller, case.tuning, "recover"
    )
    episode.frames = {}
    episode.detector = detector
    episode.edit = edit
    episode.previous = None
    episode.threshold = threshold
    episode.drop = set(drop)
    if (episode.drop and detector is None) or any(type(k) is not int or k < 0 for k in episode.drop):
        raise ValueError("suppress only nonnegative detector packet indices")
    end = episode.run()
    outcome = _outcome(episode, end)
    events = losses(episode.decisions, timing.hz, end)
    outcome.update(losses=len(events), recoveries=sum(e["recovered"] is not None for e in events))
    return dict(
        method="geometry" if detector is None else "pixels",
        inference_ms=delay_ms,
        hz=timing.hz,
        suppressed=sorted(episode.drop),
        frames=episode.frames,
        decisions=episode.decisions,
        skipped=episode.skipped,
        events=events,
        summary=dict(
            **outcome,
            false_stop=outcome["sensor_arrival"] and not outcome["verified"],
            within_one_second=sum(e["within_one_second"] for e in events),
            unresolved=sum(e["recovered"] is None for e in events),
            busy=sum(e["reason"] == "busy" for e in episode.skipped),
        ),
    )
