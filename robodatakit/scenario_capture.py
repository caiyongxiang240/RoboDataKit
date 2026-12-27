"""Sample color and depth independently at their exposure times on a moving robot."""

from __future__ import annotations

from hashlib import sha256
from math import atan2, isfinite, pi, remainder
from numbers import Real
from pathlib import Path

import numpy as np

from .scenario import MOTION_HZ, Scenario, _motion
from .scenario_sensor import (
    LANDMARKS,
    Camera,
    camera_pose,
    depth_frame,
    depth_rays,
    depth_summary,
    estimate,
    motion_csv,
    motion_id,
    project,
)


def load_motion(path=None):
    """Return replay samples, original CSV bytes and JSON metadata from a single read.

    The file digest identifies the exact recording. The motion digest identifies the
    five angular residuals on the playback clock before phase and amplitude changes.
    """
    raw = None if path is None else Path(path).read_bytes()
    motion = None if raw is None else motion_csv(raw)
    metadata = dict(
        source="synthetic" if raw is None else "csv",
        raw_sha256=None if raw is None else sha256(raw).hexdigest(),
        motion_sha256=None if motion is None else motion_id(motion),
        rate_hz=MOTION_HZ,
        ticks=None if motion is None else len(motion),
        channels=["roll", "pitch", "pan", "nod", "bank"],
        units="rad",
        axes=["forward", "left", "up"],
        playback="periodic",
        preprocessing=(
            "synthetic gait"
            if raw is None
            else "gravity to tilt, angle unwrapping, linear resampling, centered periodic mean subtraction"
        ),
        baseline_samples=None if motion is None else 25,
    )
    return motion, raw, metadata


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


class CaptureRig:
    """Sample the person at exposure time and the gait at the last completed motion tick.

    Positive mounting pitch tilts the sensor pair upward. A positive phase advances
    gait playback. Depth bias shifts corrected radial ranges before validity checks.
    """

    def __init__(
        self,
        spec,
        camera,
        motion=None,
        *,
        mount_pitch_rad=0.0,
        gait_phase_ticks=0,
        depth_bias_m=0.0,
    ):
        if not isinstance(spec, Scenario) or not isinstance(camera, Camera):
            raise ValueError("expected a Scenario and a Camera")
        if not _finite(mount_pitch_rad) or not _finite(depth_bias_m):
            raise ValueError("mount_pitch_rad and depth_bias_m must be finite numbers")
        if type(gait_phase_ticks) is not int:
            raise ValueError("gait_phase_ticks must be an integer")
        self.spec = spec
        self.camera = camera
        self.mount_pitch_rad = float(mount_pitch_rad)
        self.gait_phase_ticks = gait_phase_ticks
        self.depth_bias_m = float(depth_bias_m)
        self.rays = depth_rays(camera)
        self.motion = None
        if motion is not None:
            values = np.asarray(motion)
            if values.dtype.kind not in "iuf":
                raise ValueError("expected numeric motion samples")
            self.motion = values.astype(float, copy=True)
            self.motion.setflags(write=False)
        self.motion_sha256 = None if motion is None else motion_id(self.motion)

    def capture(self, channel, time_s, tick, robot):
        """Return one sensor payload without advancing a tracker or exposing world coordinates."""
        if channel not in ("rgb", "depth"):
            raise ValueError("channel must be rgb or depth")
        if not _finite(time_s) or not 0 <= time_s <= self.spec.duration:
            raise ValueError("time_s must be within the scenario")
        # Compare tick boundaries directly. Multiplying 0.58 by 50 rounds below tick 29.
        if type(tick) is not int or not tick / MOTION_HZ <= time_s < (tick + 1) / MOTION_HZ:
            raise ValueError("tick must be the last completed motion tick at time_s")
        if not isinstance(robot, (tuple, list)) or len(robot) != 3 or not all(map(_finite, robot)):
            raise ValueError("expected a finite robot pose (x, y, heading)")
        masked = any(
            start <= time_s < stop and sensor in (channel, "both")
            for start, stop, sensor in self.spec.outages
        )
        angles = _motion(self.spec, tick + self.gait_phase_ticks, self.motion)
        center, axes = camera_pose(self.camera, robot, angles, mount_pitch_rad=self.mount_pitch_rad)
        if channel == "rgb":
            pan = remainder(atan2(axes[1, 0], axes[0, 0]) - robot[2], 2 * pi)
            if masked:
                return dict(pixels=(None,) * len(LANDMARKS), pan=pan, masked=True, status="masked")
            pixels = project(self.camera, center, axes, self.spec.person(time_s))
            if not any(pixels):
                status = "outside_view"
            elif estimate(self.camera, pixels, pan, None)[0]:
                status = "valid"
            else:
                status = "insufficient_landmarks"
            return dict(pixels=pixels, pan=pan, masked=False, status=status)

        if masked:
            return dict(depth=None, depth_hits=0, depth_coverage=0.0, masked=True, status="masked")
        grid, status = depth_frame(
            self.camera, self.rays, center, axes, self.spec.person(time_s), bias_m=self.depth_bias_m
        )
        return dict(**depth_summary(grid), masked=False, status=status)
