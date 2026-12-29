"""Render matched identity challenges with a separate label image for evaluation."""

from __future__ import annotations

from math import cos, isfinite, sin

from .identity_scene import FX, _SHIRTS, Crossing, render
from .pair_world import HIDE_FRAME
from .scenario import SENSOR_HZ

CLEAR_FRAME = 66
GEOMETRIES = ("crossing", "intercept", "edge", "symmetric")
OFFSETS = (0.14, 0.21, 0.26)
APPEARANCES = ("distinct", "similar", "equal")
_FIELDS = {
    "session",
    "side",
    "shirt",
    "appearance",
    "distance",
    "geometry",
    "clear_frame",
    "assignment",
    "turn",
}
_HIDE = HIDE_FRAME / SENSOR_HZ


def _validate(case, future):
    stress = isinstance(case, dict) and case.get("geometry") == "decoy"
    if not isinstance(case, dict) or case.keys() != (_FIELDS | {"offset_m"} if stress else _FIELDS):
        raise ValueError("expected a complete identity challenge")
    if (
        future not in ("return", "departure")
        or not isinstance(case["session"], str)
        or not case["session"].strip()
        or case["geometry"] not in (*GEOMETRIES, "decoy")
        or case["appearance"] not in APPEARANCES
        or case["shirt"] not in ("blue", "orange")
        or type(case["distance"]) not in (int, float)
        or not 3.15 <= case["distance"] <= 3.85
        or type(case["clear_frame"]) is not int
        or not HIDE_FRAME < case["clear_frame"] <= 150
    ):
        raise ValueError("invalid identity scene or future")
    for key in ("turn", "side", "assignment"):
        if type(case[key]) is not int or case[key] not in (-1, 1):
            raise ValueError("expected a signed turn, side and assignment")
    if stress and (
        case["clear_frame"] != CLEAR_FRAME
        or case["offset_m"] not in OFFSETS
        or case["distance"] - case["offset_m"] <= 2.95
    ):
        raise ValueError("expected a decoy behind the screen at a registered depth offset")
    if case["geometry"] == "symmetric":
        if case["appearance"] != "equal" or future != "return":
            raise ValueError("symmetric assignments require equal shirts and a return")
    elif case["assignment"] != 1:
        raise ValueError("only symmetric scenes admit a second assignment")


def _ramp(t, start, stop):
    return min(1.0, max(0.0, (t - start) / (stop - start)))


class Scene:
    """Keep the reference side, shirt hue, screen clock and hidden assignment independent."""

    def __init__(self, case, future):
        _validate(case, future)
        self.geometry = case["geometry"]
        self.offset = case.get("offset_m")
        self.distance = case["distance"]
        self.assignment = case["assignment"]
        self.clear = case["clear_frame"] / SENSOR_HZ
        self.schedule = "departure" if future == "departure" else "extended"
        self.path = Crossing(self.schedule, side=case["side"])
        # The shared renderer uses side for shirt color. Only the path sets physical side.
        self.side = 1 if case["shirt"] == "blue" else -1
        self.uniform = case["appearance"] == "equal"
        self.striped = case["appearance"] == "similar"

    def screened(self, time):
        return _HIDE <= time < self.clear

    def _twins(self, t):
        # Both people stand still on either side of the blackout. The second
        # person takes a deeper route behind the screen so their paths can cross.
        u = _ramp(t, _HIDE, self.clear)
        blend = u * u * (3 - 2 * u)
        offset = self.assignment * 0.58
        first = 0.22 + blend * offset
        second = (1 - blend) * (-0.95) + blend * (0.22 - offset)
        detour = 0.80 * 4 * blend * (1 - blend)
        side = self.path.side
        return (self.distance, first * side), (self.distance + detour, second * side)

    def actors(self, time):
        """Return the physical positions, including an occluded person until departure."""
        if not isfinite(time) or time < 0:
            raise ValueError("expected a finite nonnegative time")
        if self.geometry == "symmetric":
            return self._twins(time)
        target, other = self.path.actors(time)
        s = self.path.side
        if self.geometry == "crossing":
            return ((self.distance, target[1]) if target is not None else None), other

        # The standard intercept and edge paths keep the nearer person in front of the screen.
        x = other[0] + 0.35 * _ramp(time, 3.0, 4.4)
        if self.geometry in ("intercept", "decoy"):
            if self.offset is not None:
                # Pass behind the target, then approach the screen once the paths diverge.
                # The detour starts between the final exposed frame and the first covered frame.
                x = self.distance + 0.70 * _ramp(time, 1.94, 2.55)
                x -= (0.70 + self.offset) * _ramp(time, 3.2, self.clear)
            # The target reverses course out of sight. The other person moves
            # through the position predicted by constant-velocity extrapolation.
            gap = max(0.0, time - _HIDE)
            y = 0.82 - 0.4 * max(0.0, min(time, _HIDE) - 0.55)
            y += 0.5 * min(gap, 0.8) ** 2 - 0.4 * min(gap, 0.8)
            y += 0.44 * _ramp(gap, 0.8, 1.9)
            distractor = -0.95 + 0.50 * _ramp(time, 0, 2) + 0.45 * _ramp(time, 2, 2.65)
            distractor -= 0.72 * _ramp(time, 2.65, 4.4)
        else:
            # The faster path can end beyond the edge of the last camera view.
            y = 0.82 - 2.27 * _ramp(time, 0.55, 4.4)
            distractor = -0.95 + 0.29 * _ramp(time, 0, 2) + 1.16 * _ramp(time, 2, 4.4)
        return ((self.distance, s * y) if target is not None else None), (x, s * distractor)

    def render(self, pose, time):
        """Return color, range in millimetres and private pixel ownership."""
        rgb, depth, owner = render(self, pose, time)
        if self.striped:
            # Preserve a 13 cm horizontal stripe on the second garment. Recolor
            # only the public garment pixels, independently of the scoring mask.
            x, y, yaw = pose
            dx, dy = self.actors(time)[1]
            z = (dx - x) * cos(yaw) + (dy - y) * sin(yaw)
            if z >= 0.20:
                rgb = rgb.copy()
                stripe = int(self.side > 0)
                panel = rgb[:, :, 0] == _SHIRTS[stripe][0]
                radius = round(FX * 0.065 / z)
                panel[max(0, 53 - radius) : 53 + radius] = False
                rgb[panel] = _SHIRTS[1 - stripe]
        return rgb, depth, owner
