"""Rotate aligned camera rays and apply measured detection and range errors at exposure time."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from math import cos, hypot, isfinite
from random import Random

import numpy as np
from PIL import Image, ImageDraw

from . import fidelity_motion, reid_engine
from .batch_store import digest
from .fidelity_detector import Detector
from .identity_replay import _actor
from .identity_scene import CX, FX, HEIGHT, WIDTH, _SHIRTS, _silhouette, detect_people
from .memory_replay import _resize
from .reid_scene import Scene
from .scenario import SENSOR_HZ
from .scenario_sensor import _rotation

# The narrow field of view and a fixed optical center define the v3.5 camera.
CY = HEIGHT / 2
PAD = 64
SIZE = WIDTH + 2 * PAD, HEIGHT + 2 * PAD
SENSORS = ("Rigid", "Gait", "Depth", "Detection", "Independent", "Combined")
NEW = ("brake", "swerve")


def _ease(t):
    u = min(max(t, 0), 1)
    return u * u * (3 - 2 * u)


class Path(Scene):
    """Add two unseen paths while preserving the reference occlusion and arrival rule."""

    def __init__(self, case, future):
        self.path_name = case["geometry"]
        base = {"brake": "edge", "swerve": "decoy"}.get(self.path_name, self.path_name)
        super().__init__(dict(case, geometry=base), future)

    def actors(self, time):
        target, other = super().actors(time)
        if target is None or self.path_name not in NEW:
            return target, other
        # After the crossing, one person slows and moves back toward the center.
        # The second path changes direction once more in view of the robot.
        if self.path_name == "brake":
            delta = 0.42 * _ease((time - 3.8) / 1.6)
        else:
            delta = 0.58 * _ease((time - 3.6) / 1.6) - 0.83 * _ease((time - 5.2) / 2)
        return (target[0], target[1] + self.path.side * delta), other


@lru_cache(maxsize=2)
def _background(screen):
    view = Image.new("RGB", SIZE, (223, 231, 236))
    pen = ImageDraw.Draw(view)
    pen.rectangle((0, PAD + 60, SIZE[0], SIZE[1]), fill=(192, 206, 211))
    for row in (66, 74, 87, 108):
        pen.line((0, row + PAD, SIZE[0], row + PAD), fill=(164, 181, 188))
    for col in range(-200, 361, 56):
        pen.line((80 + PAD, 60 + PAD, col + PAD, HEIGHT + PAD), fill=(164, 181, 188))
    if screen:
        pen.rectangle((0, 4 + PAD, SIZE[0], 106 + PAD), fill=(143, 155, 166))
        for col in range(-60, WIDTH + PAD, 10):
            pen.line((col + PAD, 4 + PAD, col + PAD, 106 + PAD), fill=(126, 138, 149))
    return view


@lru_cache(maxsize=512)
def _rays(roll, pitch):
    """Pull each output ray back to the overscanned reference plane, including the image edges."""
    t = _rotation(0, pitch, roll)
    left = (CX - np.arange(WIDTH)) / FX
    up = (CY - np.arange(HEIGHT)[:, None]) / FX
    x, y, z = [a + b * left + c * up for a, b, c in t]
    u = np.rint(PAD + CX - FX * y / x).astype(np.int32)
    v = np.rint(PAD + CY - FX * z / x).astype(np.int32)
    if x.min() <= 0 or u.min() < 0 or v.min() < 0 or u.max() >= SIZE[0] or v.max() >= SIZE[1]:
        raise ValueError("camera ray outside calibrated canvas")
    return v * SIZE[0] + u


def project(scene, pose, time, roll, pitch):
    """Render the v3.5 silhouettes beyond the crop so a turn can reveal new pixels."""
    if roll == pitch == 0:
        return scene.render(pose, time)
    rays = _rays(roll, pitch)
    x, y, yaw = pose
    basis = _rotation(yaw, 0, 0)
    screen = scene.screened(time)
    view = _background(screen).copy()
    owner = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    depth = np.zeros_like(owner, dtype=np.uint16)
    layers = []
    for actor, point in enumerate(scene.actors(time), 1):
        if point is None or (screen and point[0] > 2.95):
            continue
        dx, dy = point[0] - x, point[1] - y
        forward = dx * basis[0, 0] + dy * basis[1, 0]
        if forward < 0.2:
            continue
        center = CX - FX * (dx * basis[0, 1] + dy * basis[1, 1]) / forward
        layers.append((forward, center, hypot(dx, dy), actor))
    for forward, center, distance, actor in sorted(layers, reverse=True):
        layer = Image.new("RGBA", SIZE)
        shirt = (int(scene.side < 0) + (actor - 1) * int(not scene.uniform)) % 2
        scale = FX / forward
        _silhouette(ImageDraw.Draw(layer), center + PAD, 53 + PAD, scale, _SHIRTS[shirt])
        if scene.striped and actor == 2:
            data = np.asarray(layer).copy()
            panel = data[:, :, 0] == _SHIRTS[shirt][0]
            radius = round(0.065 * scale)
            panel[PAD + 53 - radius : PAD + 53 + radius] = False
            data[panel, :3] = _SHIRTS[1 - shirt]
            layer = Image.fromarray(data)
        mask = layer.getchannel("A")
        view.paste(layer, mask=mask)
        covered = np.asarray(mask).take(rays) != 0
        depth[covered] = round(1000 * distance)
        owner[covered] = actor
    rgb = np.asarray(view).reshape(-1, 3).take(rays, axis=0)
    return rgb, depth, owner


def _key(seed, channel):
    return int(digest([seed, channel])[:15], 16)


class RangeErrors:
    """Keep a separate stream per public proposal rank, independent of hidden actor labels."""

    def __init__(self, profile, seed):
        from . import fidelity_depth

        fidelity_depth.validate(profile)
        self.sample = fidelity_depth.sample
        self.model = profile
        self.seed = _key(seed, "range")
        self.previous = []

    def apply(self, i, detections, stats):
        if not i:
            return detections
        rng = Random((self.seed << 32) + i)
        rho = self.model["lag_correlation"]
        current = []
        output = []
        errors = []
        for j, d in enumerate(detections):
            q, retain = rng.random(), rng.random()
            if j < len(self.previous) and retain < rho:
                q = self.previous[j]
            current.append(q)
            cosine = cos(d["bearing_rad"])
            axial = d["range_m"] * cosine
            lo, hi = self.model["support_m"]
            stats["outside"] += int(not lo <= axial <= hi)
            reading = self.sample(self.model, axial, q)
            if reading is None:
                stats["invalid"] += 1
                continue
            value = round(reading / cosine, 6)
            errors.append(abs(value - d["range_m"]) * 1000)
            output.append(dict(d, range_m=value))
        self.previous = current
        if errors:
            stats["depth_error_mm"] = round(sum(errors) / len(errors), 4)
        return output


class Optics:
    """Share only pure rasterization results across policies visiting the same camera pose."""

    def __init__(self, case, future, angles):
        self.world = (dict(case), future)
        self.scene = Path(case, future)
        self.angles = angles
        self.expose = lru_cache(maxsize=300)(self._expose)

    def _expose(self, index, pose):
        roll, pitch = (0.0, 0.0) if self.angles is None else fidelity_motion.exposure(self.angles, index)
        rgb, depth, mask = project(self.scene, pose, index / SENSOR_HZ, roll, pitch)
        key = sha256(rgb.tobytes() + depth.astype("<u2", copy=False).tobytes()).hexdigest()
        return key, rgb, depth, mask, detect_people(rgb, depth), roll, pitch


def angles(models, sensor, seed):
    if sensor not in SENSORS:
        raise ValueError("unknown sensor intervention")
    if sensor in ("Gait", "Independent", "Combined"):
        return fidelity_motion.generate(models["motion"], _key(seed, "gait"), 750)
    return None


class Camera:
    """An isolated, sequential detector and range sampler for one rollout."""

    def __init__(self, optics, models, sensor, seed, *, detector=None):
        if sensor not in SENSORS:
            raise ValueError("unknown sensor intervention")
        self.optics = optics
        self.scene = optics.scene
        self.world = optics.world
        self.detector = detector
        if detector is None and sensor in ("Detection", "Independent", "Combined"):
            self.detector = Detector(
                models["detector"], _key(seed, "detection"), independent=sensor == "Independent"
            )
        self.depth = (
            RangeErrors(models["depth"], seed)
            if sensor in ("Depth", "Independent", "Combined")
            else None
        )
        self.log = []

    def capture(self, index, pose):
        if index != len(self.log):
            raise ValueError("expected consecutive exposures from frame zero")
        key, rgb, depth, owner, detections, roll, pitch = self.optics.expose(index, tuple(pose))
        if self.detector is not None:
            detections, stats = self.detector.step(index, detections, rgb, depth)
        else:
            stats = dict(inputs=len(detections), missed=0, extra=0, invalid=0)
        stats.update(roll=roll, pitch=pitch, outside=0, depth_error_mm=None)
        if self.depth is not None:
            detections = self.depth.apply(index, detections, stats)
        # Include the histogram in the audit digest before reducing it to a match score.
        h = sha256()
        for d in detections:
            h.update(np.asarray(d["feature"], dtype="<f8").tobytes())
            h.update(
                np.asarray(
                    [*d["box"], d["score"], d["range_m"], d["bearing_rad"]], dtype="<f8"
                ).tobytes()
            )
        self.log.append(dict(stats, measurements=h.hexdigest()))
        labels = [_actor(owner, d["box"]) for d in detections]
        return key, _resize(rgb), detections, labels, bool((owner == 1).any())


def simulate(camera, setting, policy):
    run = reid_engine.simulate(*camera.world, setting, policy, camera=camera)
    for frame, stats in zip(run["frames"], camera.log):
        frame["sensor"] = stats
    return run


def render(trajectory, calibration, *, sensor=None):
    """Replay saved poses through a chosen sensor with no policy or steering calls."""
    spec = trajectory["setting"]
    seed = spec["seed"]
    sensor = spec["sensor"] if sensor is None else sensor
    optics = Optics(trajectory["case"], trajectory["future"], angles(calibration, sensor, seed))
    camera = Camera(optics, calibration, sensor, seed)
    for i, frame in enumerate(trajectory["frames"]):
        pose = frame["pose"]
        if (
            frame["t"] != i / SENSOR_HZ
            or len(pose) != 3
            or any(type(v) not in (int, float) or not isfinite(v) for v in pose)
        ):
            raise ValueError("expected a finite planar pose at each 15 Hz exposure")
        key, _, detections, _, _ = camera.capture(i, pose)
        _, rgb, depth, *_ = optics.expose(i, tuple(pose))
        yield dict(
            t=frame["t"],
            pose=pose,
            rgb=rgb,
            depth_mm=depth,
            image=key,
            detections=detections,
            sensor=camera.log[-1],
        )
