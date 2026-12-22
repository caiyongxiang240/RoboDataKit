"""Physical parallel-jaw pick and hold on a Cartesian stage, with two RGB views.

All lengths are metres. The controller sees measured stage xyz and jaw gap.
Only reset initializes qpos. Subsequently position actuators move the stage
and the free object interacts with the table and pads via MuJoCo contacts.
"""

from __future__ import annotations

import numpy as np

FPS = 10
HORIZON = 24
CAMERAS = ("top", "oblique")
STATE_NAMES = ACTION_NAMES = ("x", "y", "z", "width")
LIFT = 0.08
HOLD_STEPS = 4
SUBSTEPS = 50
START = np.array([0.0, -0.10, 0.145, 0.092])
LOW = np.array([-0.145, -0.145, 0.020, 0.026])
HIGH = np.array([0.145, 0.145, 0.170, 0.096])

# The palm and stems are visual only. Each black contact pad slides along
# its own outward axis. Its joint coordinate is half the nominal inner gap.
XML = """
<mujoco model="RoboDataKit Cartesian pick">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="5"/>
  <visual>
    <global offwidth="512" offheight="512"/>
    <quality offsamples="0" shadowsize="512"/>
    <headlight ambient=".38 .38 .38" diffuse=".35 .35 .35" specular=".10 .10 .10"/>
    <map znear=".01" zfar="5"/>
  </visual>
  <default>
    <geom type="box" condim="4" friction="1.5 0.004 0.0001"
          solref="0.006 1" solimp=".95 .99 .001"/>
    <default class="visual">
      <geom contype="0" conaffinity="0" mass="0" rgba=".02 .64 .72 1"/>
    </default>
    <default class="pad">
      <geom mass=".028" size=".006 .024 .017" rgba=".04 .09 .15 1"/>
    </default>
    <default class="slide">
      <joint type="slide" range="-.145 .145"/>
    </default>
  </default>
  <worldbody>
    <light pos="-.4 -.45 .8" dir=".35 .4 -1" diffuse=".55 .55 .55" castshadow="false"/>
    <camera name="top" pos="0 0 .74" fovy="30"/>
    <camera name="oblique" pos=".32 -.51 .355" xyaxes=".85 .53 0 -.25 .4 .89" fovy="33"/>
    <geom name="table" pos="0 0 -.015" size=".8 .8 .015" rgba=".42 .51 .57 1"/>
    <body name="stage" gravcomp="1">
      <joint class="slide" name="x" axis="1 0 0"/>
      <joint class="slide" name="y" axis="0 1 0"/>
      <joint class="slide" name="z" axis="0 0 1" range=".020 .170"/>
      <geom type="box" mass=".15" contype="0" conaffinity="0"
            pos="0 .030 .059" size=".065 .009 .010" rgba=".04 .24 .35 1"/>
      <body name="left" pos="-.006 0 0" gravcomp="1">
        <joint class="slide" name="left" axis="-1 0 0" range=".013 .048"/>
        <geom name="left_pad" class="pad"/>
        <geom class="visual" pos="0 .010 .036" size=".007 .020 .023"/>
      </body>
      <body name="right" pos=".006 0 0" gravcomp="1">
        <joint class="slide" name="right" axis="1 0 0" range=".013 .048"/>
        <geom name="right_pad" class="pad"/>
        <geom class="visual" pos="0 .010 .036" size=".007 .020 .023"/>
      </body>
    </body>
    <body name="block" pos="0 0 .020">
      <freejoint name="cube_pose"/>
      <geom name="cube" size=".02 .02 .02" mass=".032" rgba="1 .09 .018 1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="x" kp="1000" kv="28"/>
    <position joint="y" kp="1000" kv="28"/>
    <position joint="z" kp="1000" kv="28"/>
    <position joint="left" kp="600" kv="8"/>
    <position joint="right" kp="600" kv="8"/>
  </actuator>
</mujoco>
"""


def _targets(command):
    """Map [x, y, z, width] to three carriage and two opposed jaw targets."""
    a = np.asarray(command, dtype=np.float64)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError("expected a finite [x,y,z,width] command")
    x, y, z, width = np.clip(a, LOW, HIGH)
    return [x, y, z, width / 2, width / 2]


def _sample_xy(seed, shifted):
    if type(seed) is not int or seed < 0 or type(shifted) is not bool:
        raise ValueError("expected a nonnegative integer seed and a boolean shifted flag")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(int(shifted),)))
    if not shifted:
        return rng.uniform(-0.07, 0.07, size=2)
    while True:
        xy = rng.uniform(-0.10, 0.10, size=2)
        if np.max(np.abs(xy)) >= 0.08:
            return xy


class GraspEnv:
    """Reset before stepping. Rendering is lazy and reused across trials."""

    def __init__(self, size=64):
        import mujoco

        if type(size) is not int or not 16 <= size <= 512:
            raise ValueError("size must be an integer in [16, 512]")
        self.size = size
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self._cube = self.model.geom("cube").id
        self._pads = (self.model.geom("left_pad").id, self.model.geom("right_pad").id)
        self._renderer = None
        self._t = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _state(self):
        q = self.data.qpos
        return np.array([q[0], q[1], q[2], q[3] + q[4]], dtype=np.float32)

    def reset(self, seed, shifted=False):
        """Sample an object, settle on the table, and return proprioception only."""
        self._xy = _sample_xy(seed, shifted)
        m, d = self.model, self.data
        self.mj.mj_resetData(m, d)
        d.qpos[:5] = d.ctrl[:] = _targets(START)
        d.qpos[5:7] = self._xy
        self.mj.mj_step(m, d, nstep=SUBSTEPS)
        self.mj.mj_forward(m, d)
        self._z0 = float(d.qpos[7])
        self._t = self._held = 0
        self._acquired = self._lost = False
        return self._state()

    def observe(self):
        """Render both views of the same state, without advancing the simulator."""
        if self._t is None:
            raise RuntimeError("reset before observing")
        if self._renderer is None:
            self._renderer = self.mj.Renderer(self.model, height=self.size, width=self.size)
        rgb = []
        for name in CAMERAS:
            self._renderer.update_scene(self.data, camera=name)
            rgb.append(self._renderer.render().copy())
        return np.stack(rgb)

    def _check(self):
        if self._t is None or self._t >= HORIZON:
            raise RuntimeError("reset before the next episode")

    def expert(self):
        """Scripted demonstration using privileged initial XY, never a policy input."""
        self._check()
        x, y = self._xy
        points = [
            (0, START),
            (5, (x, y, 0.145, 0.092)),
            (10, (x, y, 0.024, 0.092)),
            (13, (x, y, 0.024, 0.030)),
            (19, (x, y, 0.145, 0.030)),
            (HORIZON, (x, y, 0.145, 0.030)),
        ]
        for (t0, a), (t1, b) in zip(points, points[1:]):
            if self._t < t1:
                w = (self._t + 1 - t0) / (t1 - t0)
                return np.asarray((1 - w) * np.asarray(a) + w * np.asarray(b), dtype=np.float32)

    def _contacts(self):
        touches = set()
        for pair in self.data.contact.geom:
            if pair[0] == self._cube:
                touches.add(pair[1])
            elif pair[1] == self._cube:
                touches.add(pair[0])
        return tuple(pad in touches for pad in self._pads)

    def step(self, action):
        """Run 100 ms. Success is evaluated at the end of the fixed horizon."""
        self._check()
        m, d = self.model, self.data
        d.ctrl[:] = _targets(action)
        steady = True
        for _ in range(SUBSTEPS):
            self.mj.mj_step(m, d)
            bilateral = all(self._contacts())
            if self._acquired and not bilateral:
                self._lost = True
            self._acquired |= bilateral
            steady &= bilateral and float(d.qpos[7]) - self._z0 >= LIFT
        self.mj.mj_forward(m, d)
        contacts = self._contacts()
        bilateral = all(contacts)
        height = float(d.qpos[7]) - self._z0
        self._lost |= self._acquired and not bilateral
        self._acquired |= bilateral
        self._held = self._held + 1 if steady and bilateral and height >= LIFT else 0
        self._t += 1
        return self._state(), dict(
            height=height,
            contacts=contacts,
            bilateral=bilateral,
            held=self._held,
            lost=self._lost,
            success=self._t == HORIZON and self._held >= HOLD_STEPS and not self._lost,
        )
