# RoboDataKit v0.2 · Detecting anomalies in joint motion

The last three joint positions in a six-frame episode are 0.3, 0.4 and 0.8, sampled 0.1 seconds apart. The values are finite and the clock advances regularly, so the [basic audit](AUDIT.md) passes. Yet the joint travels four times as far in the last interval as it does in the preceding one.

The example thresholds flag speed at frame 5 and acceleration at frame 4. To locate the movement in a recording, we first need to understand why the two measurements refer to different frames.

## 1. Assign measurements to frames

Let `q` represent joint position in `observation.state` and `t` represent elapsed seconds since the episode began. Frame numbers start at zero. The last three frames define two intervals.

| Frame | Time (s) | Position | Average velocity since the previous row |
|---:|---:|---:|---:|
| 3 | 0.3 | 0.3 | — |
| 4 | 0.4 | 0.4 | (0.4 − 0.3) / 0.1 = 1 |
| 5 | 0.5 | 0.8 | (0.8 − 0.4) / 0.1 = 4 |

### Velocity describes one interval

[`TrajectoryMonitor._pair`](robodatakit/trajectory.py) computes velocity on each axis from adjacent frames `left` and `right` using the measured interval.

```python
dt = right.t - left.t
v = (right.q - left.q) / dt
```

The report assigns the interval average to the right endpoint. Frame 5 receives velocity 4, and `dt_s` records the duration. Thresholds apply to the absolute value. The report retains the sign to show direction.

### Acceleration describes a change between intervals

The two velocities represent the interval midpoints at 0.35 and 0.45 seconds. Their difference divided by the midpoint spacing gives (4 − 1) / 0.1 = 30. The intervals meet at frame 4. When frame 5 arrives, the monitor assigns the acceleration to frame 4.

For unequal durations `self.prev_dt` and `dt`, the midpoint spacing remains half their sum.

```python
a = 2.0 * (v - self.prev_v) / (dt + self.prev_dt)
```

At constant interval `h`, this reduces to `(q[i] - 2*q[i-1] + q[i-2]) / h**2`. A measurement error ε in the middle position shifts the acceleration estimate by −2ε/h². The same noise has a larger effect at higher sampling rates. The monitor retains raw readings, so measure noise at rest when calibrating thresholds.

The [irregular sampling test](tests/test_motion_edges.py) uses $q(t)=-t^2$ sampled at 0, 0.030 and 0.067 seconds. The average velocities are −0.030 and −0.097. The midpoint formula gives the exact acceleration of −2. Dividing by the last interval alone gives approximately −1.81.

## 2. Distinguish abrupt commands from sustained pauses

The measured position describes where the robot moved. The command describes what the controller requested. These signals support separate checks.

### How far did the command change in one step?

Let `u` denote the command in `action`. Subtract consecutive commands to identify axes exceeding the step limit.

```python
step = right.u - left.u
indices = np.flatnonzero(np.abs(step) > limit)
```

For a target angle, `step` measures the change in target. For incremental control it measures the change between increments. Recalibrate this per-step limit when the sampling rate or command representation changes. Even a normal gripper closure can exceed it.

One rule firing on multiple axes in one frame counts once. The arrays `axes`, `values` and `limits` correspond element by element. Three consecutive violations count three times. Commands and states can have different dimensions. A missing command invalidates the command differences that involve it, while valid positions can still yield velocity and acceleration.

### Is the robot stationary or drifting slowly?

At 10 samples per second, six frames span five intervals, or 0.5 seconds. A displacement of 0.02 each step gives a speed of 0.2, below an example limit of 0.5. Yet the joint moves 0.1 in half a second. A position range limit of 0.03 distinguishes this drift from a pause.

A stationary segment must meet all three conditions.

- Every enabled axis stays at or below `idle_speed` in absolute velocity.
- The difference between the maximum and minimum position over the segment stays within `idle_range` on each enabled axis.
- At least two samples span at least `idle_seconds`, allowing one microsecond for rounding.

`IdleWindow` stores candidate samples in a double-ended queue. If a new reading exceeds the range, the monitor removes the oldest sample and recomputes the extrema until the remaining suffix fits. A short drift before a pause can thus leave the pause intact.

Once the minimum duration is reached, the monitor clears the queue and retains the endpoints and per-axis extrema. A speed or range violation, a discontinuity or the end of the file closes the segment. `close` emits each nonoverlapping segment once. Candidate storage grows with frame count and dimension. For long windows at high sampling rates, per-axis monotonic queues could reduce repeated extrema calculations.

## 3. Verify four rules with three demonstrations

Run the commands from the repository root with new paths for data and reports. The synthetic data uses 10 samples per second. Episode 0 reproduces the opening example, episode 1 changes a command from 0.2 to 0.9 and episode 2 holds position.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_motion_demo.py motion-demo
python -m robodatakit check motion-demo --trajectory examples/motion.json --json motion-report.json
python -m unittest discover -s tests -v
```

The [JSON configuration](examples/motion.json) supplies the thresholds. The [reference report](reference/motion.json) contains four warnings, giving status `WARN` and exit code 0.

| Rule | Episode | Frame | Measurement | Trigger |
|---|---:|---|---|---|
| `joint_speed` | 0 | 5 | ≈4 | Magnitude above 3 |
| `joint_acceleration` | 0 | 4 | ≈30 | Magnitude above 20 |
| `action_jump` | 1 | 3 | ≈0.7 | Magnitude above 0.5 |
| `stationary_segment` | 2 | 0–5 | 0.5 s, zero range | Speed at most 0.05, range at most 0.01, duration at least 0.5 s |

In Python, `counts` includes every occurrence and `examples` retains the first ten locations per rule. A basic audit error still makes the overall status `FAIL`.

```python
import json
from pathlib import Path
from robodatakit import check

config = json.loads(Path("examples/motion.json").read_text())
report = check("motion-demo", trajectory=config)
print(report["trajectory"]["peak_abs"])
for e in report["examples"]:
    print(e["rule"], e["episode"], e["frame"], e.get("end_frame"))
```

| Call | Scope |
|---|---|
| `check(path)` | Structure, frame order, timestamps and numerical validity |
| `check(path, trajectory={})` | Also collect per-axis absolute peaks and valid pair and triple counts |
| `check(path, trajectory=config)` | Apply configured rules. `stationary_seconds` is `null` when stationary detection is disabled |

## 4. Decide when subtraction is valid

Consecutive rows can belong to different episodes. Differencing across a boundary creates an artificial jump. [The auditor](robodatakit/audit.py) reads Parquet in batches of 4,096 rows. [The trajectory monitor](robodatakit/trajectory.py) carries state across batches and tests continuity using the records.

| Stage | Responsibility |
|---|---|
| `main` in `cli.py` | Read the configuration from `--trajectory` and identify the report path from `--json` |
| `Audit.scan_file` | Preserve the source file, row, episode and frame |
| `TrajectoryMonitor.push` | Construct a `Sample` and check continuity with the previous point |
| `_pair` and `_measure` | Retain the previous velocity and duration, update peaks and window counts, and group axis warnings |
| `IdleWindow.push` and `close` | Extend or finalize a stationary segment |
| `TrajectoryMonitor.summary` | Collect channel names, settings, valid counts, peaks, stationary duration and units |

A new episode or shard, a missing frame, an invalid index, a nonpositive interval or excessive sampling jitter resets the difference history. The default tolerance is 20% of the nominal period plus one microsecond. Valid calculations still use the measured interval.

## 5. Calibrate limits on recorded motion

Start with an empty configuration to collect statistics for the SO-101 grasp demonstrations. Reuse an existing download of the pinned revision if available.

```bash
sh examples/fetch_so101.sh so101
python -m robodatakit check so101 --trajectory examples/stats.json --json stats-report.json
```

**Check the sample counts.** The [reference statistics](reference/so101-motion.json) cover 11,939 rows from 50 episodes. Each episode loses its first frame for velocity and command differences, leaving 11,889 intervals. Acceleration requires three frames, leaving 11,839 windows. A zero `valid_windows` count gives a `null` peak because no valid measurement exists.

**Establish the units.** Compare `axis_names` with the [dataset metadata](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/blob/f641879e22172be7e8161d5e6c1503c2d2feb657/meta/info.json). The metadata gives the sampling rate and channel names. Check angular units against the [recording driver](https://github.com/huggingface/lerobot/blob/main/src/lerobot/robots/so_follower/so_follower.py#L65-L74) and device settings. Angles in degrees yield degrees per second. Normalized positions yield normalized units per second. Unwrap continuously rotating joints across ±π before differencing.

**Estimate thresholds from normal demonstrations.** Match hardware, sampling rate, task and command representation. Collect absolute velocity, acceleration and command differences for each axis. Choose initial limits from high percentiles and evaluate false positives and missed events on independent episodes. Retain window measurements separately for percentiles because the summary stores peaks.

Each rule accepts a nonnegative scalar or a per-axis array. A `null` entry disables warnings for that axis while preserving peak statistics. This allows a position check to exclude force readings or switches. The following configuration monitors jumps on the second command axis only.

```json
{"max_action_step": [null, 0.5]}
```

Stationary detection requires all three `idle_` settings. Speed and range must use the same axes. Estimate noise during known pauses and validate against slow movement, normal grasps and waiting periods.

A gripper may decelerate precisely when it touches an object. To interpret that warning, [v0.3 synchronizes the camera recording and joint traces](REPLAY.md).

---

[Return to the RoboDataKit guide](GUIDE.md)
