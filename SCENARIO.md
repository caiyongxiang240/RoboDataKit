# RoboDataKit v2.1 · Can a policy find a person again?

A robot sees a person three meters ahead. Five seconds into the approach, the person moves two meters to the left. The robot can still finish the task if it turns to search. A policy that waits indefinitely sees an empty view at every subsequent decision.

A recorded video would give both policies the same next image. A **closed-loop simulation** updates the robot's pose after each decision and computes the next view from that pose. The mobile simulator applies that idea to one person and a mobile robot. The [vision, language and action experiment](VLA.md) uses the same environment to ask whether a learned policy changes its behavior when the instruction changes.

## Follow one recovery

Run these commands from the repository root with a fresh pair of output paths. The first command installs the video tools. The simulation itself uses the base package.

```bash
python -m pip install ".[replay]"
robodatakit scenario approach_side --output side.json
robodatakit scenario-replay side.json --overview --output side.mp4
```

The [simulator](robodatakit/scenario.py) writes a decision trace to `side.json`. The [renderer](robodatakit/scenario_replay.py) reconstructs the camera view on the left of the video. The map on the right shows the robot in teal and the person in amber. The shaded wedge marks the horizontal field of the depth sensor. The policy sees only the camera and sensor observations. The map lets a reviewer compare them with the actual positions.

| Elapsed time | Observation | Decision from the reference policy |
|---|---|---|
| 0.00 s | The person appears in the center of the image. The tracker assigns identifier 1. | Approach at 0.30 m/s. |
| 5.40 s | Color detection fails. A depth reading sustains the track. | Continue along the original approach direction. |
| 5.73 s | Three consecutive measurements have failed. The tracker retires identifier 1. | Wait in place for two seconds. |
| 7.73 s | The view still contains no detection. | Search by walking along an arc. |
| 9.00 s | The person returns to view with identifier 2. | Begin a new approach along the observed bearing. |
| 13.80 s | Six consecutive approach readings place the person within 1.10 m. | End the episode. The true separation is 1.077 m. |

The table reports the default synthetic run with the rule-based recovery policy. Its 208 readings include time zero. The final separation comes from the two positions in the trace. The arrival test uses the measured range. Keeping both values helps explain why a policy might stop too early.

## Identify which decision changes the outcome

Replace the reference policy with one that always requests an approach. Both runs start from the same state and lose the same track. Only the reference policy decides to search.

```python
from robodatakit.scenario import Scenario, recover, run_scenario

scene = Scenario("approach_side")
for policy in (recover, lambda observation, history: "approach"):
    report = run_scenario(scene, policy)
    print(report["summary"])
```

The second run reaches the 20-second timeout with no recovery. The simulator honors the requested activity throughout. An approach needs a valid range and a target direction before the robot can advance. A search can move without either measurement.

Each call to `policy(observation, history)` returns `"wander"`, `"approach"` or `"wait"`. The history holds the earlier observation and decision pairs in order. Under the default fixed controller, a new approach fixes its direction from the first available bearing. It turns toward that direction at up to 1.2 radians per second. It starts translating when the heading error falls below 0.04 radians. Missing measurements pause translation. Switching activity or losing the track clears the direction.

For a search with speed $v$, turn rate $\omega$ and heading $\theta$, one motion update advances the planar pose by

$$
(x', y', \theta') =
(x + v\cos(\theta)\Delta t,\ y + v\sin(\theta)\Delta t,\ \theta + \omega\Delta t).
$$

The motion clock advances every 20 milliseconds. The observation clock runs at 15 readings per second. Reading $i$ uses the latest completed motion tick $\lfloor 50i/15 \rfloor$. The first five ticks are 0, 3, 6, 10 and 13. Rounding every interval to three ticks would make the robot travel too slowly.

## Relate a measurement to the scene

The [sensor model](robodatakit/scenario_sensor.py) places a standing person at the specified position and turns the silhouette toward the camera. Seventeen landmarks describe the face, torso and limbs. The robot's heading, body tilt and neck joints determine the camera center and orientation. The forward axis points along the optical axis. The other two axes point left and up.

For a landmark at camera coordinates $(X,Y,Z)$ with $X>0$, the normalized image coordinates are $u=-Y/X$ and $v=-Z/X$. With $r^2=u^2+v^2$, the factor $1+k_1r^2+k_2r^4$ models radial lens distortion. The focal lengths scale the result into pixels. The principal point shifts the origin to the optical center. The model discards projections outside the 640 × 480 image.

Four observations now answer different questions.

| Quantity | Interpretation |
|---|---|
| `rgb` | The color camera sees the chest and at least two complete pairs among the face edges, shoulders and hips. |
| `depth` | A 40 × 30 grid of time-of-flight rays intersects the silhouette. The nearest range remains at least 0.19 m after a 0.30 m correction. |
| `track_id` | A color detection started a track. A depth reading can maintain it through a visual interruption. The third consecutive missing measurement ends it. |
| `range_m` | The active track has a current range estimate. Color supplies a width-based estimate when available. Otherwise the tracker uses corrected depth. |

The color estimate uses the widest visible pair. Near the image center, a pair of known width $W$ spanning $w$ pixels indicates a camera distance of approximately $f_x W/w$. The implementation adjusts for the viewing angle and adds the forward camera offset. Depth alone supplies no fresh bearing. In the saved trace, missing measurements appear as `null`.

These measurements come from geometry. A policy that needs only numerical inputs can skip rendering entirely. Calling `observation.image()` draws the visible landmarks and links as an eight-bit color image. Calling `observation.state()` returns the tracking flag, the current measurement flag, range in meters and bearing in radians. Missing numbers use zero. The original observation retains the distinction between a centered detection and an unavailable bearing.

## Change one cause at a time

The six presets isolate different stages of the task. The three search presets use the `survey` policy, which follows a fixed path for the full duration. The approach presets use `recover`, which can change that path after a loss. The command-line option `--policy` selects either policy for any preset.

| Preset | What to inspect |
|---|---|
| `wander_center` | A person enters the field of view during a turn. |
| `wander_edge` | The person leaves the edge of the image and the track expires. |
| `wander_sway` | Repeated camera motion interrupts a track near the image edge. |
| `approach_center` | The robot reaches a stationary person without losing the track. |
| `approach_side` | The person moves sideways while the robot follows its initial bearing. |
| `approach_close` | The person moves toward the robot and leaves the usable sensing range. |

First, run the same search path with and without camera motion. The preset amplifies the synthetic gait by a factor of eight to stress the edge of the image.

```python
from robodatakit.scenario import Camera, Scenario, run_scenario

for sway in (1, 0):
    trace = run_scenario(Scenario("wander_sway", sway=sway))
    print(trace["summary"]["losses"], trace["frames"][-1]["rgb"])

for correction in (0.30, 0):
    trace = run_scenario(Scenario("approach_close"), camera=Camera(correction=correction))
    sample = trace["frames"][82]
    print(sample["rgb"], sample["depth"], trace["summary"]["losses"])
```

Both search runs finish with a detection. The moving camera loses the track four times and reacquires it four times. The fixed camera keeps one track. Counting only the final detection would hide every interruption.

The second comparison changes the depth correction. At 5.47 seconds both cameras have lost the visual detection. With the default correction the nearest return falls below the minimum range. With zero correction it remains valid at approximately 0.40 m. In this simulated case the tracker loses the person only in the first run. The second run satisfies the arrival test at a true separation of just 0.40 m. That difference shows why the recorded separation matters alongside the success flag.

## Replay measured motion on a new path

A recording can replace the synthetic gait. Prepare a comma-separated file with at least 25 uniformly spaced samples at 50 Hz. Use the header `gx,gy,gz,nj1,nj2,head_joint`. The first three columns give the gravity vector in the body frame, pointing down along negative vertical when level. The final three columns give neck pan, upward pitch and roll in radians.

The loader converts gravity to roll and pitch, unwraps all five angles and subtracts a centered 25-sample moving average from each channel. The window wraps around both ends of the recording. This offline calculation removes slow changes in posture and retains the shorter oscillations. The simulator repeats the residual sequence and applies it to the new path. A sway multiplier of one preserves the recorded residual amplitude.

```bash
printf '%s\n' '{"distance": 3.2, "lateral": 1.8, "hold": 1.5}' > scene.json
printf '%s\n' '{"fx": 455, "fy": 455, "neck_height": 1.2}' > camera.json
robodatakit scenario approach_side --parameters scene.json --camera camera.json \
  --motion gait.csv --output measured.json
robodatakit scenario-replay measured.json --output first-person.mp4
```

The scene accepts the fields of `Scenario` except the case name. Lengths use meters, angles use radians and times use seconds. Camera overrides use the fields of `Camera`. The defaults represent an example mounting. Supply the measured calibration for the recording when available.

## Use the same views for training and review

The trace stores the person position and height, camera center and orientation, and image calibration for each trajectory. The reverse path reprojects those values without invoking the policy or loading the original motion file. It also works with traces from `vla-scenario`. For exact training pixels, iterate over `render_views(trace)` before video compression.

```python
import json
from pathlib import Path
from robodatakit.scenario_replay import render_views

trace = json.loads(Path("side.json").read_text())
for frame, image in zip(trace["frames"], render_views(trace)):
    assert image.shape == (480, 640, 3)
    print(frame["time"], frame["action"])
```

The [training adapter](robodatakit/vla_scenario.py) adds the time since the last track and pairs each view with a language instruction. It reserves both instructions at one initial distance for validation. The [VLA chapter](VLA.md) follows these demonstrations through fine-tuning and a fresh rollout. The separate [grasp experiment](VISION.md) uses physical contacts to evaluate a different action space.

Run `python -m unittest tests.test_scenario` to verify the two clocks, the policy comparison, the sensor experiments and pixel equality between live and reconstructed observations.

A successful recovery still costs time. Could the robot keep the person in view throughout the turn? [v2.2 · Closed-loop evaluation](CLOSED_LOOP.md) holds the scene and the policy fixed and updates the steering direction after each observation.

[Guide](GUIDE.md) · [Command reference](docs/README.md) · [Examples](examples/README.md)
