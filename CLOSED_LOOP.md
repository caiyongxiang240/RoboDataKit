# RoboDataKit v2.2 · Can the robot keep a moving person in view?

A robot approaches a person 3.20 meters ahead. Five seconds into the approach, the person moves two meters to the left in one second. By 5.80 seconds, a robot that kept its initial heading has lost the person. A second robot has turned far enough to keep all 17 body landmarks in view.

Both robots chose the same activity, **approach**. What changed was how each robot executed that decision. This chapter separates the policy that chooses an activity from the controller that turns it into motion. We can then change one of them and follow the consequences through the next observation, the next decision and the final distance.

## Inspect the first difference

Run the [six scenes](examples/scenario_plan.json) from the repository root with Python 3.12. Use a new output directory for each experiment.

```bash
python -m pip install .
robodatakit scenario-eval examples/scenario_plan.json --output lab22-rules
```

Open `lab22-rules/scene-01.html` locally. Choose **Next loss**. The two panels share a sensor clock. The map shows the robot and the person from above, while the camera shows the landmarks that remain in view. The policy receives only the sensor observations.

![At the first loss, the left robot waits with an empty image while the right robot steers toward the person.](docs/closed-loop.png)

Select **Next recovery**. The left robot finds the person at 8.87 seconds and starts a second approach. The right robot stays on its first track. Both arrive, but the right robot takes 3.27 fewer seconds. Now open `scene-03.html`. The left robot stops first, yet the person is still 1.39 meters away. To interpret these results we need to distinguish what the robot measures from what the evaluator can verify.

## Advance one decision at a time

The [world](robodatakit/scenario.py) holds the robot pose, the person’s path and the sensor geometry. A **closed loop** begins when the robot observes the scene. The policy selects an activity, the controller moves the robot and the world generates the next observation from its new pose. Replaying the original observation sequence after changing an action would break this dependency.

```python
from robodatakit.scenario import Scenario, World, recover
from robodatakit.scenario_eval import score_trace

scene = Scenario("approach_side", distance=3.2)
world = World(scene, controller="pursuit")
history = []
while not world.done:
    observation = world.observation
    action = recover(observation, tuple(history), hold=scene.hold)
    world.step(action)
    history.append((observation, action))

result = score_trace(world.trace())
print(result["verified_arrival"], result["losses"], round(result["end_s"], 2))
```

This prints `True 0 11.07`. The policy receives the current `Observation` and earlier observation–action pairs. It can request `wander`, `approach` or `wait`. It has no access through those inputs to the person’s world coordinates, future waypoints or outage schedule. The controller also receives the robot’s own pose as ideal odometry. After the episode ends, the evaluator can read both positions from the trace.

### Keep the motion and observation clocks consistent

The robot moves at 50 motion updates per second. The sensors produce 15 observations per second. At observation $i$, the person is at the position prescribed for $t_i=i/15$. The robot and the recorded gait use the last complete motion tick $k_i=\lfloor50i/15\rfloor$. The controller executes $k_{i+1}-k_i$ ticks before the next observation. This gives intervals of three, three and four ticks, repeated five times a second. The terminal observation generates no further motion.

Use a list of `[time, x, y]` waypoints in seconds and meters to prescribe a different person trajectory. The simulator interpolates linearly from `(distance, 0)` at time zero and holds the last position. Waypoints replace the preset lateral and closing motion. In the following example the person moves left at two seconds, then reverses direction. The depth sensor stops providing measurements for half a second.

```json
{
  "name": "Reversal with missing depth",
  "case": "approach_center",
  "distance": 3.2,
  "waypoints": [[2.0, 3.2, 0.0], [3.0, 3.2, 1.0], [4.0, 3.2, -1.0]],
  "outages": [[2.5, 3.0, "depth"]]
}
```

Place this object in the `scenes` array of an evaluation plan. The two controllers receive the same path, gait, calibration and outages. Once their paths diverge, their images can differ. An outage includes its start and excludes its end. Overlapping `rgb` and `depth` outages have the same effect as `both`.

### Turn a velocity into a pose

Let $(x,y)$ be the robot center, $\psi$ its heading, $v$ its forward speed and $\omega$ its turn rate. The axes point forward and left at zero heading. The [pursuit controller](robodatakit/scenario_control.py) integrates a constant turn over each $\Delta t=0.02$ second tick. With $h=\omega\Delta t/2$ and $\operatorname{sinc}(h)=\sin(h)/h$, the chord length is $d=v\Delta t\operatorname{sinc}(h)$. The next pose is

$$
(x',y',\psi')=(x+d\cos(\psi+h),\ y+d\sin(\psi+h),\ \psi+2h).
$$

At zero turn rate the sinc factor is one, so the robot travels straight. This model describes planar motion. Foot contacts and leg forces do not enter the equations. The [fixed controller](SCENARIO.md) retains its original tick integrator and its initial approach direction for reproducible comparisons. The experiment compares complete controllers, including their turn limits and stopping behavior.

## Replay a measured gait without replaying the route

A recording can contribute the vertical and lateral movement of the camera while the controller remains free to choose a new route. The [sensor module](robodatakit/scenario_sensor.py) reads projected gravity `gx,gy,gz` in the body frame and three neck angles `nj1,nj2,head_joint` in radians. A level body has gravity pointing down. The body roll and pitch are

$$
\phi=\operatorname{atan2}(-g_y,-g_z),\qquad
\theta=\operatorname{atan2}(-g_x,\sqrt{g_y^2+g_z^2}).
$$

The reader unwraps angular jumps across the $-\pi$ to $\pi$ boundary. When `timestamp` is present, it interpolates the five angles onto a 50 Hz grid. Times must increase in seconds without gaps over 100 milliseconds. A file with only the original six columns already follows the 50 Hz clock.

For each angle $a_k$, subtract a centered 25-sample mean to isolate short movements from slow posture changes.

$$
s_k=a_k-\frac{1}{25}\sum_{j=-12}^{12} a_{(k+j)\bmod N}.
$$

This preprocessing uses a complete recording. The periodic boundary matches playback when the clip repeats. During a rollout the simulator uses only the residual at tick $k$, multiplied by `sway`. Set `sway` to zero to isolate the rigid mount. Without a file, a deterministic periodic signal supplies the motion. The trace identifies a supplied signal by a SHA-256 digest of its five resampled channels.

### Reproduce the measured orientation experiment

The [JEPLO dataset](https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset) provides a motion capture sequence from a Unitree Go2 in the EIL Box scene. The [converter](examples/jeplo_motion.py) checks the file digest and selects seconds 55 through 80, excluding the upper endpoint. This interval contains 2,490 measured orientations. The 50 Hz grid contains 1,250 samples.

```bash
mkdir -p lab22-gait
curl -fL 'https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset/resolve/3bc26fd218df48e830af916983a108792bcea45c/gt/EIL_Box.txt' \
  -o lab22-gait/EIL_Box.txt
python examples/jeplo_motion.py lab22-gait/EIL_Box.txt --output lab22-gait/body.csv
robodatakit scenario-eval examples/scenario_plan.json \
  --motion lab22-gait/body.csv --output lab22-gait/comparison
```

Each input quaternion describes the orientation of the laser scanner in the laboratory. The converter rotates the laboratory down vector into the scanner frame and applies the published half turn about the base’s forward axis. It sets all three neck channels to zero. Only the measured body tilt drives this experiment. The route, person, camera mount and policy remain simulated.

## Derive the sensor observations

The robot turns in the plane while its body tilts and its neck moves. Let $B$ rotate the body into the world, $N$ rotate the camera into the body, and $R=BN$. With robot position $p$, neck height $H$ and forward offset $b$, the color camera center is $c=p+HB e_z+bR e_x$. The [projection code](robodatakit/scenario_sensor.py) uses these same axes for observation and replay.

### Color and bearing

The simulator places 17 landmarks on a standing person facing the camera. A landmark $P$ has camera coordinates $(X,Y,Z)=R^\top(P-c)$ along the forward, left and up axes. For $X>0$, divide by forward distance to get $u=-Y/X$ and $v=-Z/X$. Apply radial distortion $D=1+k_1r^2+k_2r^4$ with $r^2=u^2+v^2$. The image coordinates are $(f_xDu+c_x, f_yDv+c_y)$. Discard landmarks outside the 640 × 480 image.

The color detector needs the upper torso landmark and at least two complete pairs among the face, shoulders and hips. For the widest visible pair, let $w$ be its pixel width, $W$ its physical width and $m$ its midpoint. The horizontal angle is $a=\operatorname{atan2}(c_x-m,f_x)$. The estimated range is approximately $f_xW/(w\cos^2 a)+b$. Adding the camera pan to $a$ gives a bearing relative to the robot. A partial skeleton can still appear in the image when the detector rejects the measurement.

### Depth and sensor placement

The 40 × 30 depth grid models a time-of-flight sensor by casting a ray through each pixel center. Its default focal lengths and principal point equal the color values divided by 16. Supply separate `depth_fx`, `depth_fy`, `depth_cx` and `depth_cy` in depth pixels to change that field of view. The depth origin and orientation can also differ from the color camera.

For a ray with origin $o$ and world direction $d$, intersect the vertical plane through the person at $P$ with horizontal normal $n$. The intersection parameter is $t=n^\top(P-o)/(n^\top d)$. Keep forward intersections inside the head, torso or leg silhouette. The simulated reading is radial distance $t\lVert d\rVert$ minus the calibration correction. A foreground return inside the minimum range invalidates the grid. The optional maximum excludes distant returns. The closest valid reading, valid pixel count and covered fraction enter the trace.

```bash
printf '%s\n' '{"depth_fx":30,"depth_fy":30,"depth_left":0.04,"depth_yaw":0.06,"maximum":4.5}' > lab22-rules/mount.json
robodatakit scenario-eval examples/scenario_plan.json \
  --camera lab22-rules/mount.json --output lab22-offset
```

Mount translations (`depth_forward`, `depth_left`, `depth_up`) use meters in the color camera frame. Rotations (`depth_yaw`, `depth_pitch`, `depth_roll`) use radians. Compare **Depth sensor** in the two versions of scene 01 at the same time. A depth return can survive the loss of a complete landmark pair.

## Track motion and recover after a loss

A color detection starts a numbered track. Color supplies both direction and range. A depth return can maintain an existing track by supplying range alone. Three consecutive missing ranges end the track. A later color detection creates a new identifier.

The [pursuit controller](robodatakit/scenario_control.py) needs a moving target estimate that survives a turn of the robot itself. It first converts a fresh range $r$ and bearing $a$ to an estimated position in the world using the robot’s own position $p$ and heading $\psi$.

$$
z=p+r(\cos(\psi+a),\sin(\psi+a)).
$$

An **alpha-beta filter** estimates position $q$ and velocity $u$ from successive measurements. Predict the next position over elapsed time $\delta$, compute the discrepancy $e$ and use it to correct both estimates.

$$
q^-=q+\delta u,\qquad e=z-q^-,\qquad
q\leftarrow q^-+\alpha e,\qquad u\leftarrow u+\beta e/\delta.
$$

The defaults are $\alpha=0.65$ and $\beta=0.16$. The velocity magnitude is capped at 3 m/s. The controller aims 0.12 seconds ahead of the current estimate. It wraps heading error to the shortest turn, multiplies it by four and limits the requested turn rate to 1.2 radians per second. Active turns change rate by at most 8 radians per second squared. A wait command brakes immediately.

During an approach, forward speed falls with the cosine of the heading error and reaches zero for a target behind the robot. Near the goal the allowed travel per observation interval is the remaining measured distance plus five millimeters. A missing bearing stops forward motion immediately. The controller can still turn toward a prediction for up to 0.20 seconds on the same track. A longer gap or a new track clears the motion estimate.

### Read the outage in scene 05

| Time | Available evidence | Consequence |
|---|---|---|
| 1.00–1.40 s | Only depth remains. | Track 1 stays active. Pursuit stops translating until a fresh bearing returns. |
| 3.00 s | Both sensors stop. | The first missing range starts the miss count. |
| 3.13 s | The third consecutive range is missing. | Track 1 ends. The recovery policy requests a wait. |
| 4.00 s | The person is visible again. | Track 2 begins with a fresh estimate. The recorded loss lasts 0.87 seconds. |

If a track stays absent, the rule waits for two seconds from the last tracked observation and then requests `wander`. Pursuit turns in place toward the last approach error, using the configured turn direction for a nearly centered target. An uninterrupted survey follows its original arc. Scene 06 keeps both sensors off until the episode ends. Its loss remains unresolved.

To change the predictor, add a top-level `"pursuit"` object next to `"scenes"` in the plan. Set `"beta": 0` and `"lead_s": 0` to remove velocity prediction while retaining position smoothing. To change one run, supply a file containing just those settings to `scenario --controller pursuit --tuning settings.json`.

## Ask a learned policy to choose the activity

The controller decides how to turn. A **vision-language-action (VLA) model** decides what activity to request from an image, a state vector and a language instruction. The [activity adapter](robodatakit/vla_scenario.py) renders the visible skeleton into an image and preserves its aspect ratio when resizing. The five state values encode track presence, range availability, estimated range, bearing and seconds since the last track. Before the first acquisition, elapsed time is −1. The scores correspond to `wander`, `approach` and `wait` in that order. The largest score selects the activity.

The [training example](examples/scenario_lab.py) collects demonstrations with both instructions at 2.90 and 3.10 meters. It reserves both instructions at 3.00 meters for validation and tests at 3.20 meters. The two instructions therefore never put the same starting pose into different splits. The CPU reference trains 2,060 parameters for 350 updates with seed 17.

```bash
python -m pip install ".[vla,replay]"
OMP_NUM_THREADS=1 python examples/scenario_lab.py lab22
```

Open `lab22/comparison/scene-01.html`. Compare **VLA approach / pursuit** with **VLA survey / pursuit** at frame zero. Both policies receive the same initial image and state. “Find the person and approach.” leads to `approach`. “Continue the survey.” leads to `wander`. Moving forward in time now compares the consequences of different decisions.

For each scene, the [evaluator](robodatakit/scenario_eval.py) runs both controllers with the recovery rule, then both controllers with each instruction. It resets the model’s sampling state for each run. Six scenes therefore produce 36 trajectories. In the [reference run](reference/scenario-lab.json), changing the instruction changes the first action in all six pairs for each controller. The survey spends every reading in `wander`. Survey completion has a different objective, so only the approach runs contribute to the learned arrival comparison.

### Change the policy clock without slowing the controller

For a policy that issues a decision every fifth sensor observation, use a decision stride of five. The controller still receives each observation and can stop translating during a missing bearing.

```bash
robodatakit scenario-eval examples/scenario_plan.json \
  --adapter lab22/mobile --decision-stride 5 --output lab22-slow
```

The trace stores three scores only when the model runs. A held action has `scores: null`. A stride of five corresponds to three policy calls per simulated second with a call at time zero. This experiment changes decision frequency. Measuring inference latency on a particular computer is a [separate experiment](DEPLOYMENT.md).

### Check a pretrained model on one outage

The [model chapter](VLA.md) provides separate OpenVLA and SmolVLA environments and pinned checkpoint instructions. Both backends use the same mobile activity schema. Use an adapter trained on the mobile corpus. A grasp adapter emits gripper commands, which have different units and meanings.

The following short SmolVLA run uses the local base checkpoint from that chapter. In the SmolVLA environment, generate the activities and train a low-rank adaptation (LoRA) of rank four. LoRA updates small matrix factors while keeping the pretrained weights fixed.

```bash
export HF_HUB_OFFLINE=1
robodatakit vla-scenario-demo --output lab22-smol-data
robodatakit vla-train lab22-smol-data --backend smolvla --source lab21/base-smol \
  --steps 8 --rank 4 --alpha 4 --horizon 1 --batch-size 1 --validation-limit 2 \
  --lr 0.0002 --output lab22-smol
robodatakit scenario-eval examples/scenario_outage.json --adapter lab22-smol \
  --source lab21/base-smol --decision-stride 15 --output lab22-smol-test
```

The [outage](examples/scenario_outage.json) lasts from second two to second three. The rule recovers and arrives at 8.40 seconds with either controller. In the [recorded SmolVLA trial](reference/scenario-smolvla.json), the model selects `approach` for both initial requests. It makes 13 calls over 12 seconds per run and fails to reacquire the person in either approach run. The trial exercises the pretrained model interface and exposes a failure after eight updates. Estimating task performance would require independent scenes, training runs and a defined decision budget.

## Score the outcome after execution

A robot can use only its measurements to decide when to stop. The evaluator can inspect the simulated positions after the final command. The two checks answer different questions.

1. **Sensor arrival** requires six consecutive `approach` decisions with a measured range at or below 1.10 meters. Missing measurements and other activities reset the count. The existing `summary.success` field retains this meaning.
2. **Verified arrival** also requires the true planar separation to lie between 1.00 and 1.20 meters at each of those six observations. A sensor arrival outside that band counts as an unverified stop.
3. **Recovery** requires a new track after a loss. A first detection is an acquisition. The recovery rate divides recovered events by all losses, including losses that persist until timeout. A run without a loss has a null recovery rate. The mean delay uses only completed recoveries.
4. **Paired time difference** averages pursuit time minus fixed time only over scenes where both arrive and pass verification. The report counts scenes where only one succeeds and where neither succeeds separately.

The [reference experiment](reference/scenario-lab.json) yields the following results. Each row uses the same six scenes. The final column counts recovered tracks among losses, so a controller that avoids losses can also change the denominator.

| Activity policy | Controller | Verified arrivals | Unverified stops | Recovered tracks |
|---|---|---:|---:|---:|
| Recovery rule | Fixed | 2/6 | 1 | 3/5 |
| Recovery rule | Pursuit | 5/6 | 0 | 1/2 |
| CPU reference, approach request | Fixed | 2/6 | 1 | 3/5 |
| CPU reference, approach request | Pursuit | 5/6 | 0 | 1/2 |

For the recovery rule, both controllers succeed in the left crossing and the temporary outage. Pursuit saves 3.27 seconds in the crossing but takes 0.40 seconds longer during the outage. The mean difference across these two matched arrivals is −1.43 seconds. Pursuit alone succeeds in three more scenes. Neither controller recovers from the permanent outage.

The [measured body motion run](reference/scenario-gait.json) changes only the gait signal for the recovery rule. Fixed steering still succeeds twice. Pursuit succeeds four times. In the small displacement scene, pursuit stops at 0.97 meters and fails the independent distance check. This is why the report retains individual distances alongside the counts. These six designed scenarios describe specific failure modes in a geometric simulator.

## Inspect a saved decision without the model

Each evaluation directory contains `report.json`, one HTML comparison per scene and one JSON trace per run. The report records the scene parameters, camera calibration, pursuit gains, motion digest and any policy version. Each trace records the pose, sensor availability, track, decision and control for each interval. The [viewer](robodatakit/scenario_report.py) regenerates the images and depth grid from those values. It checks depth counts and the closest return before packing the grid to millimeter resolution for display.

```bash
robodatakit scenario-report lab22/comparison/scene-05-rule-*.json \
  --output lab22/outage.html
robodatakit scenario-replay lab22/comparison/scene-01-rule-pursuit.json \
  --overview --output lab22/pursuit.mp4
```

The [replay module](robodatakit/scenario_replay.py) also exposes `render_views(trace)` and `render_depth(trace)` for analysis before compression. An unavailable depth pixel is represented by `NaN`. Older traces still support camera replay. The viewer labels missing control fields and unavailable historical depth grids.

Run `python -m unittest discover -s tests -p 'test_scenario*.py'` and `python -m unittest tests.test_jeplo_motion` to check the clocks, geometry, filters, outages, reconstruction and independent scoring. The next question concerns a surprising outcome of recovery. When can a brief loss bring the robot closer to the intended stopping distance? [Failure analysis](FAILURES.md) tests this question by changing the timing of three missing observations.

[Guide](GUIDE.md) · [Command reference](docs/README.md) · [Examples](examples/README.md)
