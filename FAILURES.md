# RoboDataKit v2.3 · Why did the robot stop too far away?

A person stands 3.20 meters ahead of a robot and then moves 0.70 meters to the left. The robot loses three observations during the crossing. When the losses occur on nonconsecutive frames, it stops 1.386 meters from the person. When they occur in a single burst, it stops 1.060 meters away. Only the second stop meets the target of 1.10 ± 0.10 meters.

Both runs use the same policy and steering controller. Did the robot benefit from pausing, from starting a new track, or from turning when the person returned to view? We can test each explanation by reproducing the crossing and changing one part of the response at a time.

## Watch the crossing

From the repository root, install the base package and run the [single crossing](examples/failure_smoke.json). Choose a new directory for each study.

```bash
python -m pip install .
robodatakit failure-study examples/failure_smoke.json --output lab23-small
```

Open `lab23-small/report.html`. Under **Inspect a pair**, keep **Fixed · burst → spaced** and select **Open synchronized replay**. The two views open at frame 78, the first difference in motion commands. Step forward to frame 82. Robot A waits while robot B continues to approach. At frame 83, both choose to approach, yet only A turns.

The [closed-loop simulator](CLOSED_LOOP.md) separates three decisions. The **tracker** decides whether measurements still belong to an active track. The **policy** chooses an activity such as waiting or approaching. The **controller** turns that activity into forward speed and yaw rate, the rate at which the robot turns. Each movement changes the next camera view.

The robot declares an arrival after six consecutive approach decisions with estimated range at or below 1.10 meters. The [evaluator](robodatakit/scenario_eval.py) then checks the actual horizontal distance at all six observations. A **verified arrival** requires all six distances to lie between 1.00 and 1.20 meters. An **unverified stop** passes the sensor test and fails the distance test. A timeout contributes to neither count.

## Reconstruct the run

A saved video shows what happened. A deterministic replay tests whether the recorded inputs produce the same measurements, commands and motion. Start with the burst trace from the small study.

```bash
T=lab23-small/traces
robodatakit scenario-verify "$T/s01-f81-fixed-burst.json"
robodatakit scenario-verify "$T/s01-f81-fixed-burst.json" --policy recover
```

Both commands check 127 frames. The first supplies the recorded actions to a fresh world. This checks the consequences of each action, including actions recorded from a learned policy. The second also recomputes every decision with `recover`, the rule that pauses after a loss and then resumes the search. Use `--policy survey` for the rule that continues searching. A replay of recorded actions cannot establish which model produced them or reproduce its scores.

The [verifier](robodatakit/scenario_diagnostics.py) rebuilds the scene, camera, controller, tuning, tracking threshold and heading behavior. If the trace uses measured body motion, pass the original file with `--motion gait.csv`. The verifier checks the digest of the motion samples before stepping the world. The study here uses the simulator’s periodic body motion.

The camera samples at 15 hertz. The robot integrates motion at 50 hertz. For zero-based observation `i`, the simulator computes the time and motion tick directly from the index.

```python
time_s = i / 15
tick = i * 50 // 15
next_tick = (i + 1) * 50 // 15
steps = next_tick - tick
```

The simulator records the pose **before** applying the command. It advances three or four motion ticks between observations and takes no further steps on the terminal frame. A command difference at frame 83 can therefore change the pose recorded at frame 84.

The verifier checks each generated field, the terminal frame and the final summary. It allows absolute and relative floating-point tolerances of `1e-9`. A mismatch identifies the first offending field, such as `frame 84.depth`. New traces carry the format `robodatakit.scenario/2`. The verifier also accepts v2.2 traces with the original defaults and checks the fields available in that format.

## Change the measurements

The full [experiment plan](examples/failure_plan.json) specifies the center of an outage in camera frames. For a center `c`, a **burst** removes `c − 1, c, c + 1`. A **spaced outage** removes `c − 3, c, c + 3`. At `c = 81`, both schedules remove three observations around 5.40 seconds.

The [outage scheduler](robodatakit/scenario_faults.py) converts consecutive frame indices into a time interval that includes the start and excludes the end. Frames 80 through 82 occupy `[80/15, 83/15)`. It returns a new scenario and preserves existing outages. The following example keeps the person’s path fixed and changes only the timing of the missing measurements.

```python
from robodatakit.scenario import Scenario, run_scenario
from robodatakit.scenario_diagnostics import first_differences, verify_trace
from robodatakit.scenario_faults import inject_outages

scene = Scenario("approach_side", distance=3.2, lateral=0.7)
burst = inject_outages(scene, [80, 81, 82], sensor="both")
spaced = inject_outages(scene, [78, 81, 84], sensor="both")
original = run_scenario(burst)
reference = run_scenario(spaced)
for trace in (original, reference):
    verify_trace(trace, policy="recover")
print(first_differences(original, reference)["policy"])
```

In [`World._capture`](robodatakit/scenario.py), a color outage removes the projected landmarks from the camera image. A depth outage removes the range returns. The detector receives only the resulting sensor sample and camera calibration. The policy sees the tracker’s observation. The person’s true position remains available to the evaluator. The study checks the actual mask on each channel and rejects a schedule that extends beyond a run’s final observation.

To isolate the channels, supply `rgb` for the color camera or `depth` for the depth sensor. The same controls work on an individual scenario.

```bash
printf '%s\n' '{"distance": 3.2, "lateral": 0.7}' > lab23-small/crossing.json
robodatakit scenario approach_side --parameters lab23-small/crossing.json \
  --sensor rgb --mask-frames 80 81 82 --output lab23-small/color.json
robodatakit scenario approach_side --parameters lab23-small/crossing.json \
  --sensor depth --mask-frames 80 81 82 --output lab23-small/depth.json
robodatakit scenario-diff lab23-small/color.json lab23-small/depth.json
```

Only a color detection can start a new track. A depth measurement can sustain an existing track. The joint outage in the original experiment removes both sources of evidence.

## Locate the first change

Compare the two schedules from the small study. The command first verifies each trace with its recorded actions. It then compares the runs at each common camera instant.

```bash
robodatakit scenario-diff "$T/s01-f81-fixed-burst.json" "$T/s01-f81-fixed-spaced.json"
```

| Frame | Time | First change in this crossing |
|---:|---:|---|
| 78 | 5.20 s | The spaced outage masks both sensors. Its range disappears and forward speed falls to zero. Both policies still choose `approach`. |
| 79 | 5.27 s | The recorded positions differ after the previous commands take effect. |
| 82 | 5.47 s | The third consecutive miss ends the burst run’s track. Its policy chooses `wait` while the spaced run still chooses `approach`. |
| 83 | 5.53 s | The burst run acquires track 2 and sets its heading to 0.239 radians. The spaced run retains track 1 and its original heading of zero. |
| 110 | 7.33 s | Only the burst run has another frame. The spaced run stopped at frame 109. |

[`first_differences`](robodatakit/scenario_diagnostics.py) returns the earliest changed field, frame, time and two values separately for sensor masks, perception, tracking, policy, control, pose and termination. It compares decision scores when both traces record that channel. A null result means the compared fields agree over the shared interval. The first unpaired frame marks a difference in duration. The comparison never extends the shorter run with repeated poses.

The timing matters. Here the speed changes four frames **before** the policy decisions diverge. A list of differences alone cannot tell us which change explains the stop. To test the effect of a decision, we need to hold the sensor schedule fixed.

## Test three explanations

A **counterfactual** asks how the same crossing would have ended under one specific change. An **ablation** removes or alters one mechanism to test its contribution. In each test below, A uses the original burst. B starts from the same initial state, receives the same scheduled outage and computes each subsequent observation from its own pose.

### Did the pause matter?

In **Actions · live → frozen**, B takes only the activity labels from the spaced run through frame 82. It keeps the burst measurements, tracker and controller. From frame 83 onward, `recover` uses B’s own history. The [runner](robodatakit/failure_study.py) records the source run and the last overridden frame and rejects a source that ends too early.

```python
from robodatakit.scenario import recover

tape = [row["action"] for row in reference["frames"][:83]]

def decide(observation, history):
    if len(history) < len(tape):
        return tape[len(history)]
    return recover(observation, history, hold=scene.hold)

changed = run_scenario(burst, decide)
diff = first_differences(original, changed)
assert diff["policy"]["frame"] == 82
assert diff["control"] is None and diff["pose"] is None
```

At frame 82 the replacement activity is `approach`. The controller has no active track or measured range, so both activities produce zero motion. Both runs turn at frame 83 and finish 1.060 meters from the person.

### Did the track need to expire?

Choose **Miss limit · 3 → 4**. Increasing `miss_limit` to four keeps track 1 through the third miss. The robot resumes its original course and stops 1.391 meters away. This change affects both the activity at frame 82 and the heading at frame 83. To isolate steering, let the track expire again and change only what the controller remembers.

### Did the new heading matter?

Choose **Heading · refresh → hold** and open the synchronized replay. Both runs lose track 1, wait, and acquire track 2. The default fixed controller chooses a heading at the start of each approach. Setting `refresh_heading=False` retains the previous heading during the loss and uses it again when the target returns.

![Two runs agree through frame 82. At frame 83 the first robot turns in place while the second moves forward at 0.30 meters per second.](docs/failure-analysis.png)

```python
from robodatakit.scenario_eval import score_trace

tolerant = run_scenario(burst, miss_limit=4)
retained = run_scenario(burst, refresh_heading=False)
assert original["frames"][:83] == retained["frames"][:83]
for trace in (original, tolerant, retained):
    result = score_trace(trace)
    print(result["losses"], result["verified_arrival"], round(result["final_distance_m"], 3))
```

| Response to the same burst | Track losses | Final distance | Verified |
|---|---:|---:|---|
| Refresh the heading after recovery | 1 | 1.060 m | Yes |
| End a track after four misses | 0 | 1.391 m | No |
| Retain the previous heading after recovery | 1 | 1.391 m | No |

At frame 83 the first robot turns at 1.20 radians per second while the other two advance at 0.30 meters per second. By frame 84 the poses differ, so the depth readings differ too. The steering intervention moves the final stop by 0.331 meters even though the two policies agree throughout their shared interval. The same settings are available through `scenario --miss-limit 4` and `scenario --retain-heading`.

## Repeat the full study

The [plan](examples/failure_plan.json) crosses three starting distances with six signed lateral displacements. Each of the resulting 18 paths runs under fixed steering and [dynamic pursuit](robodatakit/scenario_control.py), which updates the turn as the estimated target moves. Each controller runs once without an outage and twice at each of three center times, 4.60, 5.00 and 5.40 seconds. This yields 18 × 2 × 7 = **252 baseline runs**. The three interventions on each of the 54 fixed bursts add **162 runs**.

```bash
robodatakit failure-study examples/failure_plan.json --output lab23
cmp reference/outage-results.csv lab23/outage-results.csv
cmp reference/failure-study.json lab23/summary.json
```

The first comparison checks every row of the [original experiment](reference/outage-results.csv). The second checks the [matched outcomes and changes at each stage](reference/failure-study.json). All 414 runs pass replay verification. The 360 live runs recompute the policy. The 54 runs with an overridden prefix replay their recorded actions.

| Controller | Outage | Runs | Runs with a loss | Unverified stops | Verified arrivals |
|---|---|---:|---:|---:|---:|
| Fixed | None | 18 | 12 | 6 | 6 |
| Fixed | Burst | 54 | 54 | 16 | 23 |
| Fixed | Spaced | 54 | 36 | 18 | 18 |
| Pursuit | None | 18 | 0 | 0 | 18 |
| Pursuit | Burst | 54 | 54 | 0 | 54 |
| Pursuit | Spaced | 54 | 0 | 0 | 54 |

A person can leave the field of view even with healthy sensors. Conversely, every pursuit run with a burst loses the track and still reaches the target distance. Count losses and verified arrivals separately.

Pairing the same path and center time reveals what the totals hide. With fixed steering, seven pairs favor a burst and two favor a spaced outage. All nine disagreements occur at 5.40 seconds. The net advantage of five verified arrivals therefore depends on the timing of the crossing.

| Change from A to B | Pairs | Both verified | A only | B only | Neither |
|---|---:|---:|---:|---:|---:|
| Fixed steering, burst to spaced | 54 | 16 | 7 | 2 | 29 |
| Pursuit, burst to spaced | 54 | 54 | 0 | 0 | 0 |
| Refresh to retain heading | 54 | 0 | 23 | 0 | 31 |
| Three to four misses | 54 | 16 | 7 | 2 | 29 |
| Live to overridden activities | 54 | 23 | 0 | 0 | 31 |
| Fixed steering to pursuit across all schedules | 126 | 47 | 0 | 79 | 0 |

The activity intervention changes the policy output in 54 pairs and the motion in zero. Retaining the old heading removes all 23 verified arrivals under fixed steering with a burst. The useful behavior in these crossings is the opportunity to steer toward the moving person. Pursuit can make that correction while the track remains active.

These counts describe a deterministic grid of related simulated paths. The 396 comparisons reuse runs. They measure the response of these controllers to specified conditions and do not estimate a failure rate for a deployed robot.

## Inspect another case

Open `lab23/report.html` and filter by **Only B verified** to find cases where a change helps. For pairs marked **Replay**, the [report](robodatakit/failure_report.py) opens `replay.html` at the first changed motion command. If motion agrees, it uses the first changed decision or sensor mask. In the full plan the selected crossing is `s08`. The small plan numbers the same crossing `s01`.

The `focus` entry selects a starting distance, signed displacement and center frame. Change it to another point in the grid to generate its nine traces. The `sensor` entry accepts `rgb`, `depth` or `both`. To retain every trajectory, add `--save-traces` and choose a fresh output directory. The study publishes the directory after all mask checks, replay checks and report generation succeed.

`report.json` stores the plan, each run’s settings and outcomes, and the first differences for every matched pair. The CSV preserves the original baseline columns. `summary.json` separates the three interventions and counts the pairs that differ at each stage. Run the regression tests with `python -m unittest discover -s tests -p 'test_scenario*.py'` and `python -m unittest discover -s tests -p 'test_failure*.py'`.

The tracker saw the third miss because the policy had time to process every observation. [Sensor timing](LATENCY.md) revisits the crossing with a busy policy worker and a delayed command channel. Which one changes the number of misses the tracker sees?

[Guide](GUIDE.md) · [Command reference](docs/README.md) · [Examples](examples/README.md) · [Recorded results](reference/README.md)
