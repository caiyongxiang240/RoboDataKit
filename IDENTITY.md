# RoboDataKit v2.7 · Does the robot still follow the intended person?

The robot stops 1.09 meters from a person. Its controller has just received six consecutive readings within the stopping threshold. The intended person stands **2.11 meters away**.

The first wrong decision comes much earlier. At 0.87 seconds, the second person moves closer to the robot. A policy that follows the nearest person changes its choice immediately. Both people are still visible. The screen that hides the intended person enters the scene more than a second later.

The [v2.6 experiment](PERCEPTION.md) asks whether the robot can locate a person accurately. With two people in view, we also need to know which observations belong together and which person the robot should follow. We can answer the first question on recorded video. Answering the second requires a separate run for each policy, because steering changes what the camera sees next.

![At 3.80 seconds the nearest-person rule follows the distractor, motion alone searches, and the appearance rule follows the intended person.](docs/identity.png)

## Inspect the first wrong decision

From a checkout, generate the simulated scenes and open `lab27/report.html` in a browser. The report works offline. The [camera experiment](#repeat-the-camera-comparison) below uses separate inputs.

```bash
python -m pip install '.[convert]'
robodatakit identity-study --output lab27
robodatakit identity-verify lab27/runs/brief-left-distinct-32ms-appearance.json.gz
```

Choose **First wrong approach** in the initial scene. The orange shirt is closer, while the blue shirt matches the requested image. Choose **Occlusion** to advance to the screen at 2.00 seconds. At 3.80 seconds the three views differ because each robot has executed its own commands.

A number such as `T1` identifies a **track**, a sequence of detections that the tracker believes belong to one person. A track number lasts only within a run. A person can acquire a new number after a gap. Conversely, the same number can move to another person. The evaluator uses independent person labels to tell those cases apart.

## From a camera image to several tracks

The [camera reader](robodatakit/identity_camera.py) calls the [SSDLite person detector](robodatakit/perception_camera.py) once per image. It retains every person box that reaches the v2.6 score threshold of 0.2. Two trackers receive those same boxes in the same order. One estimates motion. The other also compares the colors in each box.

The detector needs a red, green and blue (RGB) image. Each tracker receives only box coordinates, scores and descriptors computed from that image. The [camera experiment](examples/identity_lab.py) opens the identity annotations after both trackers finish.

```python
from robodatakit.identity_camera import track_sequence

def track_clip(detector, images, hz):
    for frame, choices in enumerate(
        track_sequence(detector, images, hz=hz, score_threshold=0.2)
    ):
        yield frame, choices["motion"], choices["appearance"]
```

This interface also accepts another detector. Its input is one `uint8` RGB array. Its output is a list of dictionaries with `box` in left, top, right, bottom order and `score` between zero and one. An empty list advances the clock through a missed frame.

### Predict where each person should appear

For a track last seen $\Delta t$ seconds ago, let $c$ denote its box center and $v$ its estimated velocity in pixels per second. The [tracker](robodatakit/identity_tracker.py) translates the previous box to the predicted center. It limits extrapolation to 0.75 seconds because either the camera or the person can turn.

$$
\hat c = c + v\min(\Delta t, 0.75).
$$

After a match at center $c'$, the tracker updates velocity with $v' = 0.875v + 0.125(c'-c)/\Delta t$. A single jittery measurement therefore contributes one eighth of the next velocity estimate.

To compare the predicted box with a detection, divide the horizontal center error by the larger box width and the vertical error by the larger height. Call the length of this normalized displacement $d$. Reject the pair if the heights differ by a factor greater than two or if $d$ exceeds $g=0.6+2\Delta t$. Among plausible pairs, the motion cost rewards overlap and proximity. Intersection over union (IoU) measures the overlap area divided by the combined area.

$$
C_{\mathrm{motion}}=\tfrac12\left(1-\mathrm{IoU}+d/g\right).
$$

### Add an appearance cue

Two people can exchange image positions during a crossing. Clothing can help distinguish two otherwise similar assignments. The tracker removes approximately 15% from each side of a crop, splits it into upper and lower regions and groups each color channel into eight bins. Each region contributes 512 counts to one 1,024-element histogram. Dividing by the pixel count gives a distribution with unit mass.

For two histograms $p$ and $q$, total variation measures how much of their color mass differs. The tracker stores the last eight accepted descriptors per track. It compares a candidate with each stored descriptor and takes the smallest distance $D$.

$$
D=\min_{q\,\in\,\mathrm{history}}\tfrac12\sum_k |p_k-q_k|,\qquad
C_{\mathrm{appearance}}=0.2 C_{\mathrm{motion}}+0.8D.
$$

A distance above 0.60 rules out a match. After 0.50 seconds without a match the limit tightens to 0.40. Both methods also require a returning track’s best candidate to beat the next candidate, the best competing track and the unmatched option by at least 0.05. A track expires after three seconds without a match.

We compared 48 parameter combinations on TUD-Campus before evaluating TUD-Stadtmitte. The grid varied the velocity update weight (0.125, 0.25, 0.5), prediction limit (0.2, 0.75 s), gap threshold (0.2, 0.5 s) and appearance weight (0.2, 0.4, 0.6, 0.8). The equations above use the frozen settings.

### Assign the entire frame together

Suppose the costs for two tracks and two detections are as follows.

| Track | Left box | Right box |
|---|---:|---:|
| T1 | 0.10 | 0.20 |
| T2 | 0.11 | 0.90 |

Choosing the best box for T1 first leaves T2 with a cost of 0.90. Assigning the right box to T1 and the left box to T2 reduces the total from 1.00 to 0.31.

[`_assign`](robodatakit/identity_tracker.py) implements the rectangular Hungarian algorithm. Rows represent active or recently missing tracks. Columns represent detections. Each row also has a private column of cost 1 for remaining unmatched. The algorithm adds one row at a time and can revise earlier assignments along a path to a free column. Each detection goes to at most one track. Unclaimed detections start new tracks, and missing tracks remain in memory without generating visible boxes.

## Did the track stay with the same person?

The [evaluator](robodatakit/identity_camera.py) reuses the [v2.6 box matcher](robodatakit/perception_metrics.py). It processes predictions in descending score order and requires IoU of at least 0.5 with an unmatched annotation. Track numbers play no role in this pairing. The evaluator then groups matches by recording and annotated person.

A **switch** occurs when that person’s next matched box carries a different track number. The report separates adjacent-frame switches from changes across a gap. A **fragmentation** requires at least one missed frame between two matches while the person remains annotated. An annotation break gives insufficient evidence for this second count.

For a return within three seconds of the last match, we check two conditions. The original track number must return, and that number must have stayed clear of other annotated people during the gap. On TUD-Stadtmitte, person 4 receives the same number at frames 78 and 81. Another person used the number in between. Both trackers fail that return.

| Recording | Association | Adjacent switches | Switches across gaps | Total switches | Correct returns |
|---|---|---:|---:|---:|---:|
| TUD-Campus, calibration | Motion | 8 | 8 | 16 | 4/15 |
| TUD-Campus, calibration | Motion and appearance | 7 | 7 | 14 | 4/15 |
| TUD-Stadtmitte, held out | Motion | 20 | 10 | 30 | 4/15 |
| TUD-Stadtmitte, held out | Motion and appearance | 22 | 9 | 31 | 5/15 |

The [held-out recording](reference/camera-tracking.json) contains 179 frames and ten annotated people. Both methods start from 918 matched boxes, 75 extra detections and 238 misses. Across 908 transitions between matches, appearance adds two adjacent switches and prevents one switch across a gap. Both trackers recover the original track across the same four gaps. Appearance recovers one additional track, for person 9 between frames 86 and 96. The remaining ten gaps defeat both methods.

### Repeat the camera comparison

Follow the [v2.6 input instructions](PERCEPTION.md#repeat-the-camera-measurements) for the [MOT15 recordings](https://motchallenge.net/data/MOT15/), box annotations and local detector weights. The experiment checks the input digests and detection counts against the saved v2.6 results. Add `--include-events` to inspect individual gaps.

```bash
python -m pip install '.[vision]'
python examples/identity_lab.py lab26-camera --weights lab26-camera/ssdlite.pth \
  --include-events --output lab27-camera.json
```

For a separate constant-rate recording, specify the original frame rate. In `labels.json` provide one list per frame, including empty lists. Give each person a stable integer `id` and a `box`. Omit `--labels` to save predictions alone.

```bash
robodatakit identity-track clip.mp4 --weights lab26-camera/ssdlite.pth \
  --method appearance --labels labels.json --hz 25 --output tracks.json
robodatakit identity-score tracks.json --hz 25 --output scores.json
```

The scoring command also accepts an annotated [v2.6 frame array](PERCEPTION.md#substitute-a-detector-or-a-recording) with a positive integer `track_id` for each prediction. Each track number can appear once per frame. The `switches` and `returns` arrays preserve the original frame numbers for review.

## From a track to an action

A tracker can keep both people in view while a robot follows the wrong one. To test the choice, the [simulator](robodatakit/identity_scene.py) places two people in front of a mobile robot. An instruction selects the left or right person in the first image. The [follower](robodatakit/identity_policy.py) receives that person’s box once. It never receives a persistent person label.

At each exposure the simulator projects upright figures into a 160 × 120 image from the robot’s current pose. Nearer figures cover more distant ones. A matching range image gives the radial distance in millimeters at each foreground pixel. The simulator also retains a separate image of person labels for scoring.

These rendered figures support a simple detector. It finds saturated shirt pixels, groups them by 5 cm range bands and splits each band at empty columns. It rejects narrow fragments, takes the median range of the remaining pixels and converts the box center to a bearing using the focal length of 110 pixels. This detector supplies upper-body boxes in simulation. The neural detector supplies full person boxes in the camera experiment. Both paths use the same association code.

```python
from robodatakit.identity_policy import Follower
from robodatakit.identity_scene import Crossing, detect_people, render

scene = Crossing("brief", side=1, uniform=False)
rgb, depth, _ = render(scene, (0.0, 0.0, 0.0), 0.0)
boxes = detect_people(rgb, depth)
follower = Follower("appearance")
selection, numbered = follower.step(0.0, boxes, reference_box=boxes[0]["box"])
assert selection.action == "approach"
```

The first reference must overlap exactly one detection by at least 0.5 IoU. All three selectors begin with that detection.

| Selector | Choice on later frames |
|---|---|
| Nearest person | Take the visible detection with the smallest range. |
| Motion | Follow the original number assigned by the motion tracker. Search when that number disappears. |
| Appearance | Use the appearance tracker and compare candidates with the original reference. Accept a distance of at most 0.35 and a lead of at least 0.08 over the runner-up. A unique match can restore the target under a new number. |

The reference stays fixed. If another initial detection is within 0.43 of that reference, the clothing cue is ambiguous. In that case the appearance selector follows its existing track and disables reassignment by clothing alone. In the open crossing with distinct shirts, the selected number changes from T1 to T3 after a gap. Both numbers refer to the intended person. The policy makes zero changes of person.

### Preserve the control interface

[`Selection.action`](robodatakit/identity_policy.py) maps the new states to the three activities that the [pursuit controller](robodatakit/scenario_control.py) already understands. The controller receives the selected track number, range and bearing. The remaining boxes stay outside the steering loop.

| State | Transition | Activity |
|---|---|---|
| Start | The first box establishes the target. | `approach` |
| Follow | The selector supplies a current detection. | `approach` |
| Lost | No selection is available within 0.4 seconds of the previous one. | `wait` |
| Search | The gap lasts longer than 0.4 seconds. The robot turns in place. | `wander` |
| Stop | Six consecutive near readings confirm the same track. | End the run and verify the stop. |
| Timeout | The 15-second observation budget expires. | End the run and retain unresolved losses. |

Each run starts from the same pose and uses a 15 Hz camera, 50 Hz motion integration and the same pursuit settings. The [replay loop](robodatakit/identity_replay.py) advances the previous command during inference. It applies the new command after either zero delay or 32 ms, the [v2.6 calibration value](PERCEPTION.md#repeat-the-camera-measurements). Each new view comes from the resulting pose. The study accepts delays from 0 through 66 ms so that each command arrives before the next exposure.

### Check identity independently of steering

Once the controller accepts a command, the evaluator looks up the majority person label in the selected box at exposure. It measures the distance to the intended person at command application. A **verified arrival** requires the intended person and a true distance of 1.10 ± 0.10 m at all six confirmations. A stop that includes a distractor counts as a **wrong-person stop**. A remaining stop that fails physical verification counts as a false stop.

A **false approach** is a run with at least one approach command for the distractor. A **person switch** occurs when consecutive identified selections refer to different people, including across an interval without a selection. A **target loss** begins when a correct selection becomes missing or incorrect. The recovery clock starts at that application. A correct selection within three seconds, including the boundary, counts as a timely recovery. A run with no losses contributes zero events and has a `null` recovery rate.

## Compare 144 approaches

The [study](robodatakit/identity_study.py) crosses six scenes with two initial sides, two clothing conditions and two delays. Each selector faces all 48 conditions. The people wear distinct shirts or matching shirts. The two initial sides mirror the paths and exchange the shirt colors. These are controlled variations of a small scene set.

| Scene | What changes | Nearest verified | Motion verified | Appearance verified |
|---|---|---:|---:|---:|
| Separated | Both people remain stationary and visible. | 8/8 | 8/8 | 8/8 |
| Separated with screen | A partition hides the intended person between 2.0 and 2.8 s. | 8/8 | 8/8 | 8/8 |
| Open crossing | The nearer person can briefly cover the other. | 0/8 | 0/8 | 4/8 |
| Brief occlusion | A screen covers the far path between 2.0 and 2.8 s. | 0/8 | 0/8 | 4/8 |
| Extended occlusion | The screen remains until 4.4 s. | 0/8 | 8/8 | 4/8 |
| Departure | The intended person leaves at 2.0 s. | 0/8 | 0/8 | 0/8 |

Departure calls for restraint. The motion and appearance selectors time out without approaching the distractor in all eight departure trials each. The nearest-person rule stops at the distractor in all eight. Among the 40 trials where the target remains or returns, the selectors achieve **16, 24 and 28 verified arrivals**, respectively.

The [pooled results](reference/identity-study.json) below include departures. The final column averages the time spent following the intended person within the distance band. Each qualifying application contributes the interval to the next application. The final stop adds no artificial dwell time.

| Selector | Wrong-person stops | Runs with a false approach | Person switches | Recoveries within 3 s | Mean time in band |
|---|---:|---:|---:|---:|---:|
| Nearest person | 32 | 40 | 48 | 8/40 | 0.217 s |
| Motion | 0 | 0 | 0 | 16/40 | 0.317 s |
| Appearance | 0 | 0 | 0 | 20/40 | 0.372 s |

Three comparisons explain why the totals differ.

**A successful stop can conceal an incorrect approach.** In the separated scene with a screen, the nearest-person rule switches to the distractor at frame 30, issues 12 incorrect commands and switches back at frame 42. It eventually stops at the intended person. Removing the screen leaves the two paths unchanged and eliminates both switches.

**A longer interruption can change the assignment.** In the brief crossing, the two people still overlap as the screen clears. In the extended crossing they reappear farther apart. The motion tracker can reconnect the original track in all eight extended trials. With distinct shirts the appearance selector verifies 20 of 24 approaches across all scenes. With matching shirts it verifies 8 of 24. Motion verifies 12 of 24 in each group. The color cue helps when it distinguishes the people and can cost correct returns when it does not.

**The clocks affect the path even when the final count stays fixed.** At each delay the three selectors verify 8, 12 and 14 of 24 approaches. To see an earlier difference, compare the poses at command application in two paired traces. The final counts describe these two inference budgets and this controller.

## Audit an individual result

`lab27/report.json` indexes every run by scene, initial side, clothing, delay and method. The viewer shows the 12 left-starting conditions at the largest requested delay. The compressed traces preserve every condition, including the mirror images. Each frame records the input digest, numbered boxes, selection, command, capture and application poses, and independent scoring fields.

```python
import gzip
import json
from pathlib import Path

root = Path("lab27/runs")
path = root / "partition-left-distinct-32ms-nearest.json.gz"
with gzip.open(path, "rt") as stream:
    run = json.load(stream)

assert run["outcome"] == "verified"
assert [entry["frame"] for entry in run["switches"]] == [30, 42]
assert run["summary"]["wrong_commands"] == 12
```

[`identity-verify`](robodatakit/identity_study.py) reconstructs the scene from the recorded settings, runs the selector again and compares every frame. It checks IDs, actions, input digests and event boundaries exactly and allows numerical roundoff in physical measurements. A verified replay establishes reproducibility even if the recorded robot followed the wrong person.

Once the selector has found the intended person, the robot must decide whether to wait or search during the next interruption. The [policy memory study](MEMORY.md) holds the selector fixed and follows that choice through two steering controllers.

[Visual perception](PERCEPTION.md) · [Sensor timing](LATENCY.md) · [Guide](GUIDE.md) · [Commands](docs/README.md)
