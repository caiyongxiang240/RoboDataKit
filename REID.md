# RoboDataKit v3.5 · Identity uncertainty and target re-identification

A robot follows a person who disappears behind a screen. A moment later someone in a similar shirt appears where the robot expects that person to be. Should the robot move closer, wait, or turn for another look?

The [previous experiment](ACTIVE.md) used recent motion to decide where to look. That choice helped the robot find a person near the edge of the image. This study asks a second question. What evidence justifies following the person who comes into view? We call the process of matching a new sighting to the original person **target re-identification**.

In 44 simulated returns, turning for another view raised **clean arrivals** from **12 to 24**. A clean arrival means the robot reached the intended person without approaching anyone else. All twelve gains occurred near the edge of the image. The robot still declined many useful sightings. Across returns and departures it accepted a match in **19.5%** of frames with detections after the screen closed, below the study's 20% coverage requirement.

![The replay shows two people, the evidence supporting each match, the active command and the confidence history as the screen clears.](docs/reid.png)

## Watch one identity decision

Run the [study](examples/reid.json) from the repository root with a new output directory. The simulation runs on a CPU. The second command repeats every episode and compares the results with the [published measurements](reference/reid.json).

```bash
python -m pip install '.[benchmark]'
robodatakit reid-study examples/reid.json --output lab35 --workers 3
robodatakit reid-verify lab35 --reference reference/reid.json --workers 3
```

Open `lab35/report.html` in a browser. Select **Crossing · Similar shirts · Return** and **Observe**. Clear **Show scoring labels** to see the evidence available to the robot. Select **Screen clears**, then advance one frame at a time.

| Frame | Time | Evidence and response |
| ---: | ---: | --- |
| 0 | 0.00 s | A reference box identifies the person to follow. The robot saves the appearance of that box. |
| 30 | 2.00 s | The screen hides the person. A second person remains visible. The robot declines that match and waits. |
| 45 | 3.00 s | The predicted position lies to the right. The robot turns in place. |
| 66 | 4.40 s | The screen clears. A new track, number 3, receives a score of 0.9415. The robot needs two more observations of the same track. |
| 68 | 4.53 s | Three consecutive images support the match. The current turn continues until the next policy call. |
| 75 | 5.00 s | The policy receives the confirmed match and requests an approach. |

Now choose **Edge · Identical shirts · Return**. At frame 66 the camera still sees only the other person. The turn brings the target into view, the selector accepts the match at frame 71 and the approach begins at frame 75. Switch to **Abstain**. With the same matching rule and a stationary camera during uncertainty, the target remains out of view.

The following examples run in sequence after the study. Each row in `episodes.json` identifies one compressed trajectory. Select a row by its experimental conditions so the example also explains which variables the comparison holds fixed.

```python
import gzip
import json
from pathlib import Path

root = Path("lab35")


def read(name):
    return json.loads((root / name).read_bytes())


rows = read("episodes.json")
row = next(
    r for r in rows
    if r["case"]["session"] == "foyer-a"
    and r["case"]["geometry"] == "crossing"
    and r["case"]["appearance"] == "similar"
    and r["future"] == "return"
    and r["policy"] == "History"
    and r["arm"] == "Observe"
    and r["threshold"] == 0.70
)
path = root / "traces" / f"{row['index']:05d}.json.gz"
with gzip.open(path, "rt", encoding="utf-8") as stream:
    trace = json.load(stream)
for i in (66, 67, 68, 75):
    frame = trace["frames"][i]
    best = frame["candidates"][frame["best"]]
    print(i, best["track"], round(best["confidence"], 4), frame["state"], frame["action"])
```

## Separate a track from an identity

A **track** links nearby detections across images. A person who disappears for several seconds can receive a new track number. Conversely, a track can continue on the wrong person during a crossing. The [selector](robodatakit/reid_selector.py) therefore keeps two forms of memory.

1. The [tracker](robodatakit/identity_tracker.py) assigns detections to recent tracks by minimizing motion costs with a one-to-one assignment. An anonymous track expires after a gap longer than 0.20 seconds. Even a rejected candidate can maintain an anonymous track.
2. The selector keeps the original appearance and the last nine accepted positions of the target. Rejected sightings leave this history intact. A newly confirmed track starts a fresh motion history and retains the original appearance.

At enrollment, the [simulator](robodatakit/reid_engine.py) supplies one reference box using the designated starting side. Exactly one detection must have an intersection over union of at least 0.50 with the reference box. This ratio divides their overlap area by the area covered by either box. Each subsequent call receives only the capture time, detections and camera pose.

The [camera](robodatakit/identity_scene.py) records a 160 × 120 color image and an aligned range image in millimeters 15 times per second. The detector groups garment pixels into 5 cm range bands and separates disconnected regions. It reports a box, the median range, the horizontal bearing and a color histogram. The [scene generator](robodatakit/reid_scene.py) also produces a private image identifying the person at each pixel. The evaluator uses majority ownership in a detected box to score a match.

### Project observations into one coordinate system

A turn changes the image position of a stationary person. To remove this effect, express the robot position $(x,y)$ and heading $\theta$ in axes aligned with the camera at enrollment. For measured range $r$ and bearing $b$, the forward coordinate $u$ and lateral coordinate $v$ at capture time are

$$
(u,v) = (x,y) + r\big(\cos(\theta+b),\sin(\theta+b)\big).
$$

For each coordinate, `_forecast` takes the median slope between samples separated by half the available history, rounded down. For nine samples it uses pairs $(0,4), (1,5), \ldots, (4,8)$. With only one position it predicts no displacement. Speeds below 0.12 m/s become zero to suppress pixel jitter. The estimator limits each component to 1.5 m/s in magnitude and extrapolates for up to three seconds.

### Score all candidates and the possibility of no match

Let $a$ be the time in seconds since the last accepted position. For candidate $i$, let $\Delta u_i$ and $\Delta v_i$ be deviations from the predicted position in meters. The appearance descriptor splits a cropped box into upper and lower halves. Each half has 512 color bins. The two halves together form a normalized histogram $h_i$. The distance from the enrollment histogram $h_0$ is $d_i=\frac12\sum_k |h_{ik}-h_{0k}|$.

The selector combines three measures of agreement. Appearance $A_i$ favors the original shirt. Depth $D_i$ favors the predicted forward position. Motion $M_i$ tolerates larger lateral deviations as the last sighting ages.

$$
A_i = \exp\left[-\frac12(d_i/0.12)^2\right],\qquad
D_i = \exp\left[-\frac12(\Delta u_i/0.10)^2\right],
$$

$$
M_i = \frac{1}{1+(\Delta v_i/(0.10+0.18\min(a,3)))^2},
\qquad w_i=A_i D_i M_i.
$$

Normalizing solely over visible people would give a lone bystander a score of one. The selector reserves weight $w_\varnothing=0.06$ for an unmatched target. When two leaders differ by less than 0.05 in normalized support, it remembers the runner-up's weight. If only one candidate remains, it adds this remembered weight to the unmatched alternative until a match succeeds. A rival leaving the image can otherwise create false certainty.

$$
Z=w_\varnothing+\sum_j w_j,\qquad
c_i=w_i/Z,\qquad c_\varnothing=w_\varnothing/Z.
$$

These confidence scores express relative support. Their agreement with observed frequencies is an empirical question. At frame 66, the leading candidate has 0.9415 and the unmatched alternative has 0.0585. The decision still depends on the sequence of images.

### Confirm the match before moving

The selector declines a match if the two highest candidate scores differ by less than 0.05, the unmatched score equals or exceeds the leader, or the leader falls below 0.70. After a loss or a change of track, it requires three consecutive qualifying exposures of the same track. A rejection breaks that sequence. Strictly increasing timestamps prevent repeated use of one image.

The result has three states. **Known** supplies a matched measurement. **Unknown** means the camera sees a candidate but the evidence cannot establish identity. **Missing** means the detector returned no candidates. The distinction lets the controller choose when to look again.

## Let the next camera view depend on the decision

The [experiment plan](robodatakit/reid_plan.py) rebuilds the v3.4 motion model from the same 24 development histories, then freezes it. Both activity policies use checkpoint seed 29. **History** selects an activity from recent observations. **Active** also estimates target motion and uses the selected search timer with zero waiting calls, one scan and three pause calls. Both receive up to 31 observations once per second. The camera and controller run at 15 Hz with synchronized measurements and no added inference delay.

When identity is known or no detections are available, the activity policy proposes the next command. When detections remain unresolved, the [observer](robodatakit/reid_engine.py) tests three responses with identical matching rules.

| Response | Decision at a policy call with uncertain identity |
| --- | --- |
| Abstain | Wait in place. |
| Policy search | Preserve the activity policy's proposal, including its choice of search direction. |
| Observe | Turn toward the predicted bearing if the last match is at least 0.8 seconds old and the bearing magnitude is at least 0.12 radians. Otherwise wait. |

Observe allows up to four one-second turns at 0.09 radians per second without translation. A known identity at a policy call resets the count. The controller keeps the requested activity between calls. It suppresses an approach immediately when the match disappears. The trace stores the policy proposal, requested activity, applied activity, controller output and resulting pose separately.

To replay the edge case, keep the policy and world fixed and vary only the response. Each simulation resets the policy, the selector and the controller. The different camera images come from the robot's own movement.

```python
from robodatakit import reid_engine, reid_plan

plan = read("plan.json")
frozen = read("frozen.json")
policy = dict(reid_plan.policies(plan, frozen))["History"]
case = next(
    left[0] for left, _ in reid_plan.pairs(plan)
    if left[0]["session"] == "foyer-a"
    and left[0]["geometry"] == "edge"
    and left[0]["appearance"] == "equal"
)
for setting in reid_plan.settings(plan["design"]):
    if setting["policy"] != "History" or setting["threshold"] != 0.70:
        continue
    if setting["arm"] in ("Abstain", "Observe"):
        run = reid_engine.simulate(case, "return", setting, policy)
        match = next(
            (i for i, f in enumerate(run["frames"]) if i >= 66 and f["chosen"] is not None),
            None,
        )
        print(setting["arm"], match, run["outcome"])
```

## Change one source of evidence at a time

The [design](examples/reid.json) introduces four sessions with distinct names and starting distances. The validator checks both against prior development and validation sources. Within each path, the four sessions cover all combinations of starting side and shirt color. Repeating the same path with different clothing keeps the starting geometry fixed.

| Path | Physical change | Question |
| --- | --- | --- |
| Crossing | The target continues across the scene while another person remains in front of the screen. | Can the robot reject the only visible person? |
| Edge | The target travels farther sideways during the interruption. | Can a turn recover evidence outside the current view? |
| Intercept | The target reverses course while another person moves to the predicted position. | Can the robot revise its motion prediction? |
| Symmetric | Two people in identical clothing emerge at equal forward distances. Swapping their hidden paths swaps their identities. | Can the robot leave an unresolvable match open? |

The first three paths each use distinct shirts, similar shirts with a contrasting stripe about 13 cm high, and identical shirts. Each condition pairs a return with a departure. Four sessions yield 36 such pairs. Each session also supplies one symmetric pair in which the target returns in both assignments. This gives **44 returns and 36 departures** per setting.

The [pair check](robodatakit/reid_engine.py) compares the color and range image digests, candidates, confidence scores, proposals, commands and robot poses on frames 0 through 65. It excludes scoring labels and true distances. For a symmetric pair it requires equality through the last frame. The two assignments must also have the same length.

Choose **Symmetric · Identical shirts · Assignment A** and switch to **Assignment B** with scoring labels hidden. The images and decisions remain identical. Enable scoring labels to see the target change sides. Forced selection with all three cues gives four clean arrivals and four stops at the other person. Observe declines all eight assignments. The camera provides no evidence favoring one hidden assignment across the pair.

## Count mistakes as well as arrivals

The [evaluator](robodatakit/reid_analysis.py) separates consequences at three time scales.

- **Frame.** From frame 30 onward, every frame with at least one detection is an opportunity. Coverage divides accepted matches by opportunities. Precision divides correct matches by accepted matches and remains undefined when there are none. A visible person without a matching detection counts as a detector miss. A detected target with no selection counts as a declined target.
- **Trajectory.** A switch occurs when successive identified selections belong to different people, even across a gap. Recovery time runs from frame 66 to the first correct selection and averages only over recovered episodes. Wrong-person exposure sums intervals that start with an approach to the other person. Each interval lasts 1/15 second. The terminal sample has no following interval.
- **Episode.** The [stopping rule](robodatakit/bench_engine.py) requires six consecutive approach measurements at or below 1.1 m on one track. The [arrival check](robodatakit/identity_replay.py) verifies the intended person and a true gap of 1.1 ± 0.1 m throughout. A wrong-person stop involves the other person in that sequence. A clean arrival additionally excludes every earlier approach to the other person.

### What does the robot gain by waiting for evidence?

These results use History and a threshold of 0.70 for rules that permit rejection. Arrival counts use 44 returns. Wrong stops, total exposure and switches cover all 80 episodes. Each row runs its own closed loop, so the number of frames with detections can change.

| Selection rule | Clean arrivals | Wrong stops | Exposure (s) | Switches | Coverage | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest | 4 | 58 | 363.2 | 88 | 100% | 23.5% |
| Motion | 4 | 58 | 278.0 | 88 | 100% | 23.7% |
| Appearance | 0 | 58 | 298.5 | 502 | 100% | 23.7% |
| Fused | 4 | 58 | 278.0 | 88 | 100% | 23.7% |
| Abstain | 12 | 0 | 0 | 0 | 9.1% | 100% |
| Policy search | 9 | 0 | 0 | 0 | 9.7% | 100% |
| Observe | 24 | 0 | 0 | 0 | 19.5% | 100% |
| Never | 0 | 0 | 0 | 0 | 0% | Undefined |

The first four rules always choose someone when the camera reports a person. They rank candidates by proximity, lateral motion, appearance or the product of all three cues. Fused reaches the intended person 16 times, but 12 of those approaches involve the wrong person earlier. A high relative score can also belong to the only visible bystander. Allowing an unmatched identity removes those premature approaches in the primary experiment.

Never declines every match after enrollment. It shows why zero wrong stops alone cannot establish useful behavior. Observe accepts 2,799 of 14,352 opportunities. It declines 3,228 frames containing a detected target. Another nine frames contain a visible target without a matching detection. Its perfect precision describes only accepted matches. It misses the coverage requirement and leaves 20 returns unresolved.

Changing the activity policy from History to Active raises clean arrivals under Policy search from 9 to 18. Observe reaches 24 with either policy. The paired comparison against Abstain adds three clean arrivals in each session, one for each clothing condition on the Edge path. The four sessions share path definitions. Treat these as paired descriptive comparisons across four sessions.

```python
report = read("report.json")
for effect in report["effects"]["History"]["Abstain"]:
    print(effect["session"], effect["gains"], effect["losses"])
for path, results in report["by_geometry"].items():
    counts = results["History"]
    print(path, counts["Observe"]["clean"] - counts["Abstain"]["clean"])
```

### Which measurements carry the decision?

An **ablation** removes one component while keeping the others fixed. The first three variants below remove a factor from the identity score. All retain the same detector, the position forecast for directing a turn and the range measurements for steering. One frame changes the confirmation count from three to one.

| History with active observation | Clean arrivals / 44 | Wrong stops / 80 | Recovered | Mean recovery time |
| --- | ---: | ---: | ---: | ---: |
| Observe | 24 | 0 | 24 | 158 ms |
| No appearance | 24 | 0 | 24 | 158 ms |
| No depth | 13 | 22 | 13 | 185 ms |
| No motion | 36 | 0 | 36 | 144 ms |
| One frame | 24 | 0 | 24 | 25 ms |

Removing depth creates 22 wrong stops. Removing appearance leaves the aggregate unchanged because the primary scenes already give the robot a strong depth cue. Immediate confirmation saves two frame intervals on average among the 24 recoveries. The policy still runs once per second, and the arrival count stays the same.

Removing motion yields twelve additional arrivals. In **Intercept · Distinct shirts · Return**, inspect frame 66. The correct candidate's appearance and depth factors are 0.9962 and 1.0000. The lateral motion factor is only 0.1197 because the person reversed course. This brings the confidence to 0.6652, below 0.70. The same motion estimate that helps the camera turn can prevent the selector from recognizing the returning person.

## Test the prediction against a similar-looking bystander

The primary ablation motivates a separate **exploratory** experiment. It reuses the four sessions and the reversal path. Both people disappear behind the screen. The other person takes a deeper route to pass the target, then emerges 14, 21 or 26 cm closer than the target's expected forward position. Each offset crosses three clothing conditions and two futures, giving 36 returns and 36 departures. The [scene tests](tests/test_reid_scene.py) check physical separation and identical observations before the reveal.

The exploratory **Motion decay** rule asks whether to trust recent motion more than stale motion. It changes just one exponent, with $a$ measured in seconds.

$$
w_i^{\mathrm{decay}}=A_i D_i M_i^{1/(1+a^2)}.
$$

After a short gap the exponent stays close to one. After a long gap the factor approaches one, reducing the penalty for a surprising lateral position. The raw motion factor remains in the trace. This variant and the similar-depth comparison use the same sessions that informed the design, so their results call for evaluation on fresh paths.

| History, similar depth | Clean arrivals / 36 | Wrong stops / 72 | Exposure (s) | Coverage | Precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fused | 32 | 31 | 200.0 | 100% | 49.4% |
| Observe | 0 | 4 | 25.6 | 4.3% | 0% |
| No appearance | 0 | 12 | 76.8 | 13.5% | 0% |
| No motion | 32 | 0 | 0 | 39.0% | 100% |
| Motion decay | 33 | 4 | 26.4 | 46.9% | 88.5% |

All four wrong stops under Observe occur with identical shirts at the 14 cm offset. Three follow departures. Removing appearance triples the wrong stops. Reducing the motion penalty recovers 33 returns but preserves four wrong stops. Removing motion entirely sacrifices one clean arrival and avoids those four stops here. With Active, Motion decay and No motion each produce 32 clean arrivals, with four and zero wrong stops respectively.

### Does a different confidence threshold solve the problem?

Each threshold below triggers fresh simulations. Changing one acceptance can change the next camera image and every subsequent decision. Select **Similar depth · Exploratory** in the threshold panel to inspect the second set of runs.

| Observe with History | Primary clean / 44 | Primary wrong stops / 80 | Similar-depth clean / 36 | Similar-depth wrong stops / 72 |
| ---: | ---: | ---: | ---: | ---: |
| 0.40 | 36 | 0 | 31 | 13 |
| 0.55 | 36 | 0 | 29 | 11 |
| 0.70 | 24 | 0 | 0 | 4 |
| 0.80 | 24 | 0 | 0 | 3 |
| 0.90 | 24 | 0 | 0 | 0 |

A threshold of 0.55 recovers every primary return outside the symmetric pairs. It also produces eleven wrong stops at similar depth. At 0.90 the similar-depth experiment accepts no matches after the screen closes.

The reliability plot groups the leading candidate's score into intervals of width 0.20, including declined candidates. For each opportunity let $y$ equal one when that candidate is the target and zero otherwise. The **Brier score** is the mean squared difference $(c-y)^2$. It rises from 0.0366 to 0.1792. In the highest interval of the similar-depth experiment the mean score is 0.938, yet none of the 437 leading candidates is correct. Successive frames can describe the same mistake. A high score here cannot serve as a calibrated probability of identity.

```python
for panel in (report, report["stress"]):
    curve = panel["curves"]["History"]
    for point in curve:
        print(point["threshold"], point["clean"], point["wrong_stops"], point["coverage"])
    print(panel["reliability"]["History"]["bins"][-1])
```

## Check identity association on annotated video

The simulator lets a turn change the next image. Recorded video gives both trackers exactly the same detections. This second experiment isolates how the [motion and appearance trackers](IDENTITY.md) link boxes over time. It evaluates association on two fixed recordings. Testing the robot's response to a turn requires the closed-loop experiment above.

[Prepare the two recordings, labels and detector weights](PERCEPTION.md#repeat-the-camera-measurements), then run the optional camera evaluation.

```bash
python examples/identity_lab.py lab26-camera \
  --weights lab26-camera/ssdlite.pth --hota --output lab35-camera.json
```

A detector can find every person while assigning a new track number after every crossing. **Higher Order Tracking Accuracy (HOTA)** measures detection and association together. The [implementation](robodatakit/reid_hota.py) follows [Luiten and colleagues](https://arxiv.org/abs/2009.07736) and the [TrackEval assignment procedure](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py).

First, discard detections below the fixed score threshold of 0.20. For each pair of annotated and predicted identities, accumulate overlap support across the recording, discounting competing overlaps. For each frame, solve a one-to-one assignment that maximizes box overlap weighted by that sequence-level support. This use of future frames belongs exclusively to offline scoring.

For each overlap threshold $\alpha$ from 0.05 through 0.95 in steps of 0.05, count matches $T$, unmatched predictions $F$ and missed annotations $N$. Detection accuracy is $\mathrm{DetA}=T/(T+F+N)$. For an annotated identity $g$ and a predicted track $p$ with $n_{gp}$ matches, their association score divides those matches by the union of the two track lengths. Each matched detection contributes once.

$$
\mathrm{AssA}=\frac{1}{T}\sum_{g,p}\frac{n_{gp}^2}{|g|+|p|-n_{gp}},
\qquad
\mathrm{HOTA}_\alpha=\sqrt{\mathrm{DetA}_\alpha\,\mathrm{AssA}_\alpha}.
$$

The evaluator assigns zero when there are no matches and averages each metric across the 19 thresholds. It takes the square root at each threshold before averaging. The [camera reference](reference/reid-camera.json) includes the counts at every threshold. All six quantities at each threshold agree with TrackEval 1.3.0 on both methods and both recordings within an absolute tolerance of $10^{-14}$.

| Recording | Tracker | Detection accuracy | Association accuracy | HOTA |
| --- | --- | ---: | ---: | ---: |
| TUD-Campus, 71 calibration frames | Motion | 0.548 | 0.363 | 0.444 |
| TUD-Campus | Motion and appearance | 0.524 | 0.465 | 0.492 |
| TUD-Stadtmitte, 179 evaluation frames | Motion | 0.543 | 0.476 | 0.508 |
| TUD-Stadtmitte | Motion and appearance | 0.545 | 0.415 | 0.475 |

Adding appearance improves association on the calibration recording. On the evaluation recording it restores the correct track after five of fifteen eligible interruptions, up from four. Association accuracy over the whole recording falls from 0.476 to 0.415. A return counts one event. Association accuracy also accounts for the consistency of every other matched detection. The detection component can vary slightly with the tracker because the assignment uses sequence-level identity evidence.

## Verify the experiment

The [runner](robodatakit/reid_runs.py) assigns a complete pair to one worker. It reuses an exposure only within the same world at the same frame and pose. Its ordered results give each trajectory a stable index. Each activity policy runs 13 selection rules plus four additional thresholds for Observe. The 34 settings produce 2,720 episodes on the primary paths and 2,448 on the exploratory depth paths. The totals include Motion decay on both sets of paths.

| Record | What to check |
| --- | --- |
| `plan.json` and `frozen.json` | Expanded inputs, development estimates, timer and checkpoint used by every simulation. |
| `traces/*.json.gz` and `episodes.json` | Per-frame evidence, decisions and scoring fields for all 5,168 episodes, with one index row per trajectory. |
| `comparisons.json` | Equality of 2,584 paired histories. All 136 symmetric pairs agree to termination. Of the other 2,448 pairs, 2,298 first differ at frame 66 and 150 show no image difference during their shared horizon. |
| `report.json` and `report.html` | Full comparisons, subgroups, paired effects, threshold curves and an offline viewer with seven representative scenes. |
| `summary.json` and `receipt.json` | Portable outcome measurements and a digest for each local study file. |

`reid-verify` first checks the file inventory and contents. It rebuilds the development model, reruns the pairs, compares every decompressed trajectory and regenerates the reports. The optional `--reference` argument also checks the portable summary. To compare different environments, generate a fresh study in each environment and use the same reference. The [continuous integration workflow](.github/workflows/ci.yml) publishes the reports and summary records. A local study also retains the full trajectories required for replay.

The most informative comparison is between Edge and Intercept. When the person continues moving, the predicted direction helps the camera acquire new evidence. When the person reverses course, giving that prediction too much weight can override a strong visual match. The experiment separates **where to look** from **whom to follow** so that each decision can improve independently.

Even when the robot holds its heading, each step can tilt the camera. The [next study](FIDELITY.md) models that motion from recorded walks and measures how detection and depth errors affect the same identity decisions.

[Previous study](ACTIVE.md) · [Examples](examples/README.md#decide-whom-to-follow-after-an-interruption) · [Guide](GUIDE.md) · [Command reference](docs/README.md)
