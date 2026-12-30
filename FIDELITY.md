# RoboDataKit v3.6 · Sensor modeling and simulation fidelity

A robot turns to find someone who has walked behind a screen. The turn brings the person back into view. A shift of a few pixels changes the shirt colors inside the detector's box, and the robot hesitates. Did the camera fail to see the person, or did the robot fail to recognize them?

In the [identity study](REID.md), turning for another view doubled the number of clean arrivals on familiar paths. A **clean arrival** means reaching the intended person without approaching anyone else. Here we freeze that policy and change what it sees. We fit camera tilt to a recorded walk, measure detection errors on annotated video and estimate range errors from a checkerboard.

On two new paths, the active observation rule reaches the intended person cleanly in **9 of 16 returns** with a rigid camera and **19 of 32** with simulated gait. With all three sensor models active, the detector finds the target in **32 of 32** returns. The robot confirms the identity in nine, moves toward the right person in seven and completes **zero** clean arrivals. Separating these events reveals where the original result stops transferring.

![A side-by-side replay shows the same return under a rigid mount and the combined sensor model. The robot approaches a confirmed match in one run and keeps turning in the other.](docs/fidelity.png)

## Follow a change in the camera through to a command

Run the [plan](examples/fidelity.json) from the repository root with a new output directory. The three [sensor profiles](reference/README.md) contain the fitted parameters and the measurements used to assess them. The main study runs on a CPU without downloading recordings or neural network weights.

```bash
python -m pip install '.[benchmark]'
robodatakit fidelity-study examples/fidelity.json --profiles reference --output lab36 --workers 3
robodatakit fidelity-verify lab36 --reference reference/fidelity.json --workers 3
```

Open `lab36/report.html` in a browser. Under **Replay**, choose **Edge · Identical shirts · Return · Observe**. Both cameras begin with a reference box identifying the person to follow. They then run separate controllers. A change in a command can alter every subsequent view.

| Event | Frame | What to inspect |
| --- | ---: | --- |
| First different action | 1 | The rigid camera retains the match. Under the combined model, leaving the person unmatched carries more support than selecting the leading box. The robot pauses. |
| First drop | 8 | The detector suppresses a proposal. The first command difference already occurred seven frames earlier. |
| Screen clears | 66 | The person returns near the edge of the original view. Both robots are turning. |
| Identity confirmed in the rigid run | 71 | Three observations support the new track. The active turn continues until the next policy call. |
| Different after reveal | 75 | The rigid run begins an approach with 94.1% support for its leading candidate. The combined run assigns 95.2% to leaving the target unmatched and continues turning. |

These scores express relative support. The [previous calibration check](REID.md#does-a-different-confidence-threshold-solve-the-problem) shows why even a high score can be misleading. Use the same trace to inspect the candidate and the applied command separately. The Python examples below run in order from the directory containing `lab36`.

```python
import gzip
import json
from pathlib import Path

root = Path("lab36")


def read(filename):
    return json.loads((root / filename).read_bytes())


def trajectory(index):
    with gzip.open(root / "traces" / f"{index:05d}.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


episodes = read("episodes.json")
for index in (2290, 2330):
    run = trajectory(index)
    frame = run["frames"][75]
    top = max(c["confidence"] for c in frame["candidates"])
    print(run["setting"]["sensor"], round(top, 3), round(frame["unmatched"], 3),
          frame["state"], frame["action"], run["outcome"])
```

## Decide what the simulator should reproduce

A sensor model can match an average error and still miss the long interruptions that change a decision. We evaluate the model on measurements excluded from fitting, then ask how changing that model affects a moving robot. These tests use different evidence.

| Signal | Fit | Evaluate | Quantity transferred to the simulator |
| --- | --- | --- | --- |
| Body rotation | EIL Box, seconds 55–80 | EIL Mix, seconds 0–25 | Short changes in roll and pitch |
| Person detection | TUD-Campus, 43 resampled frames | TUD-Stadtmitte, 108 resampled frames | Misses, extra boxes, location errors and their persistence |
| Axial depth | Freiburg 3 checkerboard, before 26 s | Same recording from 30 s onward | Signed errors by distance and their temporal correlation |

These sources describe different devices and environments. Combining their measurements defines a controlled stress test. The closed-loop outcomes measure transfer between simulated observation models. The recordings provide no success labels for a physical robot following this policy.

To compare distributions, the study uses the **one-dimensional Wasserstein distance**. Let $F$ and $G$ be the fractions of real and simulated measurements at or below each value $x$. Integrating their absolute difference gives a distance in the measurement's original units.

$$
W_1(F,G)=\int_{-\infty}^{\infty}|F(x)-G(x)|\,dx.
$$

For equally sized samples, sort the two arrays and average the absolute differences between corresponding values. For unequal counts, integrate over successive distinct values in the combined sample. A perfect match gives zero. If the ideal sensor always has zero error, its distance to the observed errors is their mean absolute value. This makes a rigid mount or an error-free range sensor a useful baseline.

## Model how a step changes the image

The [motion extractor](examples/fidelity_motion.py) reads the body orientation of a Unitree Go2 from the [JEPLO recordings](https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset). It rotates the downward gravity vector into body coordinates. For components $(g_x,g_y,g_z)$, roll $\phi$ and pitch $\theta$ are

$$
\phi=\operatorname{atan2}(-g_y,-g_z),\qquad
\theta=\operatorname{atan2}(-g_x,\sqrt{g_y^2+g_z^2}).
$$

The [motion model](robodatakit/fidelity_motion.py) unwraps the angles and interpolates each walk onto its own 50 Hz clock. Subtracting a centered 25-sample mean separates short movements from gradual changes of posture. The filter discards twelve samples at each end. Each 25-second interval supplies 1,226 usable pairs. This filtering occurs offline. The controller never reads the recorded route or the future motion of a person.

### Generate a new walk with the same short-term dynamics

Let $s_t$ contain the two residual angles at tick $t$. A vector autoregression predicts them jointly from the six preceding pairs. Stacking the twelve predictor values into each row of $H$ and the following pair into each row of $Y$ gives the fitted coefficients

$$
A=(H^\mathsf{T}H+10^{-5}I)^{-1}H^\mathsf{T}Y.
$$

`fit` solves the linear system and estimates the covariance of the remaining error. A lower triangular factor of this covariance transforms two independent Gaussian draws into a correlated disturbance. `generate` adds that disturbance at each step, discards 100 warm-up ticks and rounds the angles to seven decimal places. The validator rejects a model whose dynamics can grow without bound.

The [held-out walk](reference/fidelity-motion.json) tests the result against 32 independently generated sequences of equal length. The mean distribution distance falls from 1.136° to 0.413° for absolute roll, from 1.309° to 0.277° for absolute pitch and from 0.704° to 0.204° for angular change per tick. Large rotations remain underrepresented. The 95th percentile of absolute roll is 3.763° in EIL Mix and 1.795° in the generated walks.

### Rotate rays at the shutter time

The camera takes 15 images per second. Exposure $i$ uses the latest completed motion tick $\lfloor 50i/15 \rfloor$. The [renderer](robodatakit/fidelity_camera.py) uses a 160 × 120 image, a focal length of 110 pixels and a principal point at $(80,60)$. For output pixel $(u,v)$ it constructs a forward, left and upward ray and rotates it into the reference camera.

$$
(x,y,z)^\mathsf{T}=R(\phi,\theta)
\begin{bmatrix}1\\(80-u)/110\\(60-v)/110\end{bmatrix},
\qquad
(u',v')=(80-110y/x,\ 60-110z/x).
$$

The renderer draws an additional 64 pixels on each side before sampling the nearest source pixel. A turn can therefore reveal a person beyond the original crop. Color, ideal radial range and the evaluator's ownership mask follow the same ray. Only the evaluator uses the ownership mask. At zero tilt the renderer calls the v3.5 camera directly.

```python
from robodatakit import fidelity_motion, fidelity_plan

plan = read("plan.json")
models = fidelity_plan.models(plan)
walk = fidelity_motion.generate(models["motion"], seed=36, ticks=750)
for i in (0, 1, 2, 3):
    roll, pitch = fidelity_motion.exposure(walk, i)
    print(i, i * 50 // 15, round(roll, 5), round(pitch, 5))
```

## Measure how detections disappear and move

The [video experiment](examples/fidelity_detector.py) runs the same pretrained SSDLite person detector as the [camera study](PERCEPTION.md) on two annotated [MOT15 recordings](https://motchallenge.net/data/MOT15/). It checks both original detection counts before resampling. At shutter index $i$ the 15 Hz experiment uses frame $\lfloor 25i/15\rfloor$ from the 25 Hz source. Empty frames remain in the sequence.

A prediction needs a score of at least 0.20. The evaluator matches it to at most one annotation with intersection over union of at least 0.50. Intersection over union divides the overlap area of two boxes by the area covered by either. On TUD-Campus the evaluator finds 180 matches and 38 misses among 218 annotated people across frames.

### Condition errors on size and overlap

The [detector model](robodatakit/fidelity_detector.py) labels a box small when it spans less than 35% of the image height. It records overlap when a single neighbor covers more than 15% of that box. Small overlapping people account for 33 of the 38 misses. To avoid treating a small cell with no misses as infallible, each cell receives the equivalent of eight additional observations at the overall miss rate $\bar p$.

$$
p_k=\frac{\mathrm{misses}_k+8\bar p}{\mathrm{boxes}_k+8}.
$$

A matched box contributes one joint sample containing horizontal and vertical center displacement divided by box width and height, both scale ratios and the detector score. Sampling the entire vector preserves relationships between position and size. Of 28 extra boxes, 26 overlap an annotated person by at least 0.10. These supply the extra proposals. The model omits the two isolated false alarms.

### Preserve the duration of an error

An independent draw at every frame can turn a long outage into scattered misses. For each candidate, draw $u$ uniformly on $[0,1)$ and suppress the candidate when $u<p_k$. If the same draw is reused at two successive thresholds $p$ and $q$, the chance of missing both is $\min(p,q)$. With independent draws it is $pq$. The observed excess of adjacent misses determines the reuse probability, which is 0.3742 here. Lag-one displacement correlations give a separate probability of 0.6443 for reusing a box residual.

Annotation identifiers establish adjacency during fitting. At runtime a one-to-one overlap assignment links anonymous boxes to the previous exposure. A candidate can inherit a draw only when the overlap reaches 0.20. The camera clips each resulting box and measures its histogram, bearing and median positive range again. A box without a range sample cannot supply a target observation.

### Check the model on another video

On TUD-Stadtmitte, the [evaluation](reference/fidelity-detector.json) passes the geometry of 699 annotations through the sampler without their identifiers. It pools 32 seeds per stochastic model and compares the generated proposals with detections from the real video.

| Measurement | Real video | Independent errors | Persistent errors |
| --- | ---: | ---: | ---: |
| Missed people | 20.46% | 12.65% | 13.09% |
| Adjacent pairs with two misses | 17.71% | 3.12% | 6.38% |
| Extra boxes per frame | 0.407 | 0.663 | 0.661 |
| Mean absolute horizontal error, fraction of box width | 8.11% | 8.81% | 8.70% |
| Mean intersection over union | 0.751 | 0.740 | 0.741 |

The adjacent-pair denominator includes each person annotated in both consecutive frames. Persistence moves the simulated frequency toward the recording, yet it still misses much of the observed clustering. The camera also transfers full-person box residuals to smaller garment regions in the simulator. Changes in cropping can affect the identity histogram even while the person remains visible. A separate experiment below runs the network directly on rendered views to examine this assumption.

## Calibrate depth against an independently located plane

A person can produce the right color histogram at the wrong estimated distance. To measure this error, the [depth experiment](examples/fidelity_depth.py) uses the [Freiburg 3 large checkerboard](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/#freiburg3_checkerboard_large). The Asus Xtion records color and depth images of a board with 9 × 7 inner corners spaced 89.2 mm apart. The board dimensions give an independent way to estimate distance from color.

### Align the time and the meaning of distance

1. Refine the color-image corners to subpixel precision. Solve for the board's rotation and translation using its grid coordinates and the [Freiburg 3 camera intrinsics](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats). Reject poses with a root mean square reprojection error above 0.5 pixels or a point behind the camera.
2. For each depth exposure, interpolate the camera coordinates of the 25 central corners between the two surrounding color exposures. Require valid poses at both ends and a gap no larger than 50 milliseconds. Both samples are available during offline calibration.
3. Project each corner into the registered depth image. The median of a 7 × 7 patch gives the reading when at least 25 pixels are positive. Divide the stored values by 5,000 to obtain meters. Subtract the corner's forward coordinate and store the signed residual in millimeters.

The residual includes registration, timing and pose estimation errors. The [profile](reference/fidelity-depth.json) uses 9,464 patches from 383 frames before 26 seconds for calibration. It leaves a four-second gap and uses 7,725 patches from 309 frames of a later traversal for evaluation. Both traversals come from the same device and recording. No retained patch in either interval fails the valid-pixel count.

### Sample a range error at each detection

The [sampler](robodatakit/fidelity_depth.py) stores a missing fraction and 64 equally weighted quantile centers for each one-meter band. It estimates persistence from repeated observations of the same corner two exposures apart, separated by 50–85 milliseconds. After subtracting within-band means, 7,047 paired errors give a correlation of 0.519. The simulator uses that value as the probability of retaining the previous quantile for a proposal at the same rank. A change of rank can transfer the error history to a different box.

The checkerboard measures **axial depth** along the camera's forward axis. The planar controller uses **radial range** along the direction of the person. Given range $r$ and horizontal bearing $b$, the camera samples a signed error $e$ in millimeters at the forward depth $z$.

$$
z=r\cos b,\qquad r_{\mathrm{measured}}=\frac{z+e/1000}{\cos b}.
$$

The camera applies the correction to each detection after reading its range. This keeps the ideal range image available for inspecting projection and cropping separately. The simulator uses the nearest fitted band outside the measured interval of 1.181–5.000 m and counts these uses in `outside`.

### Inspect the stopping distance separately

The evaluator uses the same depth-band frequencies as the held-out traversal. It compares each distribution of signed errors with an ideal zero-error sensor and with stratified draws from the fitted quantiles. Smaller distances indicate closer agreement.

| Reference depth | Held-out patches | Ideal distance | Fitted distance |
| --- | ---: | ---: | ---: |
| 1–2 m | 863 | 7.38 mm | 18.55 mm |
| 2–3 m | 1,918 | 22.67 mm | 13.55 mm |
| 3–4 m | 3,610 | 28.15 mm | 6.76 mm |
| 4–5 m | 1,334 | 66.56 mm | 55.93 mm |
| Pooled | 7,725 | 31.10 mm | 13.53 mm |

The largest group lies between three and four meters. Its improvement helps the pooled result, while agreement worsens at short range. The fitted 95th percentile of absolute error is 57.72 mm versus 94.52 mm in the recording. The robot's 1.1 m stopping threshold also lies below the smallest calibration depth. With depth errors alone, Observe uses the nearest band outside empirical support **139 times** on the new paths, counting repeated measurements across returns and departures. The short-range comparison matters directly to the arrival decision.

## Separate a measurement change from a route change

A **fixed-pose replay** uses the robot poses from a saved trajectory and makes no new decisions. A **closed-loop run** applies each decision before rendering the next image. We use the first to test the sensor intervention and the second to measure the consequences for the policy.

Episode 32 uses **Independent** detection errors. Render it again with **Combined**. Both conditions use the same tilt and depth model. Only the persistence of detector misses and box residuals changes. Corresponding images stay identical because both renders follow the archived poses. The measurements can differ.

```python
from robodatakit import fidelity_camera

saved = trajectory(32)
original = fidelity_camera.render(saved, models)
changed = fidelity_camera.render(saved, models, sensor="Combined")
differences = []
for i, (a, b) in enumerate(zip(original, changed)):
    assert a["t"] == b["t"] and a["pose"] == b["pose"]
    assert a["image"] == b["image"] == saved["frames"][i]["image"]
    if a["sensor"]["measurements"] != b["sensor"]["measurements"]:
        differences.append(i)
print(len(differences), differences[:5])
```

In the published run, the color and ideal range images agree at all 225 exposures. Measurement digests differ at 195 exposures, starting at frame 2.

Use [`fidelity-render`](examples/README.md#test-identity-decisions-with-measured-sensor-errors) to save the arrays and detection records. The [exporter](robodatakit/fidelity_report.py) checks the plan and trace against their stored digests. With the original sensor it also compares every reconstructed image and measurement digest with the saved trajectory. An override records the chosen sensor and sets `verified` to false because the new measurements answer a different question.

## Test the frozen identity rules in a moving camera

The [study plan](robodatakit/fidelity_plan.py) checks the digest of the v3.5 experiment. It keeps the History policy at checkpoint seed 29, a confidence threshold of 0.70, three consecutive qualifying exposures for a new match and the same steering and stopping rules. The camera updates at 15 Hz. The policy requests an activity once per second. Losing the match suppresses forward motion immediately between calls.

**Abstain** waits when someone is visible but identity is uncertain. **Observe** can turn toward the predicted position to obtain another view. **No motion** removes the lateral motion factor from the identity score while retaining the motion forecast for the turn. **Motion decay** gradually reduces that factor's influence as the last sighting ages. All four rules share the initial enrollment procedure.

### Pair the same physical challenge

- **Familiar paths** repeat 36 return and departure pairs from v3.5 across four sessions. Crossing, Edge and Intercept each use three clothing conditions. The earlier exploratory depth challenge stays separate.
- **New paths** introduce four sessions with unused starting distances. In Brake the person slows and moves back toward the center. In Swerve the person changes direction again after emerging, while a bystander travels 21 cm closer along the forward axis. Two clothing conditions and two paths give 16 return and departure pairs.
- **Symmetric pairs** preserve four pairs of visually indistinguishable identity assignments. Both members of each pair return. The robot receives identical public evidence even when the evaluator changes which person is correct.

The [runner](robodatakit/fidelity_runs.py) applies the six conditions below. Rigid runs once. Each other condition uses two noise seeds. The session, geometry and seed determine the random stream. The identity rule, clothing, future and hidden assignment cannot select a different stream. A separate camera history for each run permits later observations to diverge when the robot moves.

| Sensor | Camera tilt | Detection error | Depth error |
| --- | --- | --- | --- |
| Rigid | Fixed | Original garment detector | Ideal |
| Gait | Generated | Original garment detector | Ideal |
| Depth | Fixed | Original garment detector | Fitted |
| Detection | Fixed | Persistent | Ideal |
| Independent | Generated | Independent by frame | Fitted |
| Combined | Generated | Persistent | Fitted |

The design gives $56 \times 11 \times 4 \times 2 = 4{,}928$ episodes. Each of the 2,464 pairs must agree on public observations and decisions through frame 65. The 176 symmetric pairs must agree throughout. Under Combined, Observe accepts some ambiguous matches and has 50% precision on those accepted frames. The sensor disturbance can break a numerical tie without supplying evidence about the hidden identity.

### Does turning still improve arrival?

The [published results](reference/fidelity.json) count clean arrivals among returns. Each noisy condition has two realizations of every physical case. The denominators show that repeated sampling doubles the observations while the number of source sessions remains four per panel.

| Sensor | Familiar · Abstain | Familiar · Observe | New · Abstain | New · Observe |
| --- | ---: | ---: | ---: | ---: |
| Rigid | 12/36 | 24/36 | 8/16 | 9/16 |
| Gait | 24/72 | 48/72 | 16/32 | 19/32 |
| Depth | 21/72 | 39/72 | 13/32 | 12/32 |
| Detection | 0/72 | 0/72 | 0/32 | 0/32 |
| Independent | 0/72 | 0/72 | 0/32 | 0/32 |
| Combined | 0/72 | 0/72 | 0/32 | 0/32 |

The original 44 returns included eight symmetric assignments. Reporting them separately explains the 36 familiar returns here. With a rigid mount, turning gains three clean arrivals in each familiar session. On the new paths it gains two and loses one in a single session. With gait alone the net gain on new paths is three. With depth errors alone the sign reverses, and Observe also stops at the wrong person three times across 64 episodes.

The [paired analysis](robodatakit/fidelity_analysis.py) matches each noisy episode with the same rigid world. It averages changes within a session before giving each session equal weight. Observe loses 56.25 percentage points under Combined on the new paths. Omitting one session at a time gives decreases between 50.0 and 58.3 points. These are sensitivity checks over four groups. The design does not establish a population confidence interval.

### Find where the task fails

For each return, start counting at the reveal in frame 66. **Detected** requires a box belonging to the target. **Matched** requires a correct selection. **Approached** requires at least one following motion interval directed at that person. The final observation has no such interval. The v3.5 arrival check still requires six consecutive near-range approach measurements on one track, with the true target at the required distance.

| New paths · Combined | Detected | Matched | Approached | Clean arrivals | Time approaching the wrong person |
| --- | ---: | ---: | ---: | ---: | ---: |
| Abstain | 32 | 9 | 5 | 0 | 1.87 s |
| Observe | 32 | 9 | 7 | 0 | 1.87 s |
| No motion | 32 | 14 | 8 | 0 | 7.27 s |
| Motion decay | 32 | 12 | 8 | 0 | 6.60 s |

The first four columns count the 32 returns. Exposure sums time across all 64 returns and departures for that rule. Removing the motion factor recovers more identities and increases time approaching the wrong person. All four rules record zero wrong-person stops here. An arrival-only comparison would hide both changes.

```python
from collections import Counter

new = read("summary.json")["results"]["New paths"]
for arm, row in new["Combined"].items():
    print(arm, row["seen"], row["recovered"], row["approached"], row["clean"])

for sensor in ("Rigid", "Detection", "Combined"):
    stages = [
        r["recovery"] for r in episodes
        if r["panel"] == "New paths" and r["arm"] == "Observe"
        and r["future"] == "return" and r["sensor"] == sensor
    ]
    totals = Counter()
    for stage in stages:
        totals.update(stage)
    print(sensor, totals["target_frames"], totals["declined_frames"],
          totals["matched_frames"], max(s["longest_approach"] for s in stages))
```

In 4,868 frames containing a target detection under Combined, Observe declines every candidate in 4,696 frames and selects the target in 157. The remaining 15 frames contain a different or unassigned selection. Its longest uninterrupted correct approach is ten intervals, about 0.67 seconds. With the rigid camera the longest lasts 119 intervals. The zero arrival count reflects both failure to confirm identity and difficulty sustaining a confirmed approach.

## Run the detector on the robot's own views

The statistical detector transfers errors measured on full-person boxes to rendered garments. A second test asks whether an interruption also appears when the pretrained network reads the rendered image directly. The [live detector example](examples/fidelity_live.py) replays the measured EIL Mix angles, keeps ideal range readings and runs SSDLite at every exposure after enrollment. It crops the middle 80% of each predicted person's width and the vertical interval from 20% to 52% of the box height to approximate a garment. Both detectors use the same frozen Observe rule.

The [eight additional episodes](reference/fidelity-live.json) cover two paths, two futures and two detectors in session `foyer-a`. The network runs 867 times. Its wall-clock inference time is recorded separately. The simulator advances synchronously, so inference duration does not change the simulated clock.

| Return | Detector | First correct match after reveal | First approach after reveal | Outcome |
| --- | --- | ---: | ---: | --- |
| Crossing | Garment | 68 | 75 | Clean arrival |
| Crossing | SSDLite | 68 | 75 | Clean arrival |
| Edge | Garment | 71 | 75 | Clean arrival |
| Edge | SSDLite | 94 | 105 | Timeout |

On Edge the network supplies a target detection in 125 of 159 visible frames after the interruption. Only ten intervals of approach follow the reveal. In all four departure runs the robot times out without approaching the wrong person. The successful Crossing run shows why the zero arrivals under sampled detection errors cannot be read as the network's success rate. The network and sampled model change boxes in different ways, and each change can alter the next image.

## Rebuild the profiles from recordings

The main study needs only the published profiles. To repeat the measurements, first [prepare the two videos, annotations and SSDLite weights](PERCEPTION.md#repeat-the-camera-measurements) in `lab26-camera`. The recorded detector run uses PyTorch 2.13.0, TorchVision 0.28.0 and PyAV 15.1.0. The depth extractor uses OpenCV 5.1.0. Use new output paths. The extractors check the source digests before fitting.

```bash
python -m pip install '.[benchmark,vision]' 'opencv-python-headless==5.1.0.95'
mkdir -p lab36-inputs lab36-profiles
base='https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset/resolve/3bc26fd218df48e830af916983a108792bcea45c/gt'
for name in EIL_Box EIL_Mix
do
  curl -fL "$base/$name.txt" -o "lab36-inputs/$name.txt"
done
curl -fL 'https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_checkerboard_large.tgz' \
  -o lab36-inputs/checkerboard.tgz
python examples/fidelity_motion.py lab36-inputs \
  --output lab36-profiles/fidelity-motion.json
python examples/fidelity_detector.py lab26-camera --weights lab26-camera/ssdlite.pth \
  --output lab36-profiles/fidelity-detector.json
python examples/fidelity_depth.py lab36-inputs/checkerboard.tgz \
  --output lab36-profiles/fidelity-depth.json
python examples/fidelity_live.py lab36-inputs/EIL_Mix.txt --weights lab26-camera/ssdlite.pth \
  --output lab36-profiles/fidelity-live.json --timing lab36-profiles/timing.json
robodatakit fidelity-study examples/fidelity.json --profiles lab36-profiles \
  --output lab36-local --workers 3
```

The motion profiles derive from the [ASIG Lab JEPLO dataset](https://huggingface.co/datasets/ASIG-Lab/JEPLO-Dataset). The camera results use TUD-Campus and TUD-Stadtmitte by Andriluka and colleagues, distributed through [MOT15](https://motchallenge.net/data/MOT15/). The depth profile summarizes the [TUM RGB-D benchmark by Sturm and colleagues (2012)](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The repository contains fitted parameters, measurements and source digests. Raw recordings and detector weights stay local.

## Verify a result

The study stores the expanded design and profiles in `plan.json`. The camera receives only the fitted model fields. Each compressed trajectory records the image digest, a digest of the detector measurements, tilt, sampling diagnostics, candidate evidence and applied controls. `episodes.json` includes the return-stage counts under `recovery`. `comparisons.json` records how long the two public histories agree. `report.json` contains the per-session contrasts and `summary.json` contains the [portable result](reference/fidelity.json).

The [verifier](robodatakit/fidelity_runs.py) checks the file inventory and digests against `receipt.json`, repeats the simulation and compares decompressed trajectories, comparisons and regenerated reports. A new environment can produce different image encodings. Generate a local study there and compare its summary with the published reference. [Continuous integration](.github/workflows/ci.yml) runs the simulation, verification and fixed-pose export and publishes the reports. Keep the local traces for full replay.

The practical question for the next experiment is how long the robot can sustain a reliable match. Across the new paths, camera tilt alone preserves a benefit from turning. Detection and range errors can leave the target in view while repeatedly interrupting the approach. A useful next test would measure whether a policy can maintain that approach without increasing exposure to the wrong person.

[Previous study](REID.md) · [Examples](examples/README.md#test-identity-decisions-with-measured-sensor-errors) · [Guide](GUIDE.md) · [Command reference](docs/README.md)
