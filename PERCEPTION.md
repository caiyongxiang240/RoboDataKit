# RoboDataKit v2.6 · When does a detection error change the robot’s path?

At 5.87 seconds in episode 48, the robot sees a person near the left edge of the image. The predicted box overlaps the reference box by **97.7%**. The robot estimates a distance of **3.23 meters**. The person is **2.21 meters** away.

Both boxes describe the visible part of the person well. The range estimate assumes that the entire body fits inside the image. As the person leaves the frame, the visible width shrinks. The same change in width would occur if the person moved farther away.

![Episode 48, frame 88. Two nearly identical boxes yield a range error of 1.02 meters. The lower panel compares approaches under 32 milliseconds of inference delay.](docs/perception.png)

To trace an error from the image to the final stop, we need three kinds of evidence. Annotated camera footage tells us how often a trained detector finds a person. The [v2.5 recordings](TRAJECTORIES.md) give us the camera pose and the true distance at exposure. A fresh simulation lets the robot act on an estimate and change its next view.

## Inspect the approach

Run the following commands from the repository root. If the v2.5 corpus already exists, start with the last command. The simulation uses the [recorded camera measurements](reference/camera-detection.json) and runs offline on the CPU.

```bash
python -m pip install '.[convert]'
python examples/trajectory_lab.py lab25
robodatakit perception-study lab25/dataset \
  --calibration reference/camera-detection.json --output lab26
```

Open `lab26/report.html`. Select episode 48 and move to frame 88. Toggle each box to see the small difference in its left edge. Filter by missed detections to see where the detector loses enough visual evidence to reject a box. The delay selector changes the closed-loop results below the image. The recorded image stays fixed so that its measurement remains comparable.

## How often does a camera detector miss a person?

A person who appears in ten frames contributes ten opportunities for detection. We use [two annotated recordings from the 2015 Multiple Object Tracking benchmark (MOT15)](https://motchallenge.net/data/MOT15/). Both contain several pedestrians. The annotations identify each person across frames, so we can distinguish an isolated miss from a sustained interruption.

The [camera adapter](robodatakit/perception_camera.py) runs [TorchVision’s SSDLite320 detector with a MobileNetV3 Large backbone](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html). The backbone extracts visual features. The detection head scores candidate regions and adjusts their boundaries. The adapter verifies the local checkpoint, loads its tensors on the CPU and switches the network to evaluation mode. It scales red, green and blue (RGB) values to the interval from zero to one, moves the channel dimension first and retains the model’s person detections.

Each prediction contains four box coordinates and a score. To compare boxes, divide the area of their intersection by the area of their union. This **intersection over union (IoU)** equals one for identical boxes. The [matcher](robodatakit/perception_metrics.py) processes predictions above or at the score threshold in descending score order. It pairs each with the remaining annotation of highest IoU if that overlap reaches 0.50. Input order resolves ties.

A pair counts as a true positive (TP). Each remaining prediction, including a duplicate, counts as a false positive (FP). Each unmatched annotation counts as a false negative (FN). A frame with no people can still contribute false positives. Precision measures how many retained predictions match a person. Recall measures how many annotated people the detector finds.

$$
\mathrm{precision}=\frac{TP}{TP+FP},\qquad
\mathrm{recall}=\frac{TP}{TP+FN},\qquad
F_1=\frac{2TP}{2TP+FP+FN}.
$$

We choose a score threshold on TUD-Campus by maximizing the harmonic mean of precision and recall, $F_1$, over nine thresholds from 0.1 through 0.9. The higher threshold wins a tie. The best threshold is **0.2**. We freeze it before evaluating TUD-Stadtmitte.

| Recording | Frames | Annotated boxes | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| TUD-Campus, calibration | 71 | 359 | 300 | 48 | 59 | 86.21% | 83.57% |
| TUD-Stadtmitte, held out | 179 | 1,156 | 918 | 75 | 238 | 92.45% | 79.41% |

The 238 misses on the second recording form 23 runs. The longest lasts 45 frames, or 1.8 seconds at 25 frames per second. A run continues only on consecutive frame numbers for the same annotated identity in the same sequence. A gap in annotation ends the run. The identity belongs to the scoring procedure. The detector receives only the image.

### Repeat the camera measurements

The recordings come from TUD-Campus (Andriluka et al., 2008) and TUD-Stadtmitte (Andriluka et al., 2010). Review the [MOT15 data terms and original source credits](https://motchallenge.net/data/MOT15/) before downloading. The repository stores the measurements and file digests. The videos, annotations and model weights stay local.

```bash
python -m pip install '.[vision]'
mkdir lab26-camera
curl -fL https://motchallenge.net/data/MOT15Labels.zip -o lab26-camera/MOT15Labels.zip
for scene in TUD-Campus TUD-Stadtmitte
do
  curl -fL "https://motchallenge.net/sequenceVideos/$scene-raw.mp4" \
    -o "lab26-camera/$scene-raw.mp4"
done
curl -fL https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth \
  -o lab26-camera/ssdlite.pth
python examples/camera_lab.py lab26-camera \
  --weights lab26-camera/ssdlite.pth --output lab26-camera/benchmark.json
```

The [experiment](examples/camera_lab.py) checks the input digests, frame dimensions and time stamps. It converts the annotations from one-based origins and sizes to zero-based box edges. After five warm-up calls on each sequence, the timer covers tensor conversion, inference and person filtering. Video decoding precedes the timer. One CPU thread on an Arm-based Mac produced the following [reference measurements](reference/camera-detection.json).

| Recording | Median | 95th percentile |
|---|---:|---:|
| TUD-Campus | 29.62 ms | 31.98 ms |
| TUD-Stadtmitte | 29.81 ms | 32.52 ms |

The simulation rounds the calibration sequence’s 95th percentile up to **32 ms**. Passing the saved reference keeps this delay fixed across machines. To use a local measurement, supply `--calibration lab26-camera/benchmark.json` and choose a new output directory.

### Substitute a detector or a recording

For a local video, supply one list of annotations per decoded frame in `labels.json`. Each entry has an integer `id` and a `box` in left, top, right, bottom order. Use an empty list for a frame with no people. The reader checks that the frame and label counts agree.

```bash
robodatakit perception-camera clip.mp4 --labels labels.json \
  --weights lab26-camera/ssdlite.pth --score-threshold 0.2 --output detected.json
```

To replace the network, pass any callable that maps one RGB image to a list of scored boxes. The [sequence reader](robodatakit/perception_camera.py) attaches annotations after inference. The same matcher then scores every model.

```python
from robodatakit.perception_camera import SSDLite, detect_sequence
from robodatakit.perception_metrics import evaluate_frames

def score_clip(images, labels, detector):
    frames, timing = detect_sequence(detector, images, labels, sequence="crossing")
    result = evaluate_frames(frames, score_threshold=0.2, iou_threshold=0.5)
    return result["summary"], timing

detector = SSDLite("lab26-camera/ssdlite.pth")
```

To evaluate saved detections, place the `observations` array from `detected.json` in `frames.json`. The following one-frame example contains two predictions for one person. The second prediction counts as a duplicate at a threshold of 0.5.

```json
[
  {
    "sequence": "crossing",
    "frame": 0,
    "truth": [{"id": 7, "box": [10, 20, 60, 110]}],
    "predictions": [
      {"score": 0.91, "box": [11, 20, 60, 110]},
      {"score": 0.61, "box": [12, 20, 61, 110]}
    ]
  }
]
```

```bash
robodatakit perception-score frames.json --score-threshold 0.5 --output scores.json
```

The camera labels establish which boxes match. To assess whether a matched box gives the robot the right heading and distance, we also need a physical reference.

## How accurately does the robot locate a person?

The [training corpus](docs/trajectory-data-card.md) contains four paths. The 48 training episodes span three paths. The remaining 16 cover every variant of the fourth. The [study](robodatakit/perception_study.py) validates the dataset and its source traces before fitting a detector on the training split.

For each episode, [`fixed_views`](robodatakit/perception_replay.py) replays recorded commands to recover the robot pose at each exposure. It reads the stored RGB image for each distinct packet that reached a decision. It skips repeated, absent and masked packets. An available image with no visible person still enters the score. This separates a detector miss from a camera outage.

A simulated frame depicts landmarks. The reference box encloses the visible landmarks with a 1.5-pixel margin on each side at 160 × 120 resolution. The physical reference uses the displacement from the robot to the person **at exposure**. Its length is the range. Its direction relative to the robot’s heading is the bearing. Measuring either at command application would mix motion during inference into the visual error.

### Estimate bearing and range from pixels

The [pixel detector](robodatakit/perception_pixels.py) learns which colors belong to the rendered person. It keeps the four most significant bits of each color channel, yielding 4,096 possible colors. A color belongs to the foreground if at least 80% of its training occurrences fall inside a labeled box. At inference, the outermost foreground pixels define a single box.

Let $m$ be its horizontal midpoint, $w$ its width, $f$ the focal length in pixels, $c$ the horizontal image center and $p$ the measured camera pan. The image coordinate increases to the right. Positive bearing points left. The robot converts the ray through the box center into a direction relative to its base.

$$
\hat\theta=\operatorname{wrap}\left(p+\operatorname{atan2}(c-m,f)\right).
$$

A segment projects to a wider span as it moves away from the optical axis. The derivative of the tangent in the pinhole projection explains the factor $1+((m-c)/f)^2$. Removing the two margins and dividing by this factor gives an approximate central span $s$ in pixels.

$$
s=\frac{w-3}{1+((m-c)/f)^2},\qquad
W=\operatorname{median}_{i}\frac{s_i(r_i-o)}{f},\qquad
\hat r=o+\frac{fW}{s}.
$$

Here $o$ is the forward camera offset and $r_i$ is the labeled training range. Boxes clear of the horizontal image boundaries yield an effective width $W$ of 0.579 m. The camera has $f=110$ pixels, $c=80$ pixels and $o=0.06$ m. A nonpositive span yields no prediction. For other spans the score is $\min(1,s/s_{10})$, where $s_{10}=22.32$ pixels is the tenth percentile of training spans. We retain scores of at least 0.5. This score measures visible width and has its own threshold, separate from the neural detector’s confidence.

For frame 88, $m=15.5$ and $w=30$. Substitution gives $s\approx20.1$ pixels and $\hat r\approx3.23$ m. A large overlap with the visible reference box cannot establish that the full width was visible.

### Measure errors only where a reference exists

The held-out episodes contain **2,444** scored views. Nine have no visible target. The pixel detector matches 2,203 of 2,435 reference boxes, misses 232 and produces zero extra boxes. Recall is 90.47%. We report physical errors for the 2,203 matches together with that coverage.

For each match, subtract the reference from the prediction. Wrap angular differences into $[-180°,180°)$ so that crossing the angle boundary by two degrees contributes two degrees of absolute error. Store each bearing in radians as `bearing_rad` and each distance in meters as `range_m` in both `truth` and `predictions`. Each statistic uses pairs with both values present. An empty sample has count zero and `null` errors, as in the two camera recordings.

| Estimate | Signed mean | Mean absolute error | Root mean square error | 95th percentile of absolute error |
|---|---:|---:|---:|---:|
| Bearing | +0.059° | 0.298° | 0.527° | 1.082° |
| Range | +5.05 cm | 6.38 cm | 21.00 cm | 14.04 cm |

The signed mean reveals a tendency to overestimate distance. Squaring the errors before averaging gives large misses more influence. The difference between 6.38 cm and 21.00 cm motivates inspecting frames like the one at the start of this chapter. To find them, sort the matched pairs in `report.json` by absolute range error.

## Which errors reach the controller?

Once the robot changes course, the archived next image belongs to a different trajectory. [`Case`](robodatakit/perception_replay.py) carries the scene, camera, gait, controller and timing into a new run. Every run uses the [recovery policy](robodatakit/scenario.py). The simulator renders observations from the current trajectory. The [scheduler](robodatakit/scenario_async.py) selects only delivered packets and accounts for inference time before applying commands. Reusing a selected packet also reuses its detections.

The tracker needs a color detection to start a track. A depth reading can sustain an existing track. After three consecutive decisions without a usable range the tracker drops the target. The policy approaches an active target, waits briefly after a loss and then searches.

In case 6, the pursuit controller follows the clean path with synchronous delivery and zero inference delay. The unmodified robot stops 1.067 m away. The [interventions](robodatakit/perception_study.py) change one input at a time.

| Intervention | Observed consequence |
|---|---|
| Suppress packet 0 | The first action changes from `approach` to `wander`. The robot later finds the person and completes the approach. |
| Suppress packet 15 at one second | Depth sustains the track. The entire action sequence stays the same. |
| Add 5° to every estimated bearing | The robot completes the approach at 1.079 m. |
| Add 15 cm to every estimated range | The robot believes the person is farther away and stops too close, at 0.920 m. |
| Insert a high-confidence false box at 0.95 m in the first six images | The tracker accepts six near readings and the robot stops with the person still 3.60 m away. |

A **verified arrival** requires six distinct near readings and an actual separation of 1.10 ± 0.10 m at all six command applications. A **false stop** occurs when the readings confirm arrival but the physical check fails. A run can also reach its time limit without stopping. These definitions explain why a false box and a false stop have different counts.

## How does inference time interact with missed detections?

The consecutive misses in camera footage suggest that a person who disappears in one frame may remain difficult to detect in the next. We estimate this dependence on TUD-Campus alone. The [two-state model](robodatakit/perception_study.py) begins with miss probability $59/359$. For consecutive annotations of one person we count which outcome follows a hit or a miss.

| Previous state | Next hit | Next miss | Probability of a miss on the next frame |
|---|---:|---:|---:|
| Hit | 277 | 16 | 16 / 293 = 5.46% |
| Miss | 17 | 41 | 41 / 58 = 70.69% |

We sample the states at 25 Hz. A simulated camera running at $h$ Hz uses state $\lfloor25k/h\rfloor$ for packet $k$. Each seed therefore assigns misses by exposure time, even when a busy policy skips decisions. A miss suppresses the pixel detector’s output. This **surrogate** transfers the measured persistence of misses to the rendered scene. The false boxes in case 6 form a separate, deliberately injected test.

### Pair the trials

Replacing the inference delay makes two of the original timing profiles identical. The 16 source episodes reduce to 12 distinct cases across two controllers, two outage conditions and three remaining timing profiles. The [timing profiles](examples/latency_profiles.json) retain the standard schedule, a 100 ms command delay and a mixed sensor pipeline.

At each delay we run the v2.4 landmark estimator once per case, the pixel detector once per case and the pixel detector with four miss schedules per case. The same seeds (26 through 29) pair the schedules across delays. This yields $3\times12\times(1+1+4)=216$ approaches on one held-out path. The five interventions above remain separate.

A **loss** is an active track becoming inactive at a completed inference. Recovery time runs to the next completed inference with a track. The last column counts events still open when the run ends. The table reports event counts alongside counts of successful runs because a single run can lose the target several times.

| Visual input | Delay | Verified arrivals | False stops | Losses | Recovered within 1 s | Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| Landmarks | 0 ms | 11/12 | 1 | 8 | 4 | 0 |
| Pixels | 0 ms | 10/12 | 2 | 8 | 4 | 0 |
| Pixels with sampled misses | 0 ms | 35/48 | 12 | 39 | 19 | 1 |
| Landmarks | 32 ms | 11/12 | 1 | 8 | 4 | 0 |
| Pixels | 32 ms | 10/12 | 2 | 8 | 4 | 0 |
| Pixels with sampled misses | 32 ms | 35/48 | 12 | 40 | 21 | 1 |
| Landmarks | 100 ms | 12/12 | 0 | 6 | 0 | 0 |
| Pixels | 100 ms | 11/12 | 1 | 6 | 0 | 0 |
| Pixels with sampled misses | 100 ms | 44/48 | 4 | 24 | 0 | 0 |

At 32 ms, adding sampled misses changes five verified pixel approaches into failures across the four schedules. No paired run changes from failure to success. Moving from zero to 32 ms leaves the total number of verified arrivals unchanged while the number of losses increases from 39 to 40.

At 100 ms, **11 paired runs gain a verified arrival and two lose one** relative to zero delay under the same miss schedules. At 15 decisions per second, a new opportunity arrives every 66.7 ms. The occupied policy skips 5,040 opportunities across these 48 runs. Three consecutive missing readings now span more time. A short outage can end before the tracker reaches its loss threshold. Meanwhile, none of the 24 losses recover within one second. The result depends on the decision clock and the tracker’s three-decision rule. A useful follow-up would hold the loss timeout fixed in seconds as inference time changes.

## Trace a result back to its inputs

The [reference summary](reference/perception-study.json) stores the pooled errors, paired changes and five interventions. The full report adds the training episode indices, detector parameters, individual images and run paths. Each compressed run records packet choices, decisions, skipped opportunities and track changes. The following example checks the 100 ms comparison directly.

```python
import gzip
import json
from pathlib import Path

root = Path("lab26")
report = json.loads((root / "report.json").read_text())
runs = [r for r in report["runs"] if r["method"] == "surrogate" and r["inference_ms"] == 100]
assert len(runs) == 48
assert sum(r["change_from_zero"] == 1 for r in runs) == 11
assert sum(r["change_from_zero"] == -1 for r in runs) == 2
changed = next(r for r in runs if r["change_from_zero"] == -1)
with gzip.open(root / changed["path"], "rt") as stream:
    trace = json.load(stream)
print(changed["case"], changed["seed"], trace["events"])
```

Use `--delays-ms 0 32 66 67 100` to examine the boundary around one decision interval. Include zero for pairing. Omitting `--calibration` runs just the landmark and pixel estimators. Each study writes to a new directory outside the dataset.

When two people appear together, even an accurate estimate of distance can send the robot to the wrong person. The [tracking experiment](IDENTITY.md) keeps the camera detections fixed and tests how the robot carries an identity across frames.

[Training data](TRAJECTORIES.md) · [Sensor timing](LATENCY.md) · [Guide](GUIDE.md) · [Commands](docs/README.md)
