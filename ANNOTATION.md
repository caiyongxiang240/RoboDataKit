# RoboDataKit v1.3 · The gripper is still raised. Where is the cube?

The [previous chapter](INTEROP.md) matched two camera images to each command. Now repeat the same motion twice. The gripper moves down and to the right toward an orange cube, closes its fingers, rises 100 millimeters and stops. The position, jaw opening and command traces match exactly. Judging by the curves alone, the grasps appear equally successful.

Open the side view of the second grasp and pause at frame 34. The cube is back on the table. Below the image, the model has written `gripper holds cube`. Which evidence reveals where its account went wrong?

![Review at frame 34. The target box lies on the table below the raised gripper. The panel on the right allows the reviewer to edit phase boundaries.](docs/annotation-review.png)

This chapter uses a **vision-language model (VLM)** to describe the recording and then locate the object named in that description. Comparing its object locations, the gripper motion and the original images on one timeline lets us answer three distinct questions. What was the intended task? How far did the gripper progress? What happened to the object?

## 1. Reproduce the disagreement

The task is to pick up the orange cube and retain it until the recording ends. The [example script](examples/make_annotation_demo.py) renders a side view and an oblique overhead view from a scripted trajectory. Episodes 0 and 1 each contain 40 frames at 10 frames per second. The index F34 denotes frame 34, counted from zero, or 3.4 seconds into the episode.

From the repository root, use Python 3.12 to install dependencies for LeRobot tables and video, generate the recordings and replay the bundled model responses. If you already have an active project environment, skip the first two lines.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[convert]"
python -m pip check
python examples/make_annotation_demo.py lab13
robodatakit check lab13/robot
robodatakit annotate lab13/robot --episode 0 --fixture --output lab13/ep0
robodatakit annotate lab13/robot --episode 1 --fixture --output lab13/ep1
```

Open `lab13/ep1/review.html` in a browser. Select **F29** and then **F34**. The teal box moves while the gripper stays at the same height. Select **Action phases** on the right to reproduce the image above. Repeat the comparison in `lab13/ep0/review.html`. Here the cube remains between the fingers.

The `--fixture` option applies only to this two-camera example. It reads the [recorded local model responses and boxes](robodatakit/annotation_fixture.json), then repeats frame selection, phase segmentation, outcome assessment and report generation. Section 3 covers live inference on the same videos. Both paths produce a provisional `draft.json` and an offline `review.html` containing previews of every frame.

First verify that both motions are identical. You can run each Python example independently from the repository root.

```python
from robodatakit.replay import build_replay

a, b = [build_replay("lab13/robot", i, review_config={}) for i in (0, 1)]
for field in ("times", "q", "u"):
    assert a[field] == b[field]
print(b["axes"])   # ['x_mm', 'z_mm', 'gap_mm']
print(b["q"][34])  # [0.0, 100.0, 52.0]
```

The variable `q` holds measured states and `u` holds commands. The three state channels are horizontal position, height and jaw width in millimeters. In the second episode the cube starts slipping at F29 and returns to the table at F34. The script stores the reference boundaries and outcomes outside the recording directory in `lab13/reference.json`. Annotation reads only `lab13/robot`. Section 6 introduces the reference values for evaluation.

## 2. Select eight informative frames from forty

Each instant has two images. Picking the eight largest changes independently in each view could place images hundreds of milliseconds apart in the same column. Following [synchronized replay](REPLAY.md), we first use each video's presentation timestamps (PTS) to find the views corresponding to one command. Selection then operates on complete groups of views.

In the second episode, F34 occurs at 3.4 seconds locally and 7.4 seconds in the shared video file. The program retains both times. Gaps, missing images, invalid timestamps or repeated use of the same timestamp stop processing. Check [format conversion and alignment](INTEROP.md) before continuing. Playback times locate images, while device delay requires acquisition times.

### 2.1 Combine image changes and robot motion

Resize each image to a $32 \times 32$ thumbnail with red, green and blue channels. Let $I_{i,c}$ denote the thumbnail from camera $c$ at frame $i$. Compute its mean absolute pixel difference from the preceding frame and take the maximum across cameras. A static background in one camera then cannot dilute a slip visible in the other.

$$
d_i=\max_c \operatorname{mean}\left|I_{i,c}-I_{i-1,c}\right|,\qquad
V_i=\frac{d_i}{\max_j d_j}.
$$

If every image is stationary, set $V_i=0$. Convert pixels to signed integers before subtracting so a change from light to dark retains its sign.

State and command channels also have different ranges. Denote their combined values by $x$. Divide each adjacent change by that channel's range within the recording and omit constant channels.

$$
M_i=\max_k\frac{|x_{i,k}-x_{i-1,k}|}{\max_j x_{j,k}-\min_j x_{j,k}},
\qquad S_i=\frac{V_i+M_i}{2}.
$$

Both components are zero for the first frame, which has no predecessor. The combined score $S_i$ ranks frames only within one episode. A sudden lighting change can score highly, so a high score alone cannot establish an anomaly.

### 2.2 Reserve samples for quiet intervals

[`select_keyframes`](robodatakit/keyframes.py) retains the first and last frames. Given a budget $K$, it allocates at most $\lceil(K-2)/2\rceil$ additional positions to peaks. Candidates must exceed the median adjacent change score. The algorithm considers them in descending order of $S_i$ and requires a minimum separation from selected times equal to the duration divided by $2(K-1)$.

Fill the remaining positions one at a time. Choose the frame farthest from its closest selected time, breaking ties in favor of the earlier frame. This uses the [farthest-point sampling rule from v0.8](CURATION.md) with distances in seconds. When the budget permits, retain every frame.

```python
from robodatakit.keyframes import select_keyframes
from robodatakit.replay import build_replay

data = build_replay("lab13/robot", 1, review_config={})
keys = select_keyframes(data, budget=8)
for k in keys:
    print(k["frame"], k["reason"], round(k["visual"], 3), round(k["motion"], 3))
assert [k["frame"] for k in keys] == [0, 4, 7, 14, 20, 29, 34, 39]
```

| Selection criterion | Frame indices | Evidence in this recording |
|---|---|---|
| Endpoints | 0, 39 | Initial and final cube locations |
| Large changes | 4, 7, 20 | Approach and lift |
| Temporal coverage | 14, 29, 34 | Closing fingers, onset of the slip and the empty gripper after the cube lands |

Both F29 and F34 have motion scores of zero. Temporal coverage selects both. Sampling only large movements would miss the images needed to explain the failure.

## 3. Ask two independently verifiable questions

### 3.1 What task does the recording show?

A visual encoder divides images into patches and extracts vectors describing shape, color and relative location. A projection layer maps these vectors into the language model's representation. Each generated token can depend on images, frame indices, the prompt and preceding tokens. Without explicit grouping by time, the model might interpret a change in viewpoint as motion.

[`request_body`](robodatakit/vlm.py) therefore presents groups in chronological order. Each group starts with the frame index and time in seconds and pairs every camera name with its image. The request ends with joint readings and axis names for the selected times. The original task name, episode identifier and reference answers remain in local records.

```python
from robodatakit.keyframes import select_keyframes
from robodatakit.replay import build_replay
from robodatakit.vlm import request_body

data = build_replay("lab13/robot", 1, review_config={})
body = request_body(data, select_keyframes(data), "qwen3-vl-2b")
content = body["messages"][0]["content"]
assert sum(p["type"] == "image_url" for p in content) == 16
print([p.get("text", "JPEG") for p in content[1:6]])
print(body["response_format"]["json_schema"]["schema"]["required"])
# ['task', 'target', 'F0', 'F4', 'F7', 'F14', 'F20', 'F29', 'F34', 'F39']
```

A JSON Schema specifies the response. The `task` field contains one sentence and `target` names the object to locate next. Each frame has four fields. The `note` records visible evidence, `object` describes the target state, `phase` describes the gripper motion and `anomaly` flags suspicious behavior. [`observations`](robodatakit/annotation_labels.py) validates keys, allowed values and frame indices. A missing or extra frame or a duplicate key stops annotation.

This check prevents an answer for F34 from being assigned to F39. Determining whether the answer agrees with the image requires a second question.

### 3.2 Where is the object in the description?

The first inference for both recordings returns `pick up an orange cube` and the target name `orange cube`. For F34 of the second grasp, the response reads as follows.

```json
{
  "note": "gripper holds cube",
  "object": "held",
  "phase": "hold",
  "anomaly": "none"
}
```

Give the same model the target name and one side image and ask only where the cube is. The [localization request](robodatakit/vlm.py) omits the earlier phase prediction. The model returns a rectangle in left, top, right, bottom order. The origin is the upper left and both axes run from 0 to 1000. The model may return a null value if the object is invisible. Out-of-bounds, reversed or nonfinite coordinates fail validation.

```python
import json
from pathlib import Path

for ep in (0, 1):
    draft = json.loads(Path(f"lab13/ep{ep}/draft.json").read_text())
    print(ep, draft["target"])
    for row in draft["observations"]:
        if row["frame"] in (0, 29, 34, 39):
            print(row["frame"], row["object"], row["box"])
```

At F34 in the second grasp the box is `[450, 575, 625, 875]`. Its lower edge lies near the bottom of the image. Toggle **Show model boxes** to inspect how closely the rectangle tracks the cube. The same model answers both questions and can also misplace the box. The review page retains both original views for inspection.

### 3.3 Run the model locally

Readers using the bundled responses can proceed to Section 4. To repeat inference, install [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) and put the extracted `llama-server` executable on your path. The example uses [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) with [pinned weights](https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/tree/ea6a11058182570be6436b9a2e4ee7f7b49f908d). The first file contains the language model and the second supplies the image encoder and projection weights.

In one terminal, download the two files and start the server. It listens only on the local machine. Use the same port for the client.

```bash
mkdir -p lab13/models
base=https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/ea6a11058182570be6436b9a2e4ee7f7b49f908d
for name in Qwen3-VL-2B-Instruct-Q8_0.gguf mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf; do
  curl -fL --retry 2 "$base/$name" -o "lab13/models/$name"
done
llama-server --host 127.0.0.1 --port 18313 \
  -m lab13/models/Qwen3-VL-2B-Instruct-Q8_0.gguf \
  --mmproj lab13/models/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf \
  --alias qwen3-vl-2b --ctx-size 12288 --parallel 1
```

Once the model loads, open a second terminal in the repository and activate the same environment.

```bash
source .venv/bin/activate
for ep in 0 1; do
  robodatakit annotate lab13/robot --episode "$ep" \
    --model qwen3-vl-2b --port 18313 --budget 8 \
    --side-camera observation.images.side --axes z_mm gap_mm \
    --output "lab13/live$ep"
done
```

Each episode requires one sequence request and eight individual localization requests. The `--side-camera` option identifies the fixed side view. The `--axes` option specifies the height and jaw-width channels in that order. The next section explains how these inputs affect the result. Press Ctrl+C in the server terminal when finished.

The [client](robodatakit/vlm.py) connects only to `/v1/chat/completions` at `127.0.0.1` and refuses redirects. An alternative server must support multiple images, structured responses and the same coordinate convention. An unavailable server, truncated answer or invalid response structure raises an error. The `backend` field distinguishes `local` inference from `fixture` replay. Model weights and runtime differences can change the text and coordinates. Subsequent measurements use the bundled responses.

## 4. Reconstruct continuous motion from eight observations

### 4.1 Separate the gripper phase from the object state

In the response for F34, `hold` describes the correct gripper posture. The label `held` claims that the cube remains between the fingers. That claim needs correction. Separate fields let a reviewer revise either judgment independently.

| Quantity | Allowed values | Question |
|---|---|---|
| Gripper `phase` | `approach`, `close`, `lift`, `hold`, `release`, `retreat`, `unknown` | What movement is the gripper performing? |
| Target `object` | `supported`, `held`, `falling`, `obscured` | Is the object resting on a surface, in the grasp, falling or hidden? |

Measured height and opening width provide an additional check on the predicted phase. In this example increasing `z_mm` means upward motion and increasing `gap_mm` means opening. [`pose_phases`](robodatakit/annotation_labels.py) uses 1% of each channel's range as its change threshold and considers jaw motion before height.

1. If the change in jaw width exceeds its threshold, a decrease indicates closing and an increase indicates release.
2. If width is stable and height changes beyond its threshold, upward motion indicates a lift and downward motion an approach.
3. If both axes are stable, height exceeds the midpoint of its range and the opening is near its minimum, the phase is a hold.
4. Other instants retain the model prediction. Omitting `--axes` leaves all phases to the model.

These rules assume a downward approach and a vertical lift. For a robot reporting joint angles, compute end-effector height from its kinematics first or omit these options. A positive joint rotation need not raise the end effector.

```python
import json
from pathlib import Path
from robodatakit.annotation_labels import pose_phases
from robodatakit.replay import build_replay

d = json.loads(Path("lab13/ep1/draft.json").read_text())
data = build_replay("lab13/robot", 1, review_config={})
hints = pose_phases(data, d["axes"])
for row in d["observations"]:
    i = row["frame"]
    print(i, row["phase"], hints.get(i, row["phase"]))
# At F14 the model predicts hold, but the narrowing gap gives close.
# At F20 the model predicts release, but the stable gap and rising height give lift.
```

### 4.2 Locate the phase boundary

At F7 the gripper is approaching. At F14 it is already partway through closing. The transition lies somewhere between them. To initialize labels for every frame, [`_timeline`](robodatakit/annotation_labels.py) assigns the nearest keyframe in time and merges adjacent identical phases. A new phase starts at the first frame strictly after the midpoint between samples. A tie belongs to the earlier phase.

```python
from bisect import bisect_right
import json
from pathlib import Path

d = json.loads(Path("lab13/ep1/draft.json").read_text())
t = d["times"]
print(bisect_right(t, (t[7] + t[14]) / 2))  # 11
print(d["labels"]["phases"])
```

| Phase | Draft frames, inclusive | Scripted reference | Start error |
|---|---:|---:|---:|
| Approach | 0–10 | 0–9 | 0 |
| Close | 11–16 | 10–15 | 1 frame late |
| Lift | 17–24 | 16–25 | 1 frame late |
| Hold | 25–39 | 26–39 | 1 frame early |

The implementation uses the original timestamps. The midpoint between F14 and F20 is approximately 1.699999988 seconds, while F17 occurs at approximately 1.700000048 seconds. Both display as 1.7 seconds, yet F17 falls strictly after the midpoint. Retaining the source clock preserves this boundary.

## 5. Determine grasp outcome from object position

### 5.1 Define success before assigning labels

The gripper holds its posture. Does it still hold the object? For this vertical lift we assume a fixed side camera, an object initially on the table and little variation in depth. Let $b_i$ denote the vertical coordinate of the lower box edge in the side view. Image coordinates increase downward, so upward displacement is

$$
h_i=b_0-b_i.
$$

Displacement is measured in thousandths of the image height. Converting it to millimeters requires calibration and depth. Using the F0 coordinate of 888 as the baseline yields the following measurements.

| Episode | F29 lower edge / rise | F34 lower edge / rise | F39 lower edge / rise |
|---|---|---|---|
| 0 | 480 / 408 | 480 / 408 | 480 / 408 |
| 1 | 500 / 388 | 875 / 13 | 875 / 13 |

[`_result`](robodatakit/annotation_labels.py) treats a rise of at least 120 as clearly elevated and a distance of at most 60 from the initial height as near the table. The intermediate range remains ambiguous. These thresholds correspond to 12% and 6% of the image height for this fixed camera. Before transferring them, check perspective, box jitter and occlusion against manually labeled examples from the new viewpoint.

Work backward from the last frame until the final interval covers at least 0.2 seconds. Reserve the first frame for the baseline. Here F34 through F39 span 0.5 seconds. With denser samples every 0.1 seconds the algorithm includes enough preceding points to cover the interval and tests every sample within it.

- **Success** requires a consistently elevated object, a held label and no anomaly at each sampled time in the final window. The gripper must lift or hold, finish in a hold and show no measured release during the window.
- **Failure** can follow an elevated grasp when the target returns near the table as the gripper continues lifting or holding without a release. A second case occurs when the target never appears elevated, remains near the table and the model identifies a missed grasp at the end with no measured release.
- **Unknown** covers a missing fixed side view, an unclear initial reference, incomplete final localization, occlusion or any observations insufficient to establish either outcome.

When the text and boxes disagree, recompute the result to isolate the evidence. The next example reproduces the slip and then simulates an occluded final target. Both changes use in-memory copies.

```python
import json
from pathlib import Path
from robodatakit.annotation_labels import pose_phases, propose
from robodatakit.replay import build_replay

d = json.loads(Path("lab13/ep1/draft.json").read_text())
data = build_replay("lab13/robot", 1, review_config={})
hints = pose_phases(data, d["axes"])
rows = d["observations"]
task = d["labels"]["task"]
print(propose(task, rows, d["times"], hints)["outcome"])  # failure
rows[-1]["box"] = None
print(propose(task, rows, d["times"], hints)["outcome"])  # unknown
```

### 5.2 Why mark a slip as an interval?

The cube appears elevated at F29 and back on the table at F34. The intervening frames have no individual localization results. The program therefore proposes the inclusive interval **F29–F34** for review. Its agreement with the scripted interval does not establish the precise instant when the cube separated from the fingers.

[`_flags`](robodatakit/annotation_labels.py) also gathers anomalies proposed directly by the model. It merges adjacent samples with the same anomaly into an interval and retains isolated hits as points. An existing slip that overlaps a slip inferred from position prevents duplicate proposals.

| Candidate | Visual evidence to inspect | Possible alternative |
|---|---|---|
| `slip` | The target moves down relative to closed fingers | Intentional placement |
| `miss` | The fingers close while the target remains on its support | Contact before lifting |
| `collision` | Unexpected contact or movement of an obstacle | Intended contact with the target |
| `stall` | The arm appears obstructed despite a movement command | A deliberate pause |
| `other` | Another visible anomaly identified in the model's explanation | A change of view or occlusion |

Opening the fingers between F29 and F34 would offer another explanation for the cube's return to the table. When jaw width is available, the program checks every intermediate frame for a release. Introduce a release in the full observation sequence to verify that the rule withdraws the slip judgment.

```python
import json
from pathlib import Path
from robodatakit.annotation_labels import pose_phases, propose
from robodatakit.replay import build_replay

d = json.loads(Path("lab13/ep1/draft.json").read_text())
hints = pose_phases(build_replay("lab13/robot", 1, review_config={}), d["axes"])
hints[31] = "release"
result = propose(d["labels"]["task"], d["observations"], d["times"], hints)
assert result["outcome"] == "unknown" and result["anomalies"] == []
```

This counterexample also illustrates why the task matters. If the goal is to place a brick in a box, ending with an empty gripper may be correct. Assessing placement requires a defined container region and a check of the landing point. For now, review the evidence for the vertical lift.

## 6. Review the draft and measure the corrections

### 6.1 Complete a review

Open `lab13/ep1/review.html`. The page uses [synchronized replay and provenance checks from v0.4](REVIEW.md) to support a review of the semantic labels for one episode. Press Space to play or pause and use the arrow keys to move one frame at a time.

1. Read **Task and outcome**. A more precise description is "Pick up the orange cube and hold it until the recording ends." Check the outcome, evidence frames and rationale. Add the current frame as evidence if the model omitted an important instant.
2. Select the slip at F29–F34. Compare the side and overhead views throughout the interval. Under **Anomalies**, adjust the interval or add and remove candidates. The thumbnails retain the original judgments for comparison.
3. Open **Action phases** and expand **Compare measured states and commands at this frame**. Compare jaw width at F9 and F10, height at F15 and F16, and motion at F25 and F26. Change the starts of closing, lifting and holding to **10, 16 and 26** respectively. Press Enter after each edit.
4. Enter the reviewer's name or identifier and explain the edits in the notes. Choose **Approve edits**, then **Export JSON**. Save the download as `lab13/review.json`. Import it into the same page to continue later. Export before closing the page.

Choose **Accept draft** when the original labels are correct. If the entire recording is obscured, explain why and choose **Reject draft**. An unknown outcome can coexist with accurate phase labels. Rejecting the draft excludes all labels from the final output.

```bash
robodatakit finalize-annotation lab13/robot \
  --draft lab13/ep1/draft.json --review lab13/review.json \
  --output lab13/final.json
robodatakit annotation-stats lab13/final.json
```

[`finalize`](robodatakit/annotation.py) checks the draft digest and identifier, original video and state sequence, camera timing and any existing source-frame mapping. It rejects reviews for a different recording and edited labels marked as accepted without changes. For accepted or edited drafts, `final.json` stores the reviewed labels, provenance, reviewer, notes and comparison. Rejection produces null `labels` and `comparison`.

The original demonstration and `draft.json` remain unchanged. These behavioral candidates cannot directly drive the [v0.5 trimming command](CLEAN.md). A slip may be valuable training material for a recovery policy.

### 6.2 Measure the effect of three one-frame errors

Compare the draft with the scripted reference directly. This test works without a browser review. It evaluates the complete draft including optional state corrections and temporal interpolation. The original model responses remain available under `observations`.

```python
import json
from pathlib import Path
from robodatakit.annotation_metrics import compare_labels

root = Path("lab13")
reference = json.loads((root / "reference.json").read_text())
for ref in reference["episodes"]:
    d = json.loads((root / f"ep{ref['episode']}/draft.json").read_text())
    result = compare_labels(d["labels"], ref, d["times"])
    print(ref["episode"], result)
    assert result["matching_frames"] == 37
    assert result["matched"] == 3 and result["outcome_agreement"]
    assert abs(result["boundary_mae_s"] - 0.1) < 1e-6
```

[`compare_labels`](robodatakit/annotation_metrics.py) first expands phases to individual frames. Each episode matches the script on 37 frames, giving **74/80 correct phase labels, or 92.5%**. The disagreements occur at F10, F16 and F25. Both grasp outcomes match the script. The two episodes share the same motion and serve as a pipeline check. Estimating physical grasp classification accuracy would require independent real recordings.

A boundary comparison must identify which transition to match. For example, a retry can produce two approach-to-close transitions. [`_align`](robodatakit/annotation_metrics.py) uses dynamic programming to match transitions of the same direction one to one in temporal order. Each step can skip either boundary or match the pair. The objective first maximizes the number of matches and then minimizes total timing error. For matched pairs $P$, the mean absolute boundary error is

$$
\operatorname{MAE}=\frac{1}{|P|}\sum_{(i,j)\in P}|t_i^{\mathrm{draft}}-t_j^{\mathrm{ref}}|.
$$

Each boundary differs by about 0.1 seconds, so the mean is also **0.1 seconds**. Unmatched transitions count as `extra` or `missed`. With no matched boundaries, the error is `null`. A draft missing all phases therefore cannot receive a perfect timing score.

`annotation-stats` accepts multiple finalized files. It divides the number of edited reviews by all review decisions to obtain `edit_fraction`. With only the edited example above, this fraction is 1. Frame agreement weights frames equally, boundary error weights matched transitions equally and outcome agreement weights episodes with final labels equally. Rejections contribute only to review counts. Since reviewers see the draft, these metrics describe agreement with the reviewer. Independent assessment requires a reference prepared without seeing model predictions.

## 7. Return to frame 126 of the SO-101 recording

The [guide](GUIDE.md) opens with two motion alerts at frame 126 of an SO-101 demonstration. Compare the images surrounding that frame with the model's description. Follow the guide to download the [pinned public recording](reference/SO101-NOTICE.md), or reuse `so101-full`, and start the local server from Section 3.

```bash
robodatakit annotate so101-full --episode 1 --model qwen3-vl-2b \
  --port 18313 --output lab13/so101
```

Retain both videos. The source records joint angles and the objective is to place a brick in a box. Omit the height and opening axes and the fixed side-view test specific to vertical lifts. Retain the proposed task and phases and leave the grasp outcome `unknown`.

The run selected F0, F49, F97, F145, F177, F209, F237 and F265 from 266 frames. The model generated `pick up a red block`. Open `lab13/so101/review.html` and step from F97 toward F145 until **F126**. The overhead view shows the fingers near the brick. By F145 the side view shows the brick above the table. In the last frame it is inside a transparent box.

The source task table specifies `pink lego brick into the transparent box`. The model identifies the pickup but omits the destination and describes a different color. Restore the placement goal, check the landing point and add evidence near contact. Neither deceleration nor the word "lift" identifies the first instant of physical contact.

At F34 in the opening pair of grasps the gripper pose is identical and the cube positions differ. Keeping images, timestamps and the source of each judgment makes the discrepancy traceable. Suppose a label moves closing four frames later, so the policy practices more lifts and fewer closures. With the same number of demonstrations, will it still grasp as reliably?

[Guide](GUIDE.md) · [Cross-format conversion](INTEROP.md) · [Paired grasp experiments](STUDY.md)
