# RoboDataKit v0.4 · Locating and reviewing motion anomalies

At frame 126 in the [SO-101 replay](REPLAY.md), the gripper is closing. Its velocity falls below the negative limit while its acceleration exceeds the positive limit. Suppose a reviewer considers the closing speed normal but wants to inspect the deceleration near contact. How can the reviewer record both judgments against the same image?

RoboDataKit treats each rule occurrence as an **event**. Velocity and acceleration produce separate events even when they share a frame. The playback cursor determines which image is visible. The selected event determines which judgment and notes the reviewer edits. This separation lets the reviewer inspect surrounding footage without losing the original selection.

## 1. Review two warnings at one frame

Start with two synthetic videos that display frame numbers. Known changes in position and commands provide a check on event counts and locations. Run these commands from the repository root on macOS or Linux with new output paths.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_review_demo.py review-data
python -m robodatakit review review-data --episode 1 --trajectory examples/review_demo.json --output review.html
```

Open `review.html` and select the speed warning at frame 6 in the event list. In this chapter, F6 denotes frame 6 within the episode. Numbering starts at zero.

| Location in episode 1 | Rule | Measurement and limit | Expected behavior |
|---|---|---|---|
| F2, F9, F12 | Command jump | Y changes by +0.8, −0.8 and +0.8, with a magnitude limit of 0.5 | Separate events for different frames |
| F5, F6 | Acceleration | X reaches about +60 and −60, with a magnitude limit of 25 | Each result appears on the middle frame |
| F6 | Speed | X reaches about 7, with a magnitude limit of 4 | Two rules remain distinct at one frame |
| F14–19 | Stationary segment | Zero position range for 0.5 s | The final segment closes at the end of the file |

These rows describe seven automatic events. Mark the speed warning at F6 as **Dismissed**, then select the acceleration warning at F6. The image stays in place, but the acceleration event remains **Pending**. Select **Preview** to replay half a second on either side, then **Go to event** to return to its start.

To add an observation, select a joint, choose **+ Mark range** at F3 and **End range from F3** at F8. Enter a note and export the review as a JSON file. Open the same replay in another browser and import the file. The restored review should contain seven automatic events and one manual interval.

### Inspect the recorded grasp at F126

If the [SO-101 two-camera dataset](reference/SO101-NOTICE.md) is available, run only the second command. Open `robot-review.html`, select `gripper.pos` and seek to F126.

```bash
sh examples/fetch_so101.sh so101-full --video
python -m robodatakit review so101-full --episode 1 --trajectory examples/so101_review.json --width 512 --output robot-review.html
```

The [pinned recording](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) contains approximately 85.7 MB of video. The [example configuration](examples/so101_review.json) identifies 14 candidate events in the 266 rows of episode 1, including two stationary segments. Its thresholds use the original recording units. Section 7 returns to the two readings at F126.

## 2. Turn a scan into a review

The [trajectory detector](TRAJECTORY.md) already identifies speed, acceleration, abrupt commands and sustained pauses. A reviewer also needs the evidence for every occurrence, a link to the footage and a way to reopen previous decisions.

| Stage | Implementation | Result |
|---|---|---|
| Configure detection | `review` in `cli.py` | Thresholds and camera matching parameters |
| Collect traces and warnings | `_traces` in [`replay.py`](robodatakit/replay.py) | All measurements and rule occurrences |
| Align images | `_camera`, `_attach_review` | Images, matched times and fingerprints of source video shards |
| Create events | `prepare_review` in [`review.py`](robodatakit/review.py) | Validated frame ranges, measurements and identifiers |
| Coordinate playback | [`player.html`](robodatakit/player.html), [`review.js`](robodatakit/review.js) | Shared cursor, plot markers, event list, navigation and manual annotations |
| Save decisions | `ReviewBook` in [`review_store.js`](robodatakit/review_store.js) | Portable review snapshots |

`review.html` and `review.css` define the sidebar and controls. Use the `review` command or pass `review_config` to `build_replay` in Python. Resolve structural data errors with `check` before reviewing the affected episode.

## 3. Give each event a stable identity

### Collect measurements and warnings separately

The `check` summary retains only the first ten examples per rule. Review requires every occurrence. During scanning, `_traces` receives two streams from `TrajectoryMonitor` through the following callbacks.

```python
flags = []

def flag(rule, detail, **event):
    flags.append(dict(rule=rule, detail=detail, **event))

def collect(rule, sample, value):
    slot = sample.loc["slot"]
    if rule == "joint_speed":
        v[slot] = value.tolist()
    elif rule == "joint_acceleration":
        a[slot] = value.tolist()
    elif reviewing and rule == "action_jump":
        du[slot] = value.tolist()
```

`collect` stores signed velocity `v`, acceleration `a` and command difference `du` at their assigned positions. Velocity belongs to the right endpoint, acceleration to the middle frame and command changes to individual steps. `flag` records only threshold violations. At the end of the file, `motion.reset()` calls `IdleWindow.close()` to finalize any stationary segment that reaches the final frame.

### Map frame numbers to array positions and times

For source frames `[0, 1, 2, 4, 5]`, frame 4 occupies position 3. Reading `images[4]` would show frame 5. The following excerpt maps a record from `flags` to the correct positions.

```python
slots = {frame: i for i, frame in enumerate(data["frames"])}
left = slots[flag["frame"]]
right = slots[flag.get("end_frame", flag["frame"])]
start_s = data["times"][left]
end_s = data["times"][right]
```

A point event has identical endpoints. Intervals include both endpoints, so F14–19 includes F14 and F19. Source frame numbers identify records in the interface and export. Array positions index images and traces. Timestamps locate markers on screen. `review.py` also checks manifest consistency and rejects reversed endpoints and automatic stationary intervals spanning missing frames.

### Distinguish two rules at the same frame

Manual annotations and filters change list positions. A frame number alone cannot distinguish velocity from acceleration. The detector combines the run identifier `run_id` with the episode, endpoints and rule to form a unique automatic event identifier.

```python
event_id = f"{run_id}:{episode}:{frame}:{end_frame}:{rule}"
```

`run_id` depends on the rule version, thresholds, measurements, timestamps, channel names, camera sources and alignment. Relocating files, resizing previews or reordering cameras preserves it. Changing the camera subset, thresholds, source video content or numeric data changes the identifier. Import checks prevent applying an old decision to different evidence.

When multiple axes trigger one rule on one frame, `prepare_review` stores `axes`, `axis_names`, `values` and `limits` in axis order. The reviewer makes one decision for that event. Consecutive frames remain distinct, as do different rules at the same frame.

## 4. Show each event on video, traces and timeline

Images, traces and labels share one array position. The player waits for all cameras to decode before updating them together. An increasing request number, `ticket`, excludes stale results during rapid navigation.

### Label the video

```javascript
const active = events.filter(e => e.slot <= i && i <= e.end_slot)
```

An event's rule and status appear while position `i` lies within its endpoints. F6 can display both labels. These identify the time and channel of the event. Drawing a box around the gripper would additionally require image coordinates.

### Mark points and intervals on the plots

Each plot uses the original episode time on the horizontal axis and the selected measurement's range on the vertical axis.

```javascript
const x = left + (t - first) / (last - first) * (right - left)
const y = bottom - (value - low) / (high - low) * height
```

A shaded band marks a stationary segment on the position trace `q`. Diamonds mark signed values on `v`, `a` and `du` for speed, acceleration and command jumps respectively. Dashed lines show the positive and negative magnitude limits when visible. Selecting an event highlights its time on all four plots, with a diamond only on the affected channel and trace.

State and command vectors can differ in length or channel names. The command plot has its own axis selector. The page links selectors only when names match uniquely, avoiding accidental associations between unrelated axes with identical indices.

### Separate events on the timeline

Each rule has its own row, with diamonds for point events and bands for intervals. A decision updates the status and preserves the original rule. Close markers can overlap on screen. The pointer selects the nearest time, while the list provides direct access to every event.

## 5. Keep notes attached while replaying adjacent frames

`selectEvent(e)` pauses playback, selects the affected axis, updates the details panel and calls `seek(e.slot)`. The list, plot diamonds and timeline all use this function. The surrounding replay window uses half a second of acquisition time on either side of the event.

```javascript
const s = nearest(selected.start_s - 0.5)
seek(s)
clipEnd = nearest(selected.end_s + 0.5)
if (clipEnd !== s) toggle()
```

`nearest` confines both endpoints to the available recording. Select acceleration at F6 and let the replay reach F9. The video now labels the command jump at F9, while the details panel still shows acceleration at F6. A note entered here belongs to the F6 acceleration event. Select **Go to event** to return to that frame.

## 6. Restore a review on another machine

| Stored value | Status | Resolved |
|---|---|---|
| `pending` | Pending | No |
| `confirmed` | Confirmed anomaly | Yes |
| `dismissed` | Dismissed | Yes |
| `uncertain` | Uncertain | No |

Navigation to the next pending event skips uncertain events. Filter by **Uncertain** to revisit cases with insufficient evidence. Resetting a decision preserves its notes.

Manual points use the current state axis. An interval retains the axis selected at its start and sorts its endpoints when marked in reverse. The same manual interval on a given state axis is stored once. Deleting a manual annotation requires confirmation. Automatic candidates remain in the record.

`ReviewBook` stores the original detections, manual annotations and the latest judgment per event identifier. Edits update a local cache. Browsers differ in their support for [local storage](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage) on local files. When storage is restricted, the page warns that edits persist only in the current session. **Export a JSON snapshot before switching browsers or reviewers.**

The snapshot records the format version in `schema`, detection context in `run_id`, `episode` and `config`, and export time in `exported_at`. Each entry in `events` has a `review` containing `status`, `note` and `updated_at`. Untouched events have a `null` edit time. The snapshot includes measurements, thresholds and notes. Images stay in the replay file.

Import first creates a temporary `ReviewBook` and checks schema, run, episode, automatic event identifiers, frame numbers, rules, axes, duplicates and decision fields. The current replay supplies the automatic measurements. Only a fully validated snapshot can replace the current review. The page requests confirmation if local edits exist. Keep one editing window open to avoid competing versions.

### Inspect an exported review in Python

```python
from collections import Counter
import json
from pathlib import Path

doc = json.loads(Path("review.json").read_text(encoding="utf-8"))
print(Counter(e["review"]["status"] for e in doc["events"]))
for e in doc["events"]:
    if e["review"]["status"] == "confirmed":
        print(e["episode"], e["frame"], e["end_frame"],
              e["rule"], e["axis_names"], e["review"]["note"])
```

Replace `review.json` with the exported filename. When evaluating detection performance, count manual annotations separately from automatic candidates. Pending and uncertain decisions remain unresolved. Estimating missed detections also requires independent labels on intervals with no warnings.

## 7. Interpret the two readings at F126

Select the acceleration event at F126 and verify that the active channel is `gripper.pos`. The sample occurs about 4.2 seconds into the episode. Both camera segments start at 10.1 seconds, placing the matched images at 14.3 seconds.

| Measurement | Reading | Magnitude limit | Result |
|---|---:|---:|---|
| Velocity | −159.061 | 145 | Flagged |
| Acceleration | +3382.557 | 2100 | Flagged |
| Command change | −1.159 | 7.2 | Within limit |

The opposite signs describe deceleration. The gripper moves at approximately −159.061 over the interval ending at F126 and −46.309 over the next. Motion continues in the negative direction, but the velocity difference is positive. Dividing by the midpoint spacing of about 1/30 second gives acceleration near +3382.557.

Replay from the earlier command change at F122. Observe when the gripper appears to contact the object and consider whether the deceleration fits the grasp. Separate event records allow different conclusions for speed and acceleration.

## 8. Verify that the review survives export and import

```bash
python -m unittest discover -s tests -v
```

The optional browser tests use Playwright. Supply a full Chrome executable path as the final module argument to use an existing installation. Otherwise install Playwright's Chromium build.

```bash
python -m pip install playwright
python -m playwright install chromium
python -m tests.browser_review
```

[Model tests](tests/test_review_model.py) cover identifiers and frame mapping. [Integration tests](tests/test_review_integration.py) verify seven synthetic candidates, multiple rules per frame, missing frames and more than ten occurrences. [Browser tests](tests/browser_review.py) cover reloads, imports, invalid files, manual intervals and restricted storage.

Review leaves the original tables and videos intact. Suppose the reviewer confirms the speed warning at F125 and both warnings at F126. Should cleaning remove three frames? [Rebuilding a dataset from review records](CLEAN.md) explains how the number of events relates to the number of frames removed.

---

[Return to the RoboDataKit guide](GUIDE.md)
