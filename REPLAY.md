# RoboDataKit v0.3 · Synchronizing camera views and joint traces

At frame 7 of episode 1, the replay timeline reads 0.7 seconds, the overhead camera reads 2.7 seconds and the side camera reads 3.2 seconds. Can all three times describe the same movement?

Each clock has a different origin. The timeline starts with the current episode. Each camera counts from the start of its own video stream. The overhead file already contains two seconds of footage, and the side camera has an additional half-second lead-in. Applying each camera's offset aligns both images with the same joint measurement.

## 1. Verify alignment using frame numbers in the images

The [synthetic example](examples/make_replay_demo.py) draws the episode number, frame number and file time into the video itself. An incorrect image remains visible even if the player reports the expected time. Episodes and frames use zero-based numbering.

Run these commands from the repository root on macOS or Linux. On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. Choose new paths and keep the replay outside the source dataset.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay]"
python examples/make_replay_demo.py demo-replay
python -m robodatakit replay demo-replay --episode 1 --output demo.html
python -m unittest discover -s tests -v
```

Open `demo.html` in a browser, select axis 0 (`x`) and seek to frame 7. Both images should read `EPISODE 1` and `FRAME 07`. After checking the three clocks, verify the [velocity and acceleration estimates](TRAJECTORY.md). The example records position $q(t)=t^2$ every 0.1 seconds.

| Quantity | Calculation | Expected at frame 7 |
|---|---|---:|
| Position | $q(t)=t^2$ | 0.49 |
| Average velocity at the right endpoint | (0.49 − 0.36) / 0.1 | 1.30 |
| Centered acceleration | (1.50 − 1.30) / 0.1 | 2.00 |

Press Space to play or pause. Use the arrow keys to step through frames. Return to frame 7 after playing at 0.25× or 2×. The measurements remain the same because every calculation uses acquisition time.

## 2. Find frame 124 in a recorded grasp

The SO-101 robot arm records demonstrations without embedded frame numbers. The episode manifest supplies the segment boundaries. These commands fetch a [pinned SO-101 revision](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) with approximately 85.7 MB of video. Skip the download if both videos are already available. For a previous tables-only download, choose a new directory for the full dataset.

```bash
sh examples/fetch_so101.sh so101-full --video
python -m robodatakit replay so101-full --episode 1 --width 512 --output so101.html
```

Open `so101.html`, select `gripper.pos` and seek to frame 124. Both camera streams and the measurements are embedded in the offline file. When sharing a replay with original footage, include the [source and processing notice](reference/SO101-NOTICE.md) and [Apache 2.0 license](reference/SO101-LICENSE.txt).

### Select one camera

```bash
python -m robodatakit replay so101-full --episode 1 --camera observation.images.side --max-skew-ms 12 --output side.html
```

Repeat `--camera` to select several views or omit it to include every camera. A missing MP4 file stops the export and identifies the path. When a single sample has no acceptable image, the player marks that view as unmatched and continues with the remaining views and measurements.

### Read measurements and image times in Python

`build_replay` assigns a common array position to the observations for each sample. `q`, `v` and `a` denote position, velocity and acceleration. Each camera's `pts` gives presentation time in seconds relative to the stream start. `skew_ms` measures the signed difference between the selected image and the target time.

```python
from robodatakit.replay import build_replay

data = build_replay("so101-full", episode=1, width=512)
i = data["frames"].index(124)
j = data["axes"].index("gripper.pos")
print(data["times"][i])
print([None if data[k][i] is None else data[k][i][j] for k in ("q", "v", "a")])
for cam in data["cameras"]:
    print(cam["key"], cam["pts"][i], cam["skew_ms"][i])
```

`frames.index(124)` looks up the array position of the source frame. Losing an earlier sample shifts that position but leaves frame number 124 intact. A missing derivative remains `None` and appears as a gap in the trace.

## 3. Convert episode time to video time

Frame 124 has four coordinates in the recording.

| Coordinate | Meaning | SO-101 episode 1 |
|---|---|---|
| `index` | Global frame index | 427 |
| `frame_index` | Frame within this episode | 124 |
| `timestamp` | Seconds since the episode began | ≈4.133333 s |
| Stream time | Presentation time since the camera stream began | ≈14.233333 s |

In [LeRobot v3.0](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3), several episodes can share one Parquet table or MP4 file. These files, called shards, have independent numbering for the frame table and each camera. [`_manifest`](robodatakit/replay.py) requires exactly one entry for the requested `episode_index` and resolves each source separately.

```text
meta/info.json                              Layout, sample rate and channel names
meta/episodes/chunk-*/file-*.parquet        Episode locations
  data/chunk_index + data/file_index        Frame table shard
  videos/{key}/chunk_index + file_index     Camera shard
  videos/{key}/from_timestamp               Start of the video segment
  videos/{key}/to_timestamp                 Exclusive end of the segment
```

For episode 1, both SO-101 cameras use the interval `[10.1, 18.9666667)` in their respective files. The table contains 266 rows. Its last sample, at approximately 8.833333 seconds, maps to 18.933333 seconds in each video. The replay ends at that sample. The segment boundary lies one sampling period later, where the next segment can begin.

## 4. Locate the image by presentation time

### Why multiplying time by frame rate can lose a frame

A tempting shortcut is `int(t * fps)`, with episode time `t` and frame rate `fps`. Frame 124 actually stores approximately 4.133333206 seconds. Multiplication by 30 gives 123.999996, which truncates to 123. Omitting the segment offset can even select a different episode.

The PyAV video library exposes each frame's **presentation timestamp (PTS)** in ticks. The [time base](https://pyav.org/docs/develop/api/time.html) gives the seconds per tick. `_decode_clip` converts ticks to seconds and subtracts the stream origin. It interprets camera offsets relative to this origin. Both example streams start at zero.

```python
origin = (stream.start_time or 0) * stream.time_base
stamp = float(frame.pts * frame.time_base - origin)
target = camera_start + episode_timestamp
```

The SO-101 time base is 1/15,360 second. The first frame of episode 1 has PTS 155,136, equivalent to 10.1 seconds. Adjacent frames differ by 512 ticks, or 1/30 second.

### Where decoding begins

Compressed frames can depend on earlier reference frames. [PyAV's seek operation](https://pyav.org/docs/develop/api/container.html) uses the selected stream's time base. The decoder seeks backward to a keyframe, decodes forward and retains only images inside the segment. It allows one microsecond for rounding at the boundaries and excludes missing or non-increasing timestamps.

```python
offset = (stream.start_time or 0) + math.floor(start / float(stream.time_base))
container.seek(offset, stream=stream, backward=True, any_frame=False)
```

### Select the nearest acceptable image

Presentation times within each segment are sorted. A binary search finds the candidates on either side of the target. A tie favors the earlier image. The default tolerance is half a nominal video period plus one microsecond, using camera `video.fps` when available and table `fps` otherwise. At 30 frames per second this gives approximately 16.668 ms. Override it with `--max-skew-ms`.

```python
target = start + t
k = _nearest(stamps, target, limit_ms / 1000)
if k is None:
    image, skew_ms = None, None
else:
    image = images[k]
    skew_ms = (stamps[k] - target) * 1000
```

Positive `skew_ms` indicates a late image and negative skew an early one. The search stops before the next episode. A slower camera can supply the same image to consecutive samples. Nearest-time matching serves human inspection. For a control task, the observation must already exist at decision time, so [visual training](VISION.md) searches backward only.

## 5. Place each derivative at the correct frame

Both cameras now agree on frame 124. Which sample completes the acceleration estimate for that frame?

In `replay.py`, `_traces` assigns each sample a `slot`. Position, velocity, acceleration and every camera's `images`, `pts` and `skew_ms` arrays have equal lengths. Missing entries remain `None`.

A peak summary cannot reconstruct a trace. The `on_measure=collect` callback from `TrajectoryMonitor._measure` receives the signed vector for every valid window and writes it to the slot assigned by the detector.

```python
def collect(rule, sample, value):
    i = sample.loc["slot"]
    if rule == "joint_speed":
        v[i] = value.tolist()
    elif rule == "joint_acceleration":
        a[i] = value.tolist()
```

Let `h[i]` denote the interval between adjacent samples.

```python
h[i] = t[i] - t[i-1]
v[i] = (q[i] - q[i-1]) / h[i]
a[i] = 2 * (v[i+1] - v[i]) / (h[i+1] + h[i])
```

- Position is the raw observation. Average velocity belongs at the right endpoint `i`. The first frame has no previous observation.
- Acceleration compares velocities at successive interval midpoints. Its estimate belongs at the middle frame `i`, leaving both endpoints empty. Online computation requires one frame of lookahead.
- A missing frame, invalid state or excessive interval breaks the trace. Filling that gap with zero would imply a measurement. Duplicate or decreasing frame numbers or timestamps make the timeline ambiguous, so the exporter rejects them and reports the row.
- `--tolerance` controls relative interval variation in the numeric table and defaults to 0.2. `--max-skew-ms` independently controls image matching.

Select `gripper.pos` in the recorded replay to reproduce the following rounded readings.

| Frame | Episode time (s) | Video time (s) | Position | Velocity | Acceleration |
|---:|---:|---:|---:|---:|---:|
| 123 | 4.100 | 14.200 | 22.215 | −66.443 | −1087.250 |
| 124 | 4.133 | 14.233 | 18.792 | −102.685 | −1449.667 |
| 125 | 4.167 | 14.267 | 13.758 | −151.007 | −241.611 |

Velocity at frame 124 uses frames 123 and 124. Its acceleration requires the velocity at frame 125 as well. The table preserves the source position units. Check those units, observation noise and the recorded movement together when interpreting peaks.

## 6. Update every view from a single cursor

[The player](robodatakit/player.html) embeds the aligned data, compressed JPEG images and interaction code in one offline webpage. File size increases with frame count, image width and camera count. Use `--width` to reduce image size or `--camera` to limit the views for long episodes.

| Function | Role |
|---|---|
| `draw`, `mark` | Redraw traces on axis or size changes and move the cursor, values and markers on each frame |
| `nearest` | Find the closest row on the numeric timeline by binary search |
| `images`, `paint` | Decode camera images and clear the canvas for an unmatched view |
| `show` | Update images, cursor and time labels once all cameras are ready |
| `tick`, `toggle` | Derive episode time from the browser clock and playback rate |
| `seek`, `locate` | Handle frame stepping, slider movement and plot clicks |

The browser's [requestAnimationFrame](https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame) callback frequency varies with display and load. The player adds elapsed wall time multiplied by playback rate to the starting episode time. A slow display can skip frames while keeping all views synchronized. Pause and use the arrow keys for frame-by-frame inspection.

```javascript
const t = startT + Math.max(0, ms - anchor) * 0.001 * rate
show(nearest(t))
```

Pausing or seeking can interrupt asynchronous decoding. A request for frame 124 may finish after a later request for frame 80. The player assigns each request an increasing `ticket` and discards stale results.

```javascript
const token = ++ticket
const ready = await images(i)
if (token !== ticket) return
index = i
views.forEach((view, k) => paint(view, k, i, ready[k]))
plots.forEach(mark)
```

Every plot shares the same horizontal time range. With left and right coordinates `L` and `R`, time maps to `L + (t − first) / (last − first) × (R − L)`. A click inverts that mapping and selects the nearest sample. The vertical scales remain independent.

## 7. Cross-check timestamps against pixels

[The replay tests](tests/test_replay.py) generate two episodes in a shared video file and add a half-second lead-in to the second camera. The tests inspect actual JPEG colors and marker positions to detect a wrong image even when its label appears correct.

1. `test_camera_offsets_pts_and_actual_images` checks independent camera offsets and decoded pixels.
2. `test_exclusive_stop_never_borrows_next_episode` excludes a closer image belonging to the next episode.
3. `test_nonuniform_sampling_right_velocity_centered_acceleration` recovers acceleration 2 from $q=t^2$ with irregular sampling.
4. `test_missing_frame_does_not_get_renumbered_or_bridged` preserves source numbering and gaps in derivatives.

The three clocks in the opening example establish agreement between the recording and its manifest. A camera could expose an image 100 ms late and retain the expected timestamp, still giving near-zero skew. Measuring that physical delay requires an independent synchronization event visible in both camera and sensor readings.

Advance two frames from frame 124. At frame 126, gripper velocity and acceleration both exceed the [example thresholds](examples/so101_review.json). [The next chapter](REVIEW.md) shows how to review those two warnings independently.

---

[Return to the RoboDataKit guide](GUIDE.md)
