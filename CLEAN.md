# RoboDataKit v0.5 · Rebuilding a LeRobot dataset from review decisions

[The previous chapter](REVIEW.md) found two warnings on one frame of an SO-101 grasp. Suppose a reviewer confirms the speed warning at frame 125 and both the speed and acceleration warnings at frame 126. With a one-frame margin on each side of every event, how much of the 266-frame demonstration survives?

The three events occupy two distinct times. Their expanded intervals overlap. Merging them removes frames 124 through 127 and leaves **262 frames in two episodes**. This simulated review tests the cutting procedure. Throughout this chapter, F125 means frame 125, counting from zero.

Why two episodes? F123 and F128 lie five sampling periods apart in the source. Joining them directly would compress five steps into one and introduce an artificial jump. RoboDataKit writes each continuous retained segment as a separate LeRobot episode. Episodes can share a video file while retaining boundaries that constrain training windows.

## 1. Compare local trimming with whole-episode removal

The synthetic example contains two 20-frame episodes. Episode 0 has no warnings. In episode 1, the simulated review confirms a manual interval at F5–7, the speed and acceleration warnings inside it and a stationary interval at F14–19. The `trim` policy preserves usable contiguous segments. The `drop` policy removes the entire affected episode.

Run the following commands from the repository root, preferably with Python 3.11 or 3.12. The `clean` extra includes the replay dependencies. PyAV requires the `libx264` encoder. Use new output paths.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[clean]"
python examples/make_clean_demo.py lab
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --dry-run
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --output lab/trim
robodatakit clean lab/raw --review lab/ep0.json --review lab/ep1.json --mode drop --output lab/drop
robodatakit check lab/trim
python examples/compare_clean.py lab/raw lab/trim --episode 1 --output lab/compare.html
```

Inspect the plan printed by `--dry-run`, then open `lab/compare.html` to compare source and exported images. The original videos carry visible frame numbers. The side camera has a half-second lead-in, and the cameras use different shard numbers. Check F4, F5, F7 and F8 on either side of the cut. F8 should become the first frame of a new episode.

| Policy | Source episode 0 | Source episode 1 | Result |
|---|---|---|---|
| Input | 20 frames, no warnings | 20 frames, manual and automatic events | 40 frames |
| `trim` | Keep all 20 | Keep F0–4 and F8–13 | 3 episodes, 31 frames |
| `drop` | Keep all 20 | Remove the episode | 1 episode, 20 frames |

Trimming retains 20 + 5 + 6 = 31 frames. For a task requiring complete demonstrations, `drop` preserves the task boundary. The [generator](examples/make_clean_demo.py) creates both review snapshots. To review episode 1 yourself, generate a review page, export your decisions and substitute the resulting JSON file for `lab/ep1.json` in the earlier commands. Use a fresh output directory.

```bash
robodatakit review lab/raw --episode 1 --trajectory examples/review_demo.json --output lab/review.html
```

## 2. Use one plan for tables and cameras

A position, command and pair of images must still refer to one instant after cleaning. The cleaner first identifies the retained source intervals and then rebuilds every output from those intervals.

| Module | Entry points | Responsibility |
|---|---|---|
| [`cli.py`](robodatakit/cli.py) | `clean` | Options, preview and exit codes |
| [`clean.py`](robodatakit/clean.py) | `clean_dataset` | Scope, execution, temporary output and publication |
| [`clean_review.py`](robodatakit/clean_review.py) | `read_reviews`, `verify_snapshot` | Reject stale reviews and incorrect episode assignments |
| [`clean_plan.py`](robodatakit/clean_plan.py) | `plan_episode` | Merge exclusions, find retained spans, remove episodes and short segments |
| [`clean_tables.py`](robodatakit/clean_tables.py) | `read_episode`, `make_piece`, `remap_splits` | Verify source frames and rebuild indices, tasks and splits |
| [`clean_video.py`](robodatakit/clean_video.py) | `_frames`, `_select`, `write_camera`, `_verify` | Match camera times, encode, decode and measure pixel statistics |
| [`clean_tables.py`](robodatakit/clean_tables.py) | `numeric_stats`, `pool`, `write_tables` | Write tables, indices, statistics and frame lineage |
| [`compare_clean.py`](examples/compare_clean.py) | `compare_clean` | Decode both datasets independently and inspect each correspondence |

The Python interface supports the same preview. This example requires a review for every episode and exports only if the retained frame count matches the expected result.

```python
from robodatakit import clean_dataset

reviews = ["lab/ep0.json", "lab/ep1.json"]
opts = dict(mode="trim", pad=0, min_frames=2, unreviewed="error")
plan = clean_dataset("lab/raw", reviews, dry_run=True, **opts)
print(plan["plans"][1]["removed"])   # [[5, 8], [14, 20]]
print(plan["segments"])
if plan["output_frames"] == 31:
    result = clean_dataset("lab/raw", reviews, "lab/api-output", **opts)
    print(result["table_audit"])
```

The preview reads the source, repeats detection and checks the camera timestamps used in the review. Export recomputes the plan from the current files before writing and verifying video. Keep the source revision fixed between these steps.

## 3. Determine review scope before applying decisions

A review snapshot contains every event and its latest decision for one episode. The cleaner determines which episodes participate before it interprets individual decisions.

| Condition | Default behavior | Alternative or implication |
|---|---|---|
| Confirmed anomaly (`confirmed`) | Exclude the covered frames, including manual annotations | `--mode drop` excludes the whole episode |
| Dismissed (`dismissed`) | This event removes nothing | Another confirmed event on that frame still applies |
| Pending or uncertain | Stop and report the unresolved count | `--unresolved keep` skips unresolved events |
| Missing review | Exclude the episode from scope | `--unreviewed error` requires full coverage, while `--unreviewed keep` includes unreviewed episodes |
| Two snapshots for one episode | Stop to prevent conflicting decisions | Supply one final snapshot per episode |
| No retained segments | Preview returns an empty plan and export stops | Check scope, minimum length and exclusions |

With one review for a dataset of 50 episodes, only the reviewed episode participates by default. `excluded_by_scope` counts the frames in the other 49. `cut_frames` counts frames discarded inside the selected episode. The source remains intact. The minimum segment length still applies when `--unreviewed keep` includes unreviewed episodes.

### Verify that the review still applies

A `check` summary contains a sample of violations. Cleaning needs the [complete v0.4 snapshot](REVIEW.md), identified by `robodatakit.review/1`. [`verify_snapshot`](robodatakit/clean_review.py) rescans the episode with the saved settings and recomputes `run_id` from timestamps, states, actions, detector settings, camera sources and image matches.

After matching the run, the cleaner compares automatic identifiers, frame ranges, rules, channels and measurements. It reconstructs manual identifiers from the source range, joint and run. Duplicate entries, missing automatic events and out-of-bounds marks stop the export. Task text receives a separate check during task table reconstruction.

If the review used selected cameras or custom tolerances, reproduce the settings with `--review-camera`, `--tolerance` and `--max-skew-ms`. Export still includes every camera. Some browsers serialize `4.0` as `4`, changing the configuration fingerprint. Pass the original file through `--trajectory` to restore the exact numeric representation. Process reviews with different settings separately.

## 4. Convert inclusive marks into a cleaning plan

The review includes both `frame` and `end_frame`. Table slicing uses half-open intervals `[lo, hi)` of length `hi - lo`. For an episode of length `N`, expand each event by `p` frames per side and clamp both endpoints to the episode.

```python
lo = max(0, frame - p)
hi = min(N, end_frame + 1 + p)
```

With zero padding, F6 becomes `[6, 7)` and F14–19 becomes `[14, 20)`. The cleaner requires consecutive frame numbers starting at zero before calling `table.slice(lo, hi - lo)`. A missing frame would break the correspondence between frame numbers and row positions.

The opening example can be verified without downloading video.

```python
from robodatakit import plan_episode

def confirmed(name, a, b):
    return dict(id=name, frame=a, end_frame=b, review={"status": "confirmed"})

events = [
    confirmed("speed", 125, 125),
    confirmed("acc", 126, 126),
    confirmed("speed2", 126, 126),
]
p = plan_episode(266, events, pad=1)
assert p["removed"] == [[124, 128]]
assert p["kept"] == [[0, 124], [128, 266]]
assert p["kept_frames"] == 262
```

### Merge exclusions before finding the complement

The following code expands the interval logic in `plan_episode`. First combine the three padded spans, then collect the gaps between exclusions and the episode boundaries.

```python
length = 266
spans = [(124, 127), (125, 128), (125, 128)]
merged = []
for lo, hi in sorted(spans):
    if merged and lo <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], hi)
    else:
        merged.append([lo, hi])

cursor = 0
kept = []
for lo, hi in merged:
    if cursor < lo:
        kept.append([cursor, lo])
    cursor = hi
if cursor < length:
    kept.append([cursor, length])
```

F125 expands to `[124, 127)` and both F126 events expand to `[125, 128)`. Their union is `[124, 128)`, leaving segments of 124 and 138 frames.

[`clean_plan.py`](robodatakit/clean_plan.py) sorts by start and compares each interval with the last merged interval. One condition handles touching, overlapping, nested and identical spans. Sorting $m$ events costs $O(m\log m)$, followed by a linear scan. The algorithm stores intervals and needs no per-frame Boolean mask.

### Choose a policy appropriate to the task

- Use `trim` for local occlusion or brief recording faults. Each continuous span becomes one episode.
- Use `drop` for complete demonstrations, an incorrect task label or persistent clock drift. One confirmed event excludes the episode.
- `--drop-fraction 0.3` discards an episode when the union of padded exclusions covers at least 30% of its original length.
- `--min-frames 2` sets the default minimum length. For 16-step action sequences, consider a minimum of 16 or more and inspect the sampler's boundary padding.

A speed measurement uses the preceding frame. A centered acceleration also needs the following frame. This motivates `--pad 1` in the example. A reviewer who knows the exact affected span can mark it directly.

Check the timing convention of `action` as well. When an action leads from the current state to the next, the final command before a cut may target a removed state. Expand the annotation, drop the episode or mask the last target during training.

## 5. Cut the video on the same boundaries

### Find source images before assigning output numbers

In the Parquet table, `timestamp` measures time from the episode start. In an MP4 file, the presentation timestamp (PTS) counts ticks. Convert it to seconds and subtract the video stream's origin.

Each camera has its own file number and segment offset. Adding the source sample's local time to the camera offset gives `target`. Subtract it from the actual image time `stamp` to obtain the matching error.

```python
target = meta[f"videos/{key}/from_timestamp"] + source_times[i]
stamp = float(frame.pts * frame.time_base - stream_origin)
skew_ms = (stamp - target) * 1000
```

In synthetic episode 1, F8 occurs at 0.8 seconds, corresponding to 2.8 seconds overhead and 3.3 seconds from the side. The first two retained segments contain 25 frames in total. At 10 frames per second, F8 becomes F0 of output episode 2. Its local time is zero and both output videos display it at 2.5 seconds.

### Decode around each boundary

Compressed video may depend on earlier reference frames. [`_frames`](robodatakit/clean_video.py) seeks backward to a decodable keyframe and decodes in presentation order. It discards earlier images and stops the search before the exclusive end of the source episode.

`_select` compares the candidates on either side of the target and favors the earlier frame on a tie. The default tolerance is half a camera period plus one microsecond. Set `--max-skew-ms` for an explicit tolerance in milliseconds. A review can display an empty view. Export requires a distinct image for every retained sample, so missing, excessively distant or reused frames stop the export.

### Encode and verify the output

The exporter reads original pixels. JPEG previews serve only the browser. In the core loop of `write_camera`, the current length of `frame_map` gives the next frame number.

```python
from fractions import Fraction

for frame, first, pts, skew in _select(root, key, pieces, limit):
    frame = frame.reformat(format="yuv420p")
    frame.pts = len(frame_map)
    frame.time_base = Fraction(1, fps)
    frame.pict_type = 1 if first else 0
    dst.mux(stream.encode(frame))
    frame_map.append((pts, skew))
dst.mux(stream.encode())
```

The H.264 encoder uses constant rate factor `crf=12` and pixel format `yuv420p`. Each retained segment starts with a keyframe. After flushing the encoder, the exporter reopens the file to verify dimensions, format, frame count and the presentation time of frame `k` against `k / fps`, where `fps` denotes frames per second. Encoding can alter pixels, so image statistics use the decoded output's red, green and blue (RGB) channels.

## 6. Rebuild all indices from the segment table

[`make_piece`](robodatakit/clean_tables.py) assigns a new episode number and global start to each retained segment. Let `[a, b)` be the source span, `e` the new episode number and `G` the total length of all preceding retained segments. Source frame `i` maps to these coordinates.

| Field | Output |
|---|---|
| `length` | `b - a` |
| `episode_index` | `e` |
| `frame_index` | `i - a` |
| `index` | `G + i - a` |
| `timestamp` | `(i - a) / fps` |
| `dataset_from_index` | `G` |
| `dataset_to_index` | `G + b - a` |
| Camera `from_timestamp` | `G / fps` |
| Camera `to_timestamp` | `(G + b - a) / fps` |
| Camera presentation time | `(G + i - a) / fps` |

Each camera writes one output MP4 starting at zero. A writer that splits videos across files must derive video offsets from **the current file's frame count**, resetting it at each file while continuing the global index.

```python
part = table.slice(a, b - a)
j = np.arange(b - a, dtype=np.int64)
columns = {
    "index": G + j,
    "episode_index": np.full(len(j), e, np.int64),
    "frame_index": j,
    "timestamp": j / fps,
}
for key, values in columns.items():
    field = part.schema.field(key)
    part = part.set_column(part.schema.get_field_index(key), field,
                           pa.array(values, type=field.type))
```

Source times drive matching and lineage. New local times apply only to the export. Before assigning a uniform time grid, the cleaner requires each sample's time relative to the segment start to agree with that grid within the smaller of 1 ms and 0.05 frame periods. Investigate larger deviations or frame loss before export.

### Trace SO-101 source F128 to output F0

The [pinned SO-101 dataset](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) has 50 episodes and 11,939 frames. The [simulated review](reference/so101-simulated-review.json) covers only episode 1. It confirms the F125 speed event and both F126 warnings and dismisses the other 11. The remaining 49 episodes contribute 11,673 frames to `excluded_by_scope`. With one frame of padding, `cut_frames` is 4.

| Source frames | New episode | Local frames | Global indices | Output video interval (s) |
|---|---:|---|---|---|
| F0–123 | 0 | 0–123 | [0, 124) | [0, 4.133333…) |
| F124–127 | Removed | — | — | — |
| F128–265 | 1 | 0–137 | [124, 262) | [4.133333…, 8.733333…) |

Source F128 has global index 303 + 128 = 431, local time 4.266667 s and video time 10.1 + 4.266667 = 14.366667 s. Output F0 has local time zero and video time 124 / 30 = 4.133333 s. The end at 262 / 30 is exclusive. The last image occurs at 261 / 30.

Run the example with the simulated snapshot. Skip the download if the same tables and videos are already available. Open `compare.html` to inspect retained images beside their source frames.

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit clean so101-full --review reference/so101-simulated-review.json --pad 1 --dry-run
robodatakit clean so101-full --review reference/so101-simulated-review.json --pad 1 --output so101-trim
python examples/compare_clean.py so101-full so101-trim --episode 1 --output compare.html
```

### Preserve task meanings and split assignments

The new first frame must retain the original task. `meta/tasks.parquet` stores task text as the pandas row index and its identifier in `task_index`. Retained tasks receive consecutive identifiers in order of first appearance. The exporter updates each frame's `task_index` and each episode's `tasks` together. A missing source task table can be reconstructed only when a single identifier maps unambiguously to one name.

```python
task_ids = [vocab.setdefault(label, len(vocab)) for label in labels]
pd.DataFrame({"task_index": list(vocab.values())},
             index=list(vocab)).to_parquet(output / "meta/tasks.parquet")
```

All segments from one parent stay in its original split. Randomly distributing related segments between training and test sets could leak scene and motion information. The cleaner remaps nonoverlapping episode ranges, omits empty splits and defaults to `train` for early examples without split metadata.

## 7. Inspect the exported files and statistics

```text
cleaned/
├── data/chunk-000/file-000.parquet
├── videos/
│   ├── observation.images.up/chunk-000/file-000.mp4
│   └── observation.images.side/chunk-000/file-000.mp4
├── meta/
│   ├── info.json
│   ├── tasks.parquet
│   ├── stats.json
│   └── episodes/chunk-000/file-000.parquet
└── robodatakit/
    ├── report.json
    └── lineage.parquet
```

- `data` retains the original `observation.state` and `action` values and types without interpolating commands.
- `meta/episodes` records table offsets, camera intervals, tasks and segment statistics. `info.json` records counts, splits, features and encoding information.
- `stats.json` recomputes minimum, maximum, mean, standard deviation and count on retained data. Camera statistics use RGB values in [0, 1], shape `[3, 1, 1]` and frame counts. Compute quantiles separately for policies that require them.
- `robodatakit/report.json` records policy settings, review summaries, confirmed identifiers, cuts, short segments, reasons for removal, segment mappings and video skew. Keep the original review for reviewer notes.
- `robodatakit/lineage.parquet` links each output row to its source episode, frame, global index, time and task. It also records each camera's source PTS, matching error and new PTS separately from training features.

### Pool statistics across segments

Averaging standard deviations loses variation between segments. For each feature dimension, combine the segment means and population standard deviations with weights equal to sample counts.

```python
mu = np.average(means, axis=0, weights=counts)
variance = np.average(stds**2 + (means - mu)**2, axis=0, weights=counts)
std = np.sqrt(variance)
```

Segments `[1, 1]` and `[7, 7]` each have zero standard deviation, yet their combined population standard deviation is 3. Pool images separately per camera. With constant dimensions, frame weighting equals pixel weighting. For evaluation across splits, estimate training normalization from training data alone.

### Trace exported vectors to the source

The following check verifies every state and command in the synthetic export.

```python
import pyarrow.parquet as pq

src = pq.read_table("lab/raw/data/chunk-000/file-000.parquet").to_pylist()
out = pq.read_table("lab/trim/data/chunk-000/file-000.parquet").to_pylist()
mapping = pq.read_table("lab/trim/robodatakit/lineage.parquet").to_pylist()
assert len(mapping) == len(out)
for m in mapping:
    old = src[m["source_index"]]
    new = out[m["index"]]
    assert old["observation.state"] == new["observation.state"]
    assert old["action"] == new["action"]
print(mapping[25])
```

Direct indexing works here because one shard stores the rows in global order. For multiple shards, resolve the file from the manifest, then locate the row by `episode_index` and `frame_index`.

## 8. Verify that action windows respect cuts

The exporter writes to a temporary directory alongside the destination, decodes the output MP4 files, rereads Parquet, checks the task table and runs `check`. It renames the directory only after all checks succeed. Ordinary failures remove the temporary copy. Existing destinations and paths inside the source dataset are rejected.

```bash
python -m unittest discover -s tests -v
robodatakit check lab/trim
robodatakit replay lab/trim --episode 2 --output lab/after.html
```

The built-in audit checks tables. To inspect what a training loader sees, install LeRobot 0.4.4 in a separate Python 3.12 environment and use its official reader. The example uses the PyAV backend with a compatible PyTorch and torchvision pair.

```bash
python -m pip install "lerobot==0.4.4" "av==15.1.0" "torch==2.8.0" "torchvision==0.23.0" "datasets==4.4.2"
python tests/verify_lerobot.py lab/trim --all
# Run this line after producing the SO-101 export above.
python tests/verify_lerobot.py so101-trim --all
```

At every frame, the test requests the previous, current and next actions. Requests before the first frame or after the last must carry `action_is_pad`. The assertions detect any window crossing a cut. Run Python with assertions enabled.

With LeRobot 0.4.4 and PyAV 15.1.0, the synthetic `trim` output yields 31 samples and 62 images. The `drop` output yields 20 samples and 40 images. SO-101 yields 262 samples and 524 images. Both action windows stop at the cut, and boundary, task and numeric checks pass.

## 9. Choose a training objective for the retained segments

This export path handles standard LeRobot v3.0 tables with consecutive frame numbers, an integer sampling rate and standard state and action vectors. Each camera produces silent color video with even dimensions. One export contains one data shard, one episode metadata shard and one video shard per camera. Video processing streams frames, while tables and lineage remain in memory.

A cut can put a segment endpoint in the middle of the original task. A terminal flag such as `next.done` or a reward would need a new definition at that boundary. The exporter reports incompatible extra fields, depth video and embedded images.

For complete successful demonstrations, prefer whole-episode selection. For local action prediction, inspect segment length, history requirements, final commands and task text. The 262 retained frames preserve continuity within each segment. Deciding which segments are most useful also requires evidence about image quality, motion smoothness and review decisions.

Consult the [LeRobot v3.0 guide](https://huggingface.co/docs/lerobot/lerobot-dataset-v3), [dataset tools](https://huggingface.co/docs/lerobot/using_dataset_tools) and [public example metadata](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657/meta) for the storage conventions.

[The next chapter](QUALITY.md) combines these observations into a seven-dimensional quality assessment.

---

[Return to the RoboDataKit guide](GUIDE.md)
