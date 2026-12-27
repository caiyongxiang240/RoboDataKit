# RoboDataKit v1.1 · Does a format change preserve the image available to the robot?

In the [previous grasping experiment](VISION.md), the gripper had to see the cube before it could choose a direction. Now consider two recordings of the same demonstration. The controller issues its first command at **5.000 seconds**. An overhead camera takes pictures at **4.970 seconds** and **5.020 seconds**. Which picture belongs in the training row?

The second picture is closer in time, but the controller has already acted by then. Pairing it with the command gives the model information that was unavailable at decision time. The first image, although 30 milliseconds older, is the latest image the robot could have observed.

That choice determines the order of conversion. First identify the state, images and command for each decision. Then determine where to store them. After writing the output, we should be able to trace the first training row back to the image captured at 4.970 seconds.

## 1. Convert a recording and read it back

We start with a Hierarchical Data Format version 5 (HDF5) file. HDF5 organizes multidimensional arrays in named groups. A recorder can write joint readings, actions and each camera stream to separate paths. The training format, [LeRobot v3](https://huggingface.co/docs/lerobot/lerobot-dataset-v3), stores numeric values in column-oriented Parquet tables, images in videos and the correspondence between them in episode metadata.

Run the following commands at the repository root using Python 3.12 on macOS or Linux. If you already have an active virtual environment, start with the installation of `.[convert]`. Video export uses the `libx264rgb` encoder through PyAV.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[convert]"
python examples/make_conversion_demo.py lab11
robodatakit convert lab11/source.h5 --mapping lab11/mapping.json \
  --to lerobot --output lab11/robot --report lab11/causal.json
robodatakit convert lab11/robot --to hdf5 --output lab11/aligned.h5
robodatakit verify-conversion lab11/source.h5 lab11/aligned.h5 \
  --mapping lab11/mapping.json
```

The [example script](examples/make_conversion_demo.py) generates one two-camera demonstration and a field map named `mapping.json`. The first `convert` command locates the arrays, selects observations for each decision and writes `robot/`. The second reconstructs an HDF5 file. The final command reopens the original and reconstructed files and computes the expected observations independently from the source. All three checks should produce the same summary.

```text
VERIFIED  episodes=1  frames=6  images=12  alignment=causal
```

Here `frames=6` means six decisions. Each decision has two images, giving `images=12`. The original recording contains 12 overhead images and six side images, or 18 in total. **The round trip verifies six aligned training examples.** Retain the original recording to examine the other six overhead images.

`convert` writes and reads back the result in a temporary directory beside the destination. It moves the verified output into place only after the checks pass. Choose unused paths under existing parent directories for the output and report. Use a new example directory to preserve previous results.

## 2. Establish what each column means

A two-joint arm records two vectors of equal length. Near the first command, the sensors report shoulder and elbow positions of `[0.0, 0.8]` and the controller requests `[0.1, 0.75]`. Swapping these vectors would pass a shape check while reversing the input and target.

The recorder therefore declares the meaning of both vectors. Open `lab11/mapping.json`. Here `rad` denotes radians, `position` indicates target positions and `intrinsics` describes how the overhead camera projects points onto the image plane.

```json
{
  "fps": 10,
  "robot_type": "demo-arm",
  "source_episode": 7,
  "task": "Pick up the block",
  "control_mode": "position",
  "timestamp": "/timestamp",
  "state_timestamp": "/state_time",
  "state": "/observations/qpos",
  "action": "/action",
  "state_names": ["shoulder", "elbow"],
  "action_names": ["shoulder", "elbow"],
  "state_units": ["rad", "rad"],
  "action_units": ["rad", "rad"],
  "cameras": {
    "observation.images.up": {
      "rgb": "/observations/images/top",
      "timestamp": "/time/top"
    },
    "observation.images.side": {
      "rgb": "/observations/images/side",
      "timestamp": "/time/side"
    }
  },
  "calibration": {
    "observation.images.up": {
      "intrinsics": [[60, 0, 31.5], [0, 60, 23.5], [0, 0, 1]]
    }
  }
}
```

The `fps` field specifies the controller command rate. Each camera has its own timestamp array and may sample at a different rate. Image channels follow red, green and blue (RGB) order. The table traces each input through the common record to its training representation.

| Source path or configuration | Common record | LeRobot v3 representation |
|---|---|---|
| `/action` and `/timestamp` | `action` and command time `time` | Table column `action` and original time `source_timestamp` |
| `/observations/qpos` and `/state_time` | `state` and measurement time `state_time` | `observation.state` and the separate measurement time `state_time` |
| `/observations/images/top` and `/time/top` | `cameras["observation.images.up"]` | Overhead video, acquisition time and skew per frame |
| `/observations/images/side` and `/time/side` | `cameras["observation.images.side"]` | Side video, acquisition time and skew per frame |
| `task` and `source_episode` | Task vocabulary, per-frame task index and source episode | `meta/tasks.parquet`, `task_index` and provenance records |
| Axis names, units, control mode and camera calibration | Shared dataset `meta` | `meta/info.json` and `robodatakit/conversion_meta.json` |

To import an external recording of one episode, start with the required fields `state`, `action`, `task` and `fps`. Both numeric arrays have shape `[samples, channels]` and can independently use `float32` or `float64`. Enter names and units in the original column order. The converter preserves the values and order. Labeling an axis `rad` cannot convert degrees to radians. The map selects which sensors to import. Other recordings remain available in the source file.

For devices with a shared clock origin, set `time_unit` to `s`, `ms`, `us` or `ns`. Seconds are the default. If devices start independent clocks at zero, first estimate their offsets with a synchronization signal. Dividing milliseconds by 1,000 only changes the unit.

Omitting `timestamp` generates command times `i / fps` starting at zero. Omitting a state or camera time array declares row-by-row synchronization with commands and requires equal sample counts. Streams with different rates need separate timestamps. Numeric recordings may omit `cameras`.

When starting from a standard LeRobot v3.0 directory, the converter reads states, actions, times, indices, tasks and optional RGB videos without audio. The importer flags additional features that require explicit interpretation. For example, converting `next.done` requires a convention for how the flag relates to episode boundaries.

## 3. Represent both formats with the same objects

Once the array meanings are clear, readers and writers can handle file paths. The [common model](robodatakit/conversion_model.py) captures the relationships that define each decision.

- `Dataset` holds shared metadata and an ordered list of demonstrations. Task names follow index order. Episode identifiers determine the training and validation partitions.
- An `Episode` describes continuous motion. It stores the source episode and frame identifiers, actions, states, task indices and their timestamps. State and action counts may differ before alignment.
- Each `Camera` provides an image shape and a `frames()` method that yields ordered pairs of acquisition time and RGB array. Calling it again reopens the source so the writer and verifier can each read the images.

Read just the first overhead image with the following code. You can run the Python blocks in this chapter in order in a single session at the repository root.

```python
import json
from pathlib import Path

from robodatakit.convert_hdf5 import read_hdf5

lab = Path("lab11")
mapping = json.loads((lab / "mapping.json").read_text(encoding="utf-8"))
recording = read_hdf5(lab / "source.h5", mapping)
ep = recording.episodes[0]
up = "observation.images.up"
stamp, rgb = next(ep.cameras[up].frames())
print(ep.source_episode, ep.time[0], ep.state_time[0], stamp, rgb.shape)
# 7 5.0 4.99 4.97 (48, 64, 3)
```

In the [HDF5 reader](robodatakit/convert_hdf5.py), `_mapped` reads times and numeric values and `_camera` defers image access until `frames()` runs. Each camera array must have shape `[frames, height, width, 3]` and type `uint8`. Decode compressed JPEG byte strings into RGB arrays first. Numeric columns and timestamps stay in memory while the reader processes video one frame at a time.

The first output episode retains **source episode 7** even though it occupies position 0 in the new dataset. We apply the same principle to time. The first command will play at 0 seconds and retain its original time of 5.000 seconds.

## 4. Select observations at each command time

The first two decisions illustrate the choice. Vertical bars mark the commands. All times share the same origin and use seconds.

```text
Overhead  4.970          5.020       5.070          5.120
State            4.990                      5.090
Side               4.995                      5.095
Command                 | 5.000                    | 5.100
```

Let $t_i$ denote the time of command $i$ and $s_j$ the acquisition time of observation $j$ in one stream. The default `causal` rule selects the latest observation available when the command was issued. The `nearest` rule minimizes the absolute time difference and resolves ties in favor of the earlier observation.

$$
j_{\mathrm{causal}}(i)=\max\{j:s_j\le t_i\},\qquad
j_{\mathrm{nearest}}(i)=\arg\min_j |s_j-t_i|.
$$

Subtract command time from the selected timestamp to obtain signed skew $\Delta_i=1000(s_j-t_i)$ in milliseconds (ms). Negative values indicate earlier observations and positive values indicate later ones. For the first training example, the two policies differ only on the overhead image.

| Observation | `causal` | Skew | `nearest` | Skew |
|---|---|---:|---|---:|
| Joint state | 4.990 s | −10 ms | 4.990 s | −10 ms |
| Overhead image | 4.970 s | −30 ms | 5.020 s | +20 ms |
| Side image | 4.995 s | −5 ms | 4.995 s | −5 ms |

### 4.1 Retain two adjacent candidates

On a sorted array, `searchsorted` finds an insertion point. Subtracting one from the right insertion point gives the last candidate at or before the command. The six commands in this example each have an image on both sides, so we can compare the two candidates directly.

```python
import h5py
import numpy as np

with h5py.File(lab / "source.h5") as raw:
    t = raw["timestamp"][:]
    s = raw["time/top"][:]

right = np.searchsorted(s, t, side="right")
left = right - 1
closest = np.where(s[right] - t < t - s[left], right, left)
print(left.tolist())     # [0, 2, 4, 6, 8, 10]
print(closest.tolist())  # [1, 3, 5, 7, 9, 11]
```

Video decoding proceeds sequentially. [`_matches`](robodatakit/conversion_model.py) maintains a pair of candidates as commands advance. When the right candidate becomes available, it moves to the left and the reader fetches the next sample. Each input advances once, so matching $N$ commands to $M$ observations takes $O(N+M)$ time. The reader checks the remaining timestamps and images even after matching the last command.

Three additional checks protect the resulting pairs.

1. Every clock must be finite and strictly increasing. Command times must support constant-rate playback. At frequency $f$, the difference between actual relative time and $i/f$ must be at most $\min(0.001,0.05/f)$ seconds. Inspect the source if the controller appears to have missed cycles.
2. Each observation may be used once. Missing candidates, repeated images or excessive absolute skew stop conversion at the affected episode and frame. The default limit is half a control period, or $500/f$ ms. At 10 Hz this is 50 ms.
3. Time calculations use double-precision seconds with a one-microsecond tolerance for rounding. Tie handling accounts for precision at large clock values. The verification tolerance remains one microsecond when absolute nanosecond times are converted to seconds.

### 4.2 Check which side of the command the closer image falls on

```bash
robodatakit convert lab11/source.h5 --mapping lab11/mapping.json \
  --alignment nearest --to lerobot --output lab11/nearest --report lab11/nearest.json
```

```python
for name in ("causal", "nearest"):
    report = json.loads((lab / f"{name}.json").read_text())
    cam = report["details"][0]["cameras"][up]
    print(name, cam["available"], cam["selected"], cam["unused"],
          round(cam["max_abs_skew_ms"]), cam["future_frames"])
# causal 12 6 6 30 0
# nearest 12 6 6 20 6
```

Both methods use six overhead images. Nearest matching reduces maximum absolute skew from 30 to 20 ms while assigning a future image to every command. Comparing both results is informative when assessing clock agreement. Use `causal` when training must reproduce what the robot could see at execution time. To verify a nearest-match export, pass the same `--alignment nearest` and skew threshold to `verify-conversion`.

Tighten the default mode to `--max-skew-ms 25`. The first overhead image is 30 ms early and the next is in the future. Conversion identifies `episode 0 observation.images.up frame 0`, leaves the source intact and publishes no partial dataset at the destination.

## 5. Preserve playback time and acquisition time

### 5.1 Write LeRobot from HDF5

With six aligned examples, the player should start at zero and the second command should follow the first by 0.1 seconds. [`_piece`](robodatakit/convert_lerobot.py) reindexes each episode. If earlier episodes contain $b$ rows and the local frame index is $i$, the global index is $b+i$. The numeric table uses `timestamp` equal to $i/f$. The concatenated video for each camera plays at $(b+i)/f$.

A video presentation timestamp (PTS) counts integer ticks. Multiplication by the duration of a tick gives playback time. [`_write_camera`](robodatakit/convert_lerobot.py) initially assigns each frame its global row index in ticks of `1 / fps` seconds. The MP4 container may change the tick duration, so verification converts the timestamps back to seconds using the [actual time base](https://pyav.org/docs/develop/api/time.html).

The new video uses lossless `libx264rgb` encoding. This permits exact pixel comparisons after decoding, usually at the cost of larger files. For a previously compressed recording, the reference pixels are the RGB values obtained by decoding the source.

[`write_tables`](robodatakit/clean_tables.py) stores episode boundaries, the task vocabulary and statistics. It also produces a provenance table with playback and acquisition times in the same row. Read the first row to trace the decision.

```python
import pyarrow.parquet as pq

rows = pq.read_table(lab / "robot/robodatakit/lineage.parquet")
first = rows.slice(0, 1).to_pylist()[0]
for key in ("episode_index", "frame_index", "timestamp", "output_pts_s",
            "source_episode", "source_frame", "source_timestamp", "state_time",
            f"{up}/source_pts_s", f"{up}/skew_ms"):
    print(key, round(first[key], 6))
```

| Question about the first row | Fields | Values |
|---|---|---|
| Where does playback start? | `episode_index`, `frame_index`, `timestamp`, `output_pts_s` | All zero |
| Which measurement does it represent? | `source_episode`, `source_frame` | Frame 0 of demonstration 7 |
| How far apart are the command and state measurement? | `source_timestamp`, `state_time` | 5.000 s and 4.990 s |
| When did the overhead camera capture the image? | `observation.images.up/source_pts_s`, `observation.images.up/skew_ms` | 4.970 s, or 30 ms early |

Move the complete `robot/` directory together. LeRobot reads the standard tables and videos. Reverse conversion also uses the metadata and provenance under `robodatakit/`. Later [cleaning and curation](robodatakit/conversion_lineage.py) recover acquisition times by input row and check which images were selected during re-encoding. Otherwise, resetting playback time could hide a 20 ms delay. Training also checks measurement time and rejects future state readings.

### 5.2 Reconstruct HDF5 from LeRobot

[`read_lerobot`](robodatakit/convert_lerobot.py) uses the episode manifest to locate numeric shards and camera intervals. For a video segment beginning at $a$ seconds and ending at $b$, it accepts only frames in $[a,b)$. In a shared video, the image at the right boundary belongs to the next episode.

For directories created by this converter, the reader checks playback time and frame index before restoring acquisition times from the provenance table. Standard LeRobot v3 recordings that contain only playback times use episode-relative numeric times and video times relative to each segment start. That checks correspondence within the files. Hardware exposure delay still requires measurements from the recorder.

Single-precision timestamps introduce a subtle issue when provenance is absent. At 10 Hz, frame 321 should occur at 32.1 seconds. A single-precision representation of 32.099998474 seconds can make an on-time image appear over a microsecond late. `_clocks` rebuilds a regular timeline in double precision only when **every** value equals the single-precision representation of `i / fps`. If any row contains genuine jitter, the reader preserves the whole measured column.

[`write_hdf5`](robodatakit/convert_hdf5.py) gives each continuous episode a separate group. The file follows the `robodatakit.hdf5/1` convention and stores shared metadata in the root attribute `meta_json`. The version marker lets the reader recognize the layout on the next import, so `--mapping` is optional for these files.

```text
aligned.h5
└── episodes/000000                         source_episode = 7
    ├── source_frame, task_index            [6] int64
    ├── timestamp, state_timestamp          [6] float64
    ├── state                               [6, 2] float64
    ├── action                              [6, 2] float32
    └── cameras
        ├── observation.images.up
        │   ├── timestamp                   [6] float64
        │   └── rgb                         [6, 48, 64, 3] uint8
        └── observation.images.side
            ├── timestamp                   [6] float64
            └── rgb                         [6, 48, 64, 3] uint8
```

`_write_camera` stores each image in a separate gzip-compressed [HDF5 chunk](https://docs.h5py.org/en/stable/high/dataset.html#chunked-storage). Reading the third image decompresses only its chunk. Additional episodes use groups `000001`, `000002` and so on, each with its own `source_episode`.

## 6. Verify that the same decisions survived conversion

Six rows and twelve images cannot distinguish causal matching from nearest matching. Replacing every overhead image with its successor preserves the counts, shapes and frame rate. We need an expected result derived independently from the input.

[`convert` and `verify_conversion`](robodatakit/conversion.py) share the same comparison logic. The former reads back staged output before publication. The latter reopens the source and destination from disk. Only the **source** undergoes the requested alignment. The verifier reads the **destination** in stored order, row by row. Matching it a second time could skip a spurious image.

| Level | Required agreement | Example failure |
|---|---|---|
| Dataset | Task vocabulary, axis names and order, units, control mode, calibration, rate and partitions | Swapped joint labels or a validation episode in training |
| Episode | Count, source episode and frame identifiers, task indices and row count | Joining segments across a cut |
| Numeric arrays | State and action shapes, floating-point types and every value | Lost precision, swapped columns or a changed command |
| Time | Source command, state and camera times within one microsecond, with consistent playback indices | Correct playback with a shifted source clock |
| Images | Per-view counts, shapes, types and every RGB value | Swapped frames, exchanged color channels or a changed pixel |

LeRobot verification also checks per-episode statistics and the merged `meta/stats.json`. The verifier recomputes numeric statistics from the tables and color statistics from histograms accumulated during decoding. Statistics can expose stale metadata. A permutation of the images preserves their histogram, so a frame-by-frame comparison remains essential.

### 6.1 Test selection against a known sequence

In this example the correct overhead indices are 0, 2, 4, 6, 8 and 10. Compare the original array directly without calling the matcher. The slice `[::2]` is specific to this example. Different camera rates or origins require a new derivation from timestamps.

```python
with h5py.File(lab / "source.h5") as raw, h5py.File(lab / "aligned.h5") as out:
    group = out["episodes/000000"]
    assert group.attrs["source_episode"] == 7
    for key in ("state", "action", "timestamp", "state_timestamp"):
        before = raw[mapping[key]]
        assert group[key].dtype == before.dtype
        np.testing.assert_array_equal(group[key][:], before[:])
    top = group[f"cameras/{up}"]
    np.testing.assert_array_equal(top["timestamp"][:], raw["time/top"][::2])
    np.testing.assert_array_equal(top["rgb"][:], raw["observations/images/top"][::2])
```

### 6.2 Change one pixel and identify the failure

Make a copy and change only the red channel of the first pixel in the final side image. The original `aligned.h5` remains read-only throughout.

```python
from robodatakit import verify_conversion

with h5py.File(lab / "aligned.h5", "r") as src, h5py.File(lab / "changed.h5", "x") as dst:
    for key, value in src.attrs.items():
        dst.attrs[key] = value
    src.copy("episodes", dst)
    pixels = dst["episodes/000000/cameras/observation.images.side/rgb"]
    pixels[5, 0, 0, 0] ^= 1

try:
    verify_conversion(lab / "robot", lab / "changed.h5")
except ValueError as exc:
    print(exc)
    assert "observation.images.side frame 5: RGB mismatch" in str(exc)
else:
    raise AssertionError("Expected the modified pixel to be detected")
```

Verification reports `episode 0 observation.images.side frame 5: RGB mismatch`. This identifies the source image to inspect. You can also run conversion from Python, examine the report by episode and pass the verified directory to training.

```python
from robodatakit import convert

result = convert(lab / "aligned.h5", lab / "rebuilt", to="lerobot")
assert result["verified"] and result["images_checked"] == 12
print(result["details"][0]["cameras"][up]["future_frames"])  # 0
```

## 7. Revisit the cut in the SO-101 demonstration

The [cleaning tutorial](CLEAN.md) uses a simulated review to remove frames 124 through 127 from a real 266-frame recording. The first frame of the second segment comes from source frame 128. Both segments share an origin, yet training windows must stop at the cut.

After generating `so101-trim/` in the cleaning tutorial, run these commands from the same directory.

```bash
robodatakit convert so101-trim --to hdf5 --output lab11/so101.h5
robodatakit convert lab11/so101.h5 --to lerobot --output lab11/so101-robot
robodatakit verify-conversion so101-trim lab11/so101-robot
```

In the [pinned recording](reference/SO101-NOTICE.md), the segments retain 124 and 138 commands. Verification compares 524 images across both cameras. The [official LeRobot 0.4.4 environment](CLEAN.md) from the cleaning tutorial lets you inspect the output through the training reader.

```bash
python tests/verify_lerobot.py lab11/so101-robot --all
```

The [independent reader](tests/verify_lerobot.py) uses PyAV to decode each image and requests the previous, current and next action for every row. All 262 rows were readable and the statistics passed verification. The last row of the first segment receives padding for the next command. The first row of the second receives padding for the previous command. Source frames 123 and 128 are adjacent on disk, yet the model can still distinguish the two motions.

Return to the command at 5.000 seconds. Its training row now leads back to a joint measurement at 4.990 seconds, an overhead image at 4.970 seconds and a side image at 4.995 seconds. If the overhead image enters a recording only at 5.012 seconds, which timestamp should determine the match? [The next chapter](INTEROP.md) follows that late write through a message log and a sequence of training steps.

[Guide](GUIDE.md) · [Roadmap](ROADMAP.md) · [Conversion tests](tests/test_conversion.py)
