# RoboDataKit v0.1 · Which demonstration contains this frame?

A robot performs three grasps, each recorded in six frames. The first file contains two grasps and the second contains one. In the first file, the clock jumps from approximately 0.167 seconds back to zero. In the second, two consecutive readings both show 0.067 seconds. **Which pair makes it impossible to calculate velocity?**

Each demonstration forms an **episode**, identified by `episode_index`. Its clock may restart at zero. Only adjacent frames within an episode describe continuous motion. If those frames share a timestamp, dividing displacement by elapsed time gives a zero denominator.

The auditor therefore identifies the episode for each frame before it checks frame numbers, timestamps and actions.

## Compare two recordings of the same length

LeRobot v3.0 stores the dataset description, episode manifest and frame records separately. A frame here means one sampled row of measurements and commands, including the observed state (`observation.state`) and the controller output (`action`).

Run the following commands from the repository root on macOS or Linux with Python 3.12. If RoboDataKit is already installed, start with the data generator.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/make_demo.py demo-ok
robodatakit check demo-ok
```

The [generator](examples/make_demo.py) writes three episodes at 30 frames per second. The auditor reads 18 rows. Each episode starts at zero, and all three pass.

```text
PASS  episodes=3  frames=18  errors=0  warnings=0
```

Now change one action component and one timestamp, keeping the files, row counts and frame numbers the same.

```bash
python examples/make_demo.py demo-bad --broken
robodatakit check demo-bad --json report.json
```

The auditor writes `report.json` and exits with code `1` to indicate data errors. The [reference report](reference/broken.json) locates two failures. All indices are zero-based.

| Rule | Episode | Frame | File and row | Observation |
|---|---:|---:|---|---|
| `non_finite` | 1 | 2 | `file-000.parquet`, row 8 | The first component, `action[0]`, is `NaN` (not a number) |
| `time_order` | 2 | 3 | `file-001.parquet`, row 3 | This timestamp and the previous one both read approximately 0.067 seconds |

Why does the first error point to row 8 but frame 2? The episode manifest explains the difference.

## Locate a record with three indices

The example follows the [default LeRobot v3 layout](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3). Parquet stores tables by column. Each file holding part of the frame table is a **shard**.

```text
demo-bad/
  meta/info.json
  meta/episodes/chunk-000/file-000.parquet
  data/chunk-000/file-000.parquet
  data/chunk-000/file-001.parquet
```

`meta/info.json` declares episode and frame counts, sampling frequency and field specifications. The tables in `meta/episodes/` assign each episode to a shard and a global index range. The range includes its start and excludes its end.

| Episode | Data shard | Global range | Frame in episode | Row in file |
|---:|---|---|---|---|
| 0 | `file-000.parquet` | `[0, 6)` | 0–5 | 0–5 |
| 1 | `file-000.parquet` | `[6, 12)` | 0–5 | 6–11 |
| 2 | `file-001.parquet` | `[12, 18)` | 0–5 | 0–5 |

`index` counts from the start of the dataset, `frame_index` from the start of the episode and `row` from the start of the file. The first two obey a simple identity on every row.

```python
expected_index = dataset_from_index + frame_index
```

Frame 2 of episode 1 has global index 8 and happens to occupy row 8 of the first file. Frame 3 of episode 2 has global index 15 but occupies row 3 of the second file. Interpreting that row number as a global index would lead to a different grasp.

Read only the relevant columns with PyArrow to verify the reported values.

```python
from pathlib import Path
import pyarrow.parquet as pq

base = Path("demo-bad/data/chunk-000")
fields = ["index", "episode_index", "frame_index", "timestamp", "action"]
for file_id, row in [(0, 8), (1, 3)]:
    table = pq.read_table(base / f"file-{file_id:03d}.parquet", columns=fields)
    print(table.slice(row - 1, 2).to_pylist())
```

Each printout includes the preceding row. One action value suffices to identify an invalid component. Establishing time order takes two timestamps.

## Separate clock errors from sampling jitter

Let $\Delta t$ denote the elapsed time between consecutive frames in one episode and $f$ the sampling frequency in hertz. The ideal interval is $1/f$. The auditor checks that timestamps are finite and nonnegative and that time advances before evaluating the interval.

For positive intervals, the auditor flags jitter when the following inequality holds. The relative tolerance $\tau$ defaults to 0.20. An extra microsecond accommodates floating-point rounding.

$$
\left|\Delta t - \frac{1}{f}\right| > \frac{\tau}{f} + 10^{-6}\ \mathrm{s}
$$

At 30 frames per second the nominal interval is approximately 33.33 milliseconds.

| Interval within an episode | Result | Interpretation |
|---|---|---|
| 0 ms | `time_order` error | Both frames share a timestamp |
| 33 ms | Pass | The interval differs from nominal by about 1% |
| 45 ms | `time_interval` warning | Time advances, but the interval is about 35% too long |

`--tolerance` accepts values from 0 to 1. Setting it to 0.40 admits the last interval. The zero interval still fails. Measure jitter during stable operation before choosing a tolerance for review.

## Detect faults across batch boundaries

The [auditor](robodatakit/audit.py) keeps the manifest in memory and scans the original row order in batches of up to 4,096 rows. An interval can span two batches. The auditor retains the last row between batches and uses the episode identifier to determine whether the next row continues the same movement.

| Function | Invariant | Example failure |
|---|---|---|
| `load_info` | Version, default paths, sampling rate and vector definitions are valid | A matrix declared as a one-dimensional action |
| `Audit.read_manifest` | Episodes start at zero and occupy consecutive ranges of the stated lengths | Two episodes share one global index |
| `Audit.scan_file` | Each episode occupies consecutive rows in its assigned shard, with consistent indices and time | Wrong shard or skipped frame |
| `Audit.vectors` | State and action vectors have the declared lengths and finite values | Missing component or infinity |
| `Audit.run` | Observed shards, episode lengths and total rows agree with metadata | A listed shard is absent |

Both action and state must be nonempty, one-dimensional vectors of the declared `float32` or `float64` precision. Preserving row order exposes duplicate frames, reordered samples and interrupted episodes.

## Determine the scope of a failure

Losing a file that contains two episodes can trigger a missing-shard error, two episode length errors and a total row count error. **A single fault can violate several rules.** Inspect files and columns before investigating individual frames.

The Python interface returns all rule counts in `counts` and up to ten locations per rule in `examples`. The terminal displays the first ten examples by default.

```python
from robodatakit import check

report = check("demo-bad", tolerance=0.20)
print(report["counts"])
for item in report["examples"]:
    print(item["rule"], item["file"], item.get("row"), item["detail"])
```

Automated workflows can branch on the exit code.

| Code | Meaning | Next step |
|---:|---|---|
| 0 | Completed with `PASS` or warnings only (`WARN`) | Inspect warnings before proceeding |
| 1 | Completed with data errors (`FAIL`) | Locate the affected records or shards |
| 2 | Invalid arguments, unreadable input or report failure | Check paths, formats and write access, then rerun |

The auditor reads the source without modifying it. Choose a new report path outside the dataset to preserve previous results.

```bash
robodatakit check /path/to/dataset --tolerance 0.20 --json result.json
```

## Check 50 episodes in one file

The [SO-101 pick-and-place dataset](reference/SO101-NOTICE.md) stores 11,939 frames from 50 demonstrations in one frame table. The download script retrieves a pinned revision of the numerical tables and metadata. It requires `curl`, a network connection and a new destination directory.

```bash
sh examples/fetch_so101.sh so101
robodatakit check so101 --json so101-report.json
```

The [reference report](reference/so101.json) accounts for all 50 episodes with zero errors and warnings. An episode of $n$ frames supplies $n-1$ consecutive pairs. Together these episodes provide $11{,}939-50=11{,}889$ velocity intervals. Differencing the entire table would introduce 49 spurious intervals across episode boundaries.

The [motion report](reference/so101-motion.json) confirms that `trajectory.valid_windows.joint_speed` equals 11,889. With the intervals established, [v0.2](TRAJECTORY.md) asks when the gripper moves unusually fast.

<details>
<summary>Verify the audit rules</summary>

Run the following tests from the repository root.

```bash
python -m unittest discover -s tests -p 'test_audit.py' -v
```

The [tests](tests/test_audit.py) cover shared shards, clock resets, duplicate frames, fault locations, missing files and report protection. Pair each new failure case with a similar valid case. A clock reset within an episode and a fresh episode starting at zero should produce different results.

</details>

---

[Return to the RoboDataKit guide](GUIDE.md)
