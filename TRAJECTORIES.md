# RoboDataKit v2.5 · What could the policy see when it chose an action?

A robot starts a decision at 5,266.7 milliseconds. Its color camera captures an image at that exact instant. The image reaches the policy 25 milliseconds later. A training example that pairs the action with this image gives the learner information the original policy could not use.

This problem recurs throughout the [asynchronous sensor experiment](LATENCY.md). On four paths, choosing the latest exposure at each decision would select **3,350 color images and 3,350 depth readings still in transit**. Replaying delivery leaves zero premature selections across 10,810 decisions. We can now turn those decisions into training examples and trace each example back to its source.

## Reconstruct the experiment

Run these commands from a checkout in a fresh environment. The example generates all recordings locally on the CPU.

```bash
python -m pip install '.[convert]'
python examples/trajectory_lab.py lab25
robodatakit trajectory-verify lab25/dataset
```

The [example](examples/trajectory_lab.py) reuses the [path grid](examples/failure_plan.json) and [timing profiles](examples/latency_profiles.json). Each path has two steering controllers, two sensor conditions and four timing profiles. This gives 16 variants per path and 64 episodes in total. The [data card](docs/trajectory-data-card.md) lists the paths, the split and the action counts.

The example saves the input list in `lab25/plan.json` and a LeRobot v3 dataset in `lab25/dataset`. To rebuild the same episodes with a different amount of context, use a new output directory. The following example gives the learner eight observations and three action targets per decision.

```bash
robodatakit trajectory-build lab25/plan.json --output lab25/short-targets \
  --history 8 --horizon 3 --validation-fraction 0.25 --seed 24
robodatakit trajectory-verify lab25/short-targets
```

The rest of this chapter follows the default four observations and six targets.

## Follow one image into a decision

An **anchor** is the decision whose action we want to predict first. Consider anchor 78 in episode 23. The color camera records red, green and blue channels (RGB) at 30 frames per second. Depth arrives from a separate sensor sampling at 10 hertz. The policy has 15 opportunities to start a decision each second.

![Episode 23, decision 78. RGB 156 and depth 51 have arrived. Three newer measurements remain in transit. Four observations end at the anchor and six targets start there.](reference/decision-window.svg)

The [timeline generator](examples/plot_window.py) finds the exported episode by the digest of `p11-s08-f81-fixed-burst.json`. It reads the sensor and window indices from the published tables. All indices start at zero.

| Packet | Capture tick | Arrival tick | State at decision tick 15,800 |
|---|---:|---:|---|
| Depth 51 | 15,300 | 15,525 | Selected |
| RGB 156 | 15,600 | 15,675 | Selected |
| Depth 52 | 15,600 | 15,825 | In transit |
| RGB 157 | 15,700 | 16,225 | In transit |
| RGB 158 | 15,800 | 15,875 | In transit |

This run uses 3,000 ticks per second. Depth 52 misses the decision by 25 ticks, or 8.33 milliseconds. RGB 157 arrives after RGB 158, so it cannot replace the newer image when it eventually arrives.

The [sensor queue](robodatakit/scenario_timing.py) handles deliveries before decisions at the same tick. It retains the newest delivered capture on each channel, discards stale readings and drops the older channel if the two exposures are too far apart. Here the capture times of the selected packets differ by 300 ticks. That equals the allowed 100 milliseconds, so both qualify.

The [replay verifier](robodatakit/scenario_async.py) reconstructs that queue, the tracker and the commands. The [exporter](robodatakit/trajectory_alignment.py) uses the selected indices from the verified decision. For every selected packet it requires

$$
t_{\mathrm{capture}} \leq t_{\mathrm{arrival}} \leq t_{\mathrm{start}}.
$$

The last inequality matters even when a command takes time to compute. At anchor 78 inference completes at tick 15,920 and the robot applies the request at tick 15,965. Depth 52 arrives before both events. The policy has already committed to its inputs.

The comparison in the opening paragraph changes only the lookup rule on these same traces. For each sensor, `alignment_counts` finds the latest capture at or before the start and checks whether delivery comes later. The counts measure unavailable inputs. Estimating their effect on a learned policy would require a separate training experiment.

## Represent a decision in LeRobot

The [dataset builder](robodatakit/trajectory_dataset.py) maps one trace to one episode and one started decision to one row. A busy worker may miss a scheduling opportunity. That opportunity creates no row. Two decisions can also reuse a depth reading, as decisions 77 and 78 do here.

| LeRobot field | Value at a decision | Source |
|---|---|---|
| `observation.images.front` | 120 × 160 color image | Projected landmarks from the selected RGB packet |
| `observation.state` | 12 single-precision values | Track state, estimates, sensor validity, measurement ages and elapsed time |
| `action` | One of `[1,0,0]`, `[0,1,0]` or `[0,0,1]` | Requested activity in the order `wander`, `approach`, `wait` |
| `task_index` | Index into the task vocabulary | Recorded policy type |
| `timestamp` | Local frame index divided by 15 | Regular playback clock |

The simulator records landmarks. The exporter draws visible points and links on the original 640 × 480 grid and samples every fourth pixel along each axis. To project into the exported image, divide both focal lengths and both principal point coordinates by four. The original camera parameters remain available per episode. The depth input is the nearest valid radial measurement in meters.

The state begins with the tracking flag, range validity and range, bearing validity and bearing, then the color detection flag. The remaining values describe image presence and age, depth validity, depth and its age, then seconds since the previous decision. Missing measurements use zeros with separate validity flags. A delivered image with no person retains its background. A missing or masked image is black. The [state definition](robodatakit/trajectory_alignment.py) fixes the field order and units.

The [LeRobot writer](robodatakit/convert_lerobot.py) stores numeric rows in Parquet and lossless color video in a shared file. Regular playback keeps every row addressable by frame index. For elapsed time, use `elapsed_s` or the integer events in `robodatakit/trajectories/frames.parquet`. In the 100 millisecond inference condition, consecutive decisions can be two scheduling periods apart.

The labels describe what the policy requested. Of the 10,810 requests, 10,780 reached the robot and 30 remained pending at the end of a run. A pending request still supplies an imitation target. The event table keeps the scheduled completion, delivery, actual application and status for analyses of executed motion. The reader exposes only observations, targets and their masks.

## Reserve whole paths before constructing windows

Each path appears in 16 episodes. Shuffling individual rows would let adjacent views of the same crossing enter both partitions. Shuffling episodes could still expose a held-out path through another delay profile.

The [splitter](robodatakit/trajectory_split.py) links traces that share a planned ground path, a complete sequence of observed states and projected landmarks, a measured gait signal or a declared recording session. It compares the ordered turns of a path after removing pauses and straight subdivisions. Two traces that end before their planned routes diverge can still match through their observations.

Links propagate. If two paths share a session and one also appears with a second controller, all three runs stay together. An exact replay of the same configuration and action sequence is a duplicate, even if its filename or session label changes. The builder rejects that input. At least two independent groups must remain.

For a requested validation fraction $q$ and $N$ episodes, the splitter enumerates the episode counts attainable by adding whole groups. It chooses the nonempty proper subset closest to $qN$. A seed orders the groups reproducibly when several subsets reach the same count. The example reserves the path that starts at 3.6 meters. Seed 24 selects its 16 episodes. They contain 2,466 of 10,810 decisions because the runs have different lengths.

### Check for repeated inputs across paths

Two different paths can share an opening sequence or a long empty view. The [history audit](robodatakit/trajectory_windows.py) hashes the decoded image and state at each decision. A rolling sequence of these digests identifies a history. Its length determines the padding mask. The audit counts validation anchors that match any training history, independent of the requested action.

To see why this matters, keep all four paths and change only the split seed to the command’s default.

```bash
robodatakit trajectory-build lab25/plan.json --output lab25/shared-start --seed 25
```

| Held-out path in meters | Validation windows | Exact input matches in training |
|---|---:|---:|
| 3.2 forward, 2.0 right | 3,265 | 2,479 |
| 3.6 forward, 1.4 left | 2,466 | 0 |

The first partition shares the 3.2 meter start with a training route. Both people stand still for the first five seconds. Repeated views after a track loss also contribute matches. The published example requires zero exact matches. For other collections the command reports `matching_validation_histories` so the reader can inspect repeated observations, including legitimate periods of inactivity.

The writer places training episodes first. The ranges `0:48` and `48:64` exclude their upper endpoints. LeRobot’s `meta/stats.json` describes the full export. For learning, `train_stats.json` pools only training episodes and counts each decision once, before window overlap can change its weight.

## Read the observation history and action sequence

Let $i$ be the anchor, $H$ the history length and $A$ the number of targets. The reader pairs observations $o_{i-H+1}, \ldots, o_i$ with requested activities $a_i, \ldots, a_{i+A-1}$. These offsets count decisions. Each state carries the elapsed time needed to interpret irregular intervals.

The [window index](robodatakit/trajectory_windows.py) uses `-1` for positions outside the episode. The reader fills those slots with zeros and returns a mask with `True` for each real slot. It never indexes an array with the padding marker. An outage inside an episode remains a real decision with its own sensor validity flags.

Run the Python examples below in the same session after reconstruction.

```python
from pathlib import Path
import pyarrow.parquet as pq
from robodatakit.trajectory_dataset import open_trajectories

root = Path("lab25/dataset")
data = open_trajectories(root)
tables = root / "robodatakit/trajectories"
anchor = [("episode_index", "=", 23), ("frame_index", "=", 78)]
frame, = pq.read_table(tables / "frames.parquet", filters=anchor).to_pylist()
window, = pq.read_table(tables / "windows.parquet", filters=anchor).to_pylist()
assert (frame["rgb"], frame["depth"], frame["start"]) == (156, 51, 15800)
assert window["history"] == [75, 76, 77, 78]
assert window["horizon"] == [78, 79, 80, 81, 82, 83]
```

The first training example has one real observation. The final example in each episode has one real target. The reader keeps the last $H$ decoded images in memory and emits one sample at a time.

```python
sample = next(data.samples("train"))
assert sample["observation.images.front"].shape == (4, 3, 120, 160)
assert sample["observation.state"].shape == (4, 12)
assert sample["action"].shape == (6, 3)
assert sample["observation_mask"].tolist() == [False, False, False, True]
assert data.train_stats["observation.state"]["count"] == [8344]
```

To compute a loss, use the action mask to select real targets. As a reproducible baseline, predict the training frequency of each activity at every position. The mean of each one-hot action column gives that frequency. The calculation below evaluates the average negative log probability over valid validation targets. Overlapping windows can score one decision at several prediction offsets.

```python
import numpy as np

prior = np.asarray(data.train_stats["action"]["mean"])
loss, count = 0.0, 0
for item in data.samples("validation"):
    labels = item["action"][item["action_mask"]].argmax(axis=1)
    loss -= np.log(prior[labels]).sum()
    count += len(labels)
print(count, round(float(loss / count), 4))
```

This gives 14,556 valid targets and a mean loss of 0.6175 using natural logarithms. The calculation tests masking and training-only statistics.

For a learned policy, pass the images, states and observation mask to the model. Use the target actions and action mask only when computing the loss. Keep `data.train_stats` fixed during validation. The [native reader test](tests/test_trajectory_dataset.py) also opens the export with LeRobot 0.7.1 and compares decoded images and vectors. When using that reader directly, pass the desired episode indices explicitly.

## Audit a new collection

A plan lists paths relative to its own directory. This example selects two independent paths from the generated recordings. Save it as `lab25/pair.json`.

```json
{
  "sources": [
    {"trace": "traces/p11-s08-f81-fixed-burst.json", "session": "crossing-a"},
    {"trace": "traces/p11-s16-f81-fixed-burst.json", "session": "crossing-b"}
  ]
}
```

Use `robodatakit trajectory-build lab25/pair.json --output lab25/pair` to export the pair. For measured motion, add `"motion": "body.csv"` to the corresponding source. Give all fragments of a recording the same session name. The default [timing study](LATENCY.md) saves variants of a single path. Use `--save-traces` on a multi-path study to retain additional independent groups.

The builder verifies the source traces and writes to a temporary directory. Before publication it reopens the output, reconstructs the split and every window, compares the event table and checks every numeric row and decoded image. A mismatch stops publication. The [regression tests](tests/test_trajectory_dataset.py) substitute a packet still in transit, point a history into the future and change a later policy decision. Only the last change is a valid new recording. Its earlier inputs remain identical while its targets change.

The version digest binds the format, ordered source digests, session labels, split assignments and window settings. Record the digest printed by the build. Supply it to `trajectory-verify` with `--version` to check that a later training run uses the intended collection. The export carries compressed traces and any processed gait samples needed for replay. Those traces include evaluator geometry and may contain source annotations. Review them before sharing a recording.

## Check what the image reveals

The landmark experiment answers a timing question. A complementary question is whether a visible movement supplies evidence for a particular instruction. The [scene renderer](robodatakit/trajectory_render.py) moves the same camera through the same room twice. Only the actor’s arm motion changes. Each pixel takes its color, optical-axis depth and actor label from the nearest surface along the camera ray.

![At 0.7 and 1.0 seconds a partition conceals the resting glove. Raising the arm reveals the glove in the color, depth and actor views.](docs/gesture.png)

The glove is visible in 2 of 18 resting frames and 15 of 18 waving frames. A rule that looks for a raised glove reversing direction changes its response at frames 10, 12 and 15. A survey rule that looks for the teal jacket changes no responses. Both rules read only color images through the current frame. The [control tests](tests/test_trajectory_render.py) check the wrist projection, occlusion and depth, then remove the glove pixels and repeat the decision.

These paired clips live in `lab25/gesture`, separate from the 64 training episodes. They provide an image-based control for studying how a future detector changes the observations available to a policy.

The [visual perception experiment](PERCEPTION.md) returns to the 16 held-out episodes. It asks how accurately a robot can estimate distance from an image once we know the image reached the policy in time.

[Data card](docs/trajectory-data-card.md) · [Reference results](reference/trajectory-lab.json) · [Guide](GUIDE.md) · [Command reference](docs/README.md)
