# Data card · Mobile activity prediction

## Task and source

Predict a mobile robot’s next six requested activities from its four most recent observations. Each example ends at a decision in the [asynchronous simulator](../LATENCY.md). A rule policy searches for a person, approaches the tracked person and waits briefly after losing the track. Fixed steering and pursuit convert requests into motion. All people, gait signals, observations and actions in this collection are synthetic.

Reconstruct the collection with `python examples/trajectory_lab.py lab25` after installing `.[convert]`. The `trajectory-lab` artifact from the Python 3.12 workflow includes the same file layout. Run `robodatakit trajectory-verify lab25/dataset` to check an extracted copy. The [walkthrough](../TRAJECTORIES.md) explains the clocks and includes a reader example.

## Route selection

The [experiment](../examples/trajectory_lab.py) takes four paths from the [outage grid](../examples/failure_plan.json). Coordinates are in meters. The person starts on the forward axis, waits five seconds and then moves laterally for one second. Positive lateral displacement is to the robot’s initial left.

| Start distance | Lateral displacement | Episodes | Partition |
|---:|---:|---:|---|
| 2.8 | −1.4 | 16 | Training |
| 3.2 | +0.7 | 16 | Training |
| 3.2 | −2.0 | 16 | Training |
| 3.6 | +1.4 | 16 | Validation |

Each path combines two controllers with clean sensing or a simultaneous color and depth outage over reference frames 80–82 at 15 hertz. Each combination runs under four [timing conditions](../examples/latency_profiles.json). These are synchronous sensing, 100 milliseconds of inference, 100 milliseconds of command delay and a mixed pipeline with separate camera rates and an out-of-order color packet.

The split reserves the longest starting distance. Seed 24 selects it at a validation fraction of 0.25. No validation history exactly matches a training history. The comparison includes decoded pixels, single-precision state values and padding. It excludes action labels. The holdout measures variation on one new path. Repeated views within an episode and paired variants are correlated.

## Composition

| Partition | Episode range | Windows | Approach | Wait | Wander |
|---|---|---:|---:|---:|---:|
| Training | `[0, 48)` | 8,344 | 5,348 | 428 | 2,568 |
| Validation | `[48, 64)` | 2,466 | 2,271 | 154 | 41 |

Each decision contributes one anchor. The table counts its first requested action once. Of the 10,810 requests, 30 remain pending at the end of a simulation. All 10,810 decisions select a color packet and 9,706 select a depth packet. A selected packet can carry an outage or an invalid measurement. State flags distinguish these cases from valid readings. See the [recorded counts](../reference/trajectory-lab.json).

## Storage and use

The dataset root is `lab25/dataset`. Standard LeRobot v3 tables store the state, requested activity and task index. One lossless video stores 160 × 120 landmark views. The depth feature is a scalar radial measurement. The local playback rate is 15 frames per second. Decision timing varies across and within runs.

The directory `robodatakit/trajectories/` under the dataset root contains the following evidence.

| File | Use |
|---|---|
| `manifest.json` | Bind each episode to its source digest, group and partition. Record the version with a training checkpoint. |
| `frames.parquet` | Join on episode and frame indices. Divide event ticks by the row’s `hz` to recover seconds. A null packet index means no selection. |
| `windows.parquet` | Read episode-local history and target indices. A value of −1 marks padding. |
| `train_stats.json` | Normalize from distinct training decisions. Color moments use the interval from zero to one. |
| `NNNNNN.json.gz` | Reconstruct a zero-based episode from its full trace, including calibration and evaluator geometry. |

Use only the observation history and its mask as policy inputs. Use the action sequence and its mask for supervision. The separate `lab25/gesture` directory holds two controlled rendering clips and their evaluator labels. Neither clip contributes a training or validation row.
