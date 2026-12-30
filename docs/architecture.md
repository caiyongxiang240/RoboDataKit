# How a recording becomes a policy decision

[Overview](../README.md) · [Command reference](README.md) · [Examples](../examples/README.md) · [Experiment records](../reference/README.md)

A robot issues commands at 10 Hz. Consider the command at 5.000 seconds. A camera captures images at 4.970 and 5.020 seconds. The second image is closer, but only the first existed when the robot acted. That choice matters at three boundaries. Conversion selects an observation. Training decides which observations a policy may use. Evaluation decides whether to follow the expert’s recorded path or let the policy choose the next move.

## 1. Preserve the observation behind a command

The [recording adapters](../robodatakit/conversion.py) read LeRobot v3, Hierarchical Data Format version 5 (HDF5), Reinforcement Learning Datasets (RLDS) and rosbag2 recordings from Robot Operating System 2 (ROS 2). The [common representation](../robodatakit/conversion_model.py) groups observations and commands into episodes. The default alignment selects the latest eligible measurement at or before each command.

```mermaid
flowchart LR
    A["Source recording"] --> B["Map fields and clocks"]
    B --> C["Align each decision"]
    C --> D["Write and reopen the export"]
    C --> E["Expected observations"]
    D --> F["Compare values and timing"]
    E --> F
```

The [two-camera example](../CONVERSION.md) produces six decisions and twelve images. The [message-based example](../INTEROP.md) shows why a final observation can have no outgoing command. Verification reopens the exported recording and compares the decisions with those expected from the source.

### Keep reviewed intervals traceable

For a LeRobot dataset, [`check`](../robodatakit/audit.py) inspects metadata and numeric frame tables. Adding a [trajectory profile](../TRAJECTORY.md) identifies intervals for review. [Synchronized playback](../REPLAY.md) connects each interval to camera frames. A [reviewer](../REVIEW.md) can then mark an alert as confirmed or dismiss it.

Removing an interval from the middle of an episode creates two fragments. Joining their endpoints would create a motion the robot never performed. [Cleaning](../CLEAN.md) writes continuous episodes and records the original episode and frame in `robodatakit/lineage.parquet`. [Curation](../CURATION.md) uses that common origin to keep related fragments together when assigning training and validation data.

| Output | What the next component reads |
|---|---|
| `train/` and `validation/` | Separate LeRobot datasets with independent indices and links to the original frames |
| `curation.json` | The selection configuration, selected episodes, split assignments and export details |
| `dataset.npz` and `manifest.json` from `vision-prepare` | Image arrays, state and action sequences, camera order and the identities of each split |

The [state training code](../robodatakit/training_data.py) uses the curated subsets directly. The [visual preparation code](../robodatakit/vision_data.py) checks image timing against the original and exported clocks before building a visual dataset. This second check prevents re-encoding from introducing a future observation.

## 2. Choose the experiment that can answer the question

An offline prediction uses observations from a recorded trajectory. A closed-loop trial executes a policy action and produces the next observation. Each requires a different source of evidence.

| Starting point | Training path | Evaluation |
|---|---|---|
| Reviewed robot recordings | `vision-prepare` builds a visual dataset from the curated splits. | [Compare predicted and recorded commands](../VISION.md) on held-out episodes. |
| Simulated planar reaches | [`make_reach_demo.py`](../examples/make_reach_demo.py) generates demonstrations and subsets for `train`. | [Compare prediction error and stopping success](../TRAINING.md) across target regions. |
| Simulated cube grasps | `grasp-demo` records expert actions and camera frames. `study` changes one data treatment per comparison. | [Match trials by training seed and object position](../STUDY.md). Check finger contact and sustained lift. |
| Mobile search and approach | `vla-scenario-demo` pairs observations with two instructions. `vla-train` learns to choose an activity. | [Change the controller or instruction](../CLOSED_LOOP.md). Verify stopping distance, lost tracks and time to recovery. |
| Visual perception | [Match detections](../robodatakit/perception_metrics.py) on camera footage and on images from verified [trajectory exports](../TRAJECTORIES.md). | [Rebuild the scene](../robodatakit/perception_replay.py) from initial conditions. Compare [tracking losses and stopping distances](../PERCEPTION.md) under paired inference delays. |
| Multi-person tracking | [Associate boxes](../robodatakit/identity_tracker.py) before joining camera annotations. A [target selector](../robodatakit/identity_policy.py) takes a reference box and emits one of the existing three activities. | [Verify the approach](../IDENTITY.md) against the intended person’s identity and distance at each confirming command. |
| Policy memory | The [decision loop](../robodatakit/memory_replay.py) passes the last two seconds of observations to a policy and applies its activity when inference finishes. Steering continues at 15 Hz. | [Replay the applied activities](../MEMORY.md) with another controller, then compare its path with fresh decisions on the same scene. |
| Policy iteration | The [simulation workers](../robodatakit/mining_store.py) store traces separately from scores. The [review queue](../robodatakit/mining_review.py) binds each decision to its development observations. | [Compare matched updates](../MINING.md) and record the selected checkpoints before scheduling the test paths. Check for repeated observations after evaluation. |
| Paired benchmark | The [scenario plan](../examples/benchmark.json) pairs policies by scene and training seed. [Retraining](../robodatakit/bench_fit.py) uses reviewed development decisions and selects a candidate on validation paths. | [Compare the policies](../BENCHMARK.md) on the reserved test paths. Count arrivals and searches after departure separately. |
| Evaluation integrity | The [audit](../robodatakit/bench_audit.py) links each call to its input history, source episode and active command. | The [execution check](../robodatakit/bench_events.py) integrates the controller output. The [comparison](../robodatakit/bench_statistics.py) keeps related paths together. |
| Paired scenes | The [scene generator](../robodatakit/pair_world.py) holds the policy, screen and sensor timing fixed as the target either continues along the path or leaves. | [Compare the two observation histories](../OBSERVABILITY.md) and trace the first difference to a policy call, a command and a change in pose. |
| Policy search | The [search plan](../examples/search.json) fixes the paired scenes and proposal budget. The [benchmark](../examples/benchmark.json) supplies the policy checkpoints. A [timer](../robodatakit/search_policy.py) controls how long the robot waits, scans and pauses after losing a track. | [Compare search methods](../SEARCH.md) by arrivals on returns and timely turns on departures. Freeze the finalists before validation. |
| Active perception | The [study plan](../examples/active.json) assigns four new validation sessions. The [policy](../robodatakit/active_policy.py) uses recent sightings and camera poses to predict where to look. | [Compare search timing and turn direction](../ACTIVE.md) separately. Follow the requested turn to the heading change and the next camera view. |
| Target re-identification | The [scene generator](../robodatakit/reid_scene.py) varies clothing and motion. The [selector](../robodatakit/reid_selector.py) scores each detection and the possibility that none matches the enrolled person. | [Compare waiting and turning](../REID.md) after an uncertain match. Trace a wrong approach to a missed detection, an identity decision or a command. |
| Sensor fidelity | The [experiment plan](../robodatakit/fidelity_plan.py) supplies the camera with models of [body motion](../robodatakit/fidelity_motion.py), [detection errors](../robodatakit/fidelity_detector.py) and [depth errors](../robodatakit/fidelity_depth.py). | [Compare the sensor models](../FIDELITY.md) with held-out recordings, then evaluate the same identity rules on familiar and new paths. |

The [visual dataset reader](../robodatakit/vision_corpus.py) checks the stored arrays against their manifest. The task determines the action space. A grasp specifies a position and jaw opening. A mobile decision selects an activity. An adapter for a vision-language-action model binds the base model, training data, instructions and action schema in [`adapter.json`](../VLA.md). The evaluator checks that schema before execution.

In a mobile trial, the simulator projects the person into the camera and computes depth returns. The detector sees the sensor readings. The tracker passes a track identifier, range and bearing to the policy, and the controller converts its activity into motion. Only the evaluator uses the true distance to score an arrival.

A [verified replay](../robodatakit/scenario_diagnostics.py) reconstructs that path from the world settings and recorded decisions. A [matched intervention](../FAILURES.md) changes one input and generates the observations again. This distinction matters as soon as a steering change moves the camera.

The [asynchronous simulator](../robodatakit/scenario_async.py) gives each sensor its own clock. An [event queue](../robodatakit/scenario_timing.py) delivers packets in time order. The policy can read only packets that have already arrived. The drive continues to execute the previous command while the next one is in flight. A [timing study](../LATENCY.md) records both the input age and the outcome on the same path.

The [benchmark runner](../robodatakit/bench_runs.py) holds the scene, controller and timing fixed within each pair. Each robot moves its own camera, so a difference in steering can change every subsequent observation. The [comparison](../robodatakit/bench_analysis.py) locates the first difference in the observations, policy requests, applied activities, controls and poses. On development and validation paths, it tests possible explanations by changing one condition at a time and simulating the trajectory again.

The [integrity report](../INTEGRITY.md) reuses those traces. A single [observation index](../robodatakit/bench_overlap.py) compares benchmark calls with training examples and development probes. Only the original test pairs contribute to the estimated change in performance.

The [paired design](../examples/paired.json) asks when the same policy can distinguish two scenes. The [planner](../robodatakit/pair_plan.py) assigns entire motion families to development, validation or test before varying the camera delay, screen timing, starting side, shirt color and search direction. The evaluator keeps reserved test cases in a separate directory.

The [observation check](../robodatakit/pair_observe.py) compares every image and tracking state until the first difference. It rejects a difference that precedes delivery of an eligible sensor reading. It then compares the histories at actual policy calls. The [coverage report](../robodatakit/pair_analysis.py) separates conditions omitted from the design, incomplete pairs and completed pairs that remain indistinguishable.

The [search runner](../robodatakit/search_runs.py) reuses this observation check for each proposed timer. The [ledger](../robodatakit/search_ledger.py) reserves an attempt before the proposal arrives. If two runs propose the same timer, the [trace store](../robodatakit/search_traces.py) lets the second run reuse the simulations from the first. Both runs spend one attempt. The [adaptive proposer](../robodatakit/search_proposals.py) receives aggregate development results for the controls and its own earlier attempts.

The [active perception study](../ACTIVE.md) uses the same development scenes to select a timer and fit a [motion model](../robodatakit/active_memory.py). The model uses the robot’s pose at each camera exposure to place successive sightings in a common coordinate frame. The [simulator](../robodatakit/active_engine.py) delivers the search request and turn direction together. The [evaluator](../robodatakit/active_analysis.py) checks when the two scenes first yield distinct observations and when a policy call receives them.

The [identity study](../REID.md) reuses those activity policies. A reference box in the first image identifies the person to follow. For each new image, the selector compares the visible people with earlier sightings. When the match is uncertain, the [controller](../robodatakit/reid_engine.py) pauses the approach and can turn toward the predicted position. Only the [evaluator](../robodatakit/reid_analysis.py) uses the labels that identify each person in the simulation.

The [sensor study](../FIDELITY.md) changes the measurements that reach this selector. The [camera](../robodatakit/fidelity_camera.py) rotates the viewing rays at exposure time, forms candidate boxes and samples a depth error for each candidate. The [runner](../robodatakit/fidelity_runs.py) gives each identity rule its own detector history and controller. The rules share sensor seeds within a trial. In a closed-loop run the chosen command affects the next exposure. In `fidelity-render` the saved robot poses stay fixed, so differences between renders isolate changes in measurement.

For the grasp study, [`study.analyze`](../robodatakit/study.py) verifies the saved observations and recomputes the comparisons. The [statistics module](../robodatakit/study_stats.py) groups outcomes by training seed. The [figure generator](../examples/plot_alignment.py) uses the same results as the interactive report.

## 3. Follow a version into deployment

A collection distributed across workers needs a stable identifier before training starts. A **manifest** lists the files that belong together and the information required to verify them. The [batch processor](../INFRASTRUCTURE.md) and [distributed processor](../DISTRIBUTED.md) publish the same collection format. A worker can reuse a verified conversion even when it restarts on another machine.

```mermaid
flowchart TD
    L["Local workers"] --> C["Verified collection"]
    R["Ray workers and shared storage"] --> C
    C --> S["Pack decision windows into shards"]
    S --> T["Train a stream policy"]
    T --> V["Export and verify a release"]
    V --> M["Monitor predictions"]
    M --> H["Review incident clips"]
    H --> A["Train a candidate with accepted corrections"]
    S --> A
    A --> E["Compare on held-out sessions"]
```

| Identity | Evidence | What changes it |
|---|---|---|
| Collection | `versions/<version>.json` and `CURRENT` in the [batch store](../robodatakit/batch_store.py) | Changing a source recording or its conversion settings |
| Training stream | `manifest.json` and the [WebDataset archives](../robodatakit/stream_pack.py) | Changing the observation history or action horizon, even when the recordings stay fixed |
| Training run | `latest.pt`, `report.json` and an optional [experiment record](../EXPERIMENTS.md) | Changing the training seed, optimizer settings or input stream |
| Executable release | `policy.onnx` and the [release manifest](../DEPLOYMENT.md) | Changing the model, input contract or execution engine |

The [exporter](../robodatakit/deploy_export.py) accepts a local `stream-train` run or a numbered MLflow version of that policy. It checks predicted actions against PyTorch before publishing a release. The visual grasp and mobile experiments use their own task evaluators.

In the [monitoring example](../FEEDBACK.md), the existing controller continues to drive the actuators. The monitor publishes predictions on a diagnostic topic. A reviewer selects corrections, and the trainer combines them with original decisions. Separate validation sessions measure how the candidate performs before an operator chooses which version to activate.

[Run the three linked examples](../examples/README.md#from-training-to-monitoring) · [Inspect their recorded results](../reference/README.md)
