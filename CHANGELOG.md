# Release history

## 3.6.0

- [Sensor modeling and simulation fidelity](FIDELITY.md) adds `fidelity-study`. Compare four identity rules on familiar and new paths as camera motion, detection errors and depth errors change the observations.
- The offline report compares simulated measurements with held-out recordings and shows paired decisions under a rigid camera and the combined sensor model. `fidelity-verify` replays the study and checks its [reference results](reference/fidelity.json).
- `fidelity-render` reconstructs color images, ideal range images and detections along a recorded trajectory. Change the sensor model while keeping the robot poses fixed.

## 3.5.0

- [Identity uncertainty and target re-identification](REID.md) adds `reid-study`. The robot can leave a person unmatched and turn to gather evidence. The offline viewer shows how each detection contributes to the identity decision and the next command.
- `reid-verify` reruns every recorded episode and checks the trajectories, paired comparisons and reports. The [reference study](reference/reid.json) measures how often each rule accepts a match and how long the robot approaches the wrong person.
- The [camera experiment](examples/identity_lab.py) accepts `--hota` to compute Higher Order Tracking Accuracy on two annotated videos. The [measurements](reference/reid-camera.json) separate detection accuracy from the consistency of track assignments.

## 3.4.0

- [Active perception and policy memory](ACTIVE.md) adds `active-study`. Compare a fixed timer with policies that use recent sightings to choose when and where to turn. The offline replay follows each prediction through the search request to the measured turn.
- The [reference study](reference/active.json) compares two rules for selecting a timer on the same development paths. Four separate validation sessions isolate the effects of search timing, turn direction and memory.
- `active-verify` checks the saved evidence against the reference results. Add `--replay` to rerun the simulations.

## 3.3.0

- [Policy search under a fixed budget](SEARCH.md) adds `search-plan` and `search-run`. Compare grid, random and adaptive searches on paired returns and departures. Resume an interrupted run from its ledger and saved simulations.
- `search-validate` compares the frozen finalists and controls on separate sessions. `search-verify` reconstructs the comparison from recorded proposals and traces. The [reference study](reference/search.json) includes seven searches.
- `search-confirm` evaluates the registered comparison once on a reserved motion family. The evaluator checks for repeated observation histories before releasing aggregate results. Existing benchmark plans and policy checkpoints retain their formats.

## 3.2.0

- [Paired scenes and observability](OBSERVABILITY.md) introduces `pair-plan` and `pair-run`. Replay a return beside a departure and inspect the first different image, tracking state, policy input, command and pose.
- `pair-verify` reconstructs the results from saved traces. The [reference study](reference/observability.json) covers 144 development pairs, revisits the 360 earlier probes and separates 16 depth and timing conditions.
- `pair-confirm` evaluates a frozen selection on a reserved motion family. The evaluator keeps the test manifest and traces separate from public reports. Existing benchmark plans, scores and archives remain unchanged.

## 3.1.0

- [Evaluation integrity](INTEGRITY.md) adds `benchmark-audit` and `benchmark-audit-verify`. Compare policy inputs across datasets and follow a request through delivery to measured motion in the offline report.
- The [reference audit](reference/integrity.json) preserves the 150 original outcomes, separates 360 development probes and reports paired differences by scene group.
- A private execution helper accepts an isolated sensor rig. Existing runs remain readable. The simulator revision changes, so exact replay of an older run requires its original environment.

## 3.0.0

- [Closed-loop policy evaluation](BENCHMARK.md) pairs mobile policies on a versioned scenario plan. `benchmark-run` records the observations, decisions and subsequent motion in a synchronized offline replay.
- `benchmark-fit` reconstructs reviewed decisions from development traces, compares four training variants on validation paths and exports the selected policy. `benchmark-verify` checks evidence, replays interventions and detects regressions on reserved paths.
- The [distributed example](examples/bench_cluster.py) checks that replacement workers recover completed simulations and reuse their traces when the recovery deadline changes. The [CPU profile](reference/bench-profile.json) measures the effect of recorded body motion on the sensor stream.
- The `benchmark` installation extra adds Pillow. The existing `benchmark` command retains its joint-state training interface.

## 2.9.0

- [Failure mining](MINING.md) traces failed approaches to individual activity proposals. `mining-collect` builds a development queue with camera replay, provenance and one-action interventions.
- `mining-train` accepts a human review or explicit simulated corrections. It compares four matched updates, records the validation decision before testing and reports repeated observation windows alongside searches after departure. `mining-verify` checks the saved comparison and its evidence.
- [Ray workers](robodatakit/mining_store.py) publish reusable simulation traces and scores to Amazon S3. The [local benchmark](examples/mining_cluster.py) interrupts a worker, checks recovery and measures the cost of changing a scoring deadline.
- Mirrored crossings now enroll the designated person from the corresponding side of the first camera view.

## 2.8.0

- [Policy memory](MEMORY.md) compares the recovery rule, two classifiers trained on matched examples and an optional SmolVLA adapter. Six scenes expose the interaction between memory, steering and inference delay.
- `memory-study` publishes an offline comparison, matched contrasts and compressed traces. A [recording](reference/memory-smolvla.json) supports replay of the model's decisions without local weights.
- `memory-verify` reconstructs the decision schedule and physical trajectory from recorded proposals. A frozen replay also checks its source run. Existing datasets and commands retain their formats.

## 2.7.0

- [Multi-person tracking](IDENTITY.md) assigns detections to tracks using motion and optional appearance cues. `identity-track` accepts local video and detector weights. `identity-score` locates switches, interruptions and returns in annotated tracks.
- `identity-study` compares three target selectors over 144 simulated approaches and writes a synchronized offline viewer. `identity-verify` reconstructs an individual run from its starting conditions.
- The [camera study](examples/identity_lab.py) reuses the two recordings and frozen detection threshold from v2.6. Existing commands, camera reports and the three policy activities retain their interfaces.

## 2.6.0

- [Visual perception](PERCEPTION.md) connects annotated camera footage to controlled experiments on the v2.5 validation path. `perception-camera` uses a local TorchVision checkpoint with the `vision` extra. `perception-score` matches saved detections and measures bearing and range errors.
- `perception-study` fits a detector on training images, scores delivered validation images and reruns the policy under paired delays. The `convert` extra supports the complete simulation and offline report.
- [Reference results](reference/README.md) cover two videos, 216 approaches and five interventions. Existing trajectory exports and timing traces retain their formats.

## 2.5.0

- [Closed-loop training data](TRAJECTORIES.md) converts verified latency traces to LeRobot v3 episodes. `trajectory-build` preserves the original event ticks, partitions related runs together and fits statistics on training episodes.
- `trajectory-verify` checks source identities, replays decisions and compares every exported state, action, image and window. The Python reader returns episode-local histories, action targets and padding masks.
- The [reconstruction](examples/trajectory_lab.py) produces a 64-episode corpus and two independent gesture clips. Existing latency traces and commands retain their formats. The new commands use the `convert` extra.

## 2.4.0

- [Asynchronous sensing](LATENCY.md) separates exposure, packet delivery, inference and actuation. `latency-run` records a timed trajectory. `latency-verify` checks causal ordering and reconstructs the run.
- `latency-study` compares sensor rates, delays and physical offsets on the v2.3 outage grid. A standalone report pairs each selected decision with the most recent baseline decision and summarizes 3,780 simulated approaches.
- The synchronous commands retain their timing and file formats. Timed runs use a separate schema. A study that uses `--motion` copies the original recording into its output directory for replay.

## 2.3.0

- [Failure analysis](FAILURES.md) reproduces 252 approaches and compares 162 additional trials that change heading retention, track expiry or the source of activity decisions. `failure-study` publishes matched outcomes, stage differences and a synchronized replay.
- `scenario` accepts frame indices for color and depth outages. `scenario-verify` reconstructs a run from recorded actions or a rule policy. `scenario-diff` checks both traces before locating differences.
- New traces record the format, tracking threshold, heading behavior and bearing validity. Fixed steering also records its target heading. Default behavior and the v2.2 trace reader remain compatible. The base package runs the complete study.

## 2.2.0

- [Closed-loop evaluation](CLOSED_LOOP.md) compares fixed steering and dynamic pursuit on identical person trajectories. The simulator accepts independent camera and depth calibration, timed sensor outages and recorded body motion.
- `scenario-eval` reports verified distances, losses, recovery delays and paired arrival times. `scenario-report` reconstructs synchronized camera views, depth returns and decisions from saved traces. Existing traces and the default fixed controller remain supported.
- The [mobile experiment](examples/scenario_lab.py) compares two language instructions on six scenes. The evaluator can hold a learned decision over multiple sensor readings while the controller continues to steer.

## 2.1.0

- [Language-conditioned policies](VLA.md) connect reviewed instructions to aligned visual demonstrations. `vla-train` stores low-rank updates for OpenVLA, SmolVLA or the CPU reference. `vla-predict` replays a validation decision and `vla-grasp` tests contact and retention in MuJoCo.
- The [simulation preview](SCENARIO.md) adds six mobile scenarios. `scenario` records a trajectory and `scenario-replay` reconstructs the camera views. `vla-scenario-demo` records two requests per starting pose and `vla-scenario` tests a learned activity policy.
- The [experiment](examples/vla_lab.py) and [reference results](reference/vla-lab.json) separate command error, grasp outcomes and track recovery. Existing visual corpora remain readable. Install the two pretrained model integrations in separate environments.

## 2.0.0

- [Online monitoring and policy updates](FEEDBACK.md) connect a verified policy to timestamped joint readings and camera frames in ROS 2. A separate topic carries predictions for inspection.
- The `feedback` extra adds Prometheus metrics. A [local monitoring stack](monitoring/compose.yaml) provisions a Grafana dashboard and five alert rules.
- `feedback-profile` records a reference distribution. `feedback-ros` saves bounded windows around persistent changes, command jumps and slow predictions. `feedback-inspect` and `feedback-review` preserve the link between each incident and its expert decision.
- `feedback-train` combines accepted corrections with previous decisions, evaluates a candidate on held-out sessions and offers a verified ONNX release after the error criterion passes. Activation remains explicit.
- The [two-camera experiment](examples/feedback_lab.py) and [recorded results](reference/feedback-lab.json) demonstrate the complete cycle. Existing stream, checkpoint and release formats remain compatible.

## 1.9.0

- [Policy deployment](DEPLOYMENT.md) exports a stream training run or a numbered local MLflow version to a self-contained ONNX graph. A release records its source, input schema, verified predictions and artifact digests.
- `deploy-verify` compares complete action sequences against PyTorch. `deploy-benchmark` measures paired calls with graph optimization disabled and enabled. NVIDIA hosts can also build and verify a TensorRT 10 engine.
- `deploy-serve` runs one FastAPI process with named cameras, version checks and authenticated switching. The [two-camera example](examples/deployment_lab.py) exercises live rollback and records [model and request times](reference/deployment-lab.json).
- The `deploy` extra supports export and benchmarking. The `serve` extra runs an existing ONNX release without training dependencies. Existing commands and training records retain their formats.

## 1.8.0

- [Experiment tracking](EXPERIMENTS.md) adds `stream-train --experiment`. A run records its resolved parameters, collection and stream identifiers, training source, environment, batch order and model digests. Rank zero records global measurements after each epoch.
- The optional `experiments` extra adds local MLflow tracking and policy registration, plus offline or explicitly enabled online Weights & Biases runs and artifacts. Existing streaming commands retain their defaults.
- `experiment-compare` groups compatible runs and writes a standalone report. `experiment-reproduce` retrains from the original seed or parent checkpoint and checks the recipe, per-rank sample order, loss history and learned weights.
- The [two-camera experiment](examples/experiment_lab.py) verifies both registered policies against native predictions. The [recorded results](reference/experiment-lab.json) include an exact replay of the second run.

## 1.7.0

- [Streaming and distributed training](STREAMING.md) adds `stream-pack`, `stream-publish`, `stream-train` and `stream-benchmark`. The optional `streaming` extra installs PyTorch, WebDataset and the S3 client. Packing also uses `convert`.
- A new stream manifest binds a dataset version to causal training windows, optional camera images, channel statistics and verified shards. Existing collections and split assignments retain their formats.
- PyTorch workers prefetch disjoint shards and share a bounded local cache. Distributed training weights uneven batches by decision count and records an epoch checkpoint for recovery.
- The [two-process example](examples/stream_lab.py) checks an uneven training epoch. The [loader benchmark](reference/stream-benchmark.json) measures startup, later batch waits and throughput on a single host with emulated S3.

## 1.6.0

- [Distributed processing](DISTRIBUTED.md) adds `s3-stage`, `ray-batch`, `s3-verify` and `s3-fetch`. A replacement worker can resume from shared recording checkpoints without access to the original files.
- Ray limits outstanding tasks and retries lost workers. Each task retries temporary transfer failures separately. Conditional writes protect the current version when two coordinators overlap.
- The [replacement experiment](examples/ray_lab.py) checks that a local conversion and a restored collection have the same version. The [benchmark](reference/distributed-benchmark.json) compares fresh conversion, partial recovery and full reuse on a single host with two Ray compute nodes.
- Local commands retain their existing dependencies and collection format. The `distributed` and `emulator` extras are optional.

## 1.5.0

- [Versioned batch conversion](INFRASTRUCTURE.md) adds `batch`, `batch-verify`, `batch-diff` and `batch-select`. Workers process independent recordings in bounded groups. A verified recording remains reusable if a later recording fails.
- Cache keys include source and mapping contents, conversion settings, implementation and runtime. Readers can pin immutable manifests. The current version changes only after all recordings pass verification.
- The [benchmark](reference/batch-benchmark.json) records three repetitions of serial and parallel conversion, a planned interruption, recovery and full cache reuse. The benchmark checks version equality before summarizing performance.
- The [guide](GUIDE.md), tutorials, reports, examples, contributor instructions and GitHub templates now use English. The former localized guide moves to `GUIDE.md`. Existing recordings retain their task strings. Translated example labels and notes change fingerprints that include display text. The published grasp study retains the original observations and statistics.

## 1.4.0

- [Paired grasp experiments](STUDY.md) compare state correction, camera alignment, phase annotation and demonstration selection for two visual policies.
- `study` runs six conditions per training seed, optionally in parallel. It records loss curves, validation errors and each simulated grasp.
- `study-report` recomputes paired differences, confidence intervals and adjusted significance tests from [recorded outcomes](reference/study-grasp.json). The offline report supports trial inspection and paired data export.
- Both Python checks recompute the reference experiment. Python 3.12 also trains all twelve policy and condition combinations on a miniature dataset.

## 1.3.0

- [Visual annotation](ANNOTATION.md) follows two identical gripper motions to different object outcomes. `annotate` selects keyframes and uses a local vision-language model to describe the task, propose phases, locate objects and flag anomalies.
- Reviewers can correct boxes, phase boundaries and anomaly intervals. `finalize-annotation` checks provenance and saves the decision separately. `annotation-stats` reports edit frequency, phase agreement and boundary timing errors.
- Both Python versions load the packaged review page and recorded model responses for offline tests.

## 1.2.0

- [Recording interoperability](INTEROP.md) extends `convert` and `verify-conversion` to ROS 2 bags and reinforcement learning datasets (RLDS).
- The RLDS reader preserves rewards, discounts, final observations and episode endings. Exports identify placeholder observations and update truncation flags after trimming.
- The ROS 2 adapter reads SQLite3 and MCAP, writes SQLite3, restores joint order and preserves both acquisition and recording clocks. Diagnostics identify unmapped fields, topics and missing samples.
- Two offline examples cover round trips. Python 3.11 also verifies episode endings and splits with TensorFlow Datasets.

## 1.1.0

- [HDF5 and LeRobot conversion](CONVERSION.md) introduces `convert` and `verify-conversion` with the optional `convert` dependencies. The adapters support external single-episode mappings, native multi-episode HDF5 and LeRobot v3.
- The default alignment selects the latest available observations at each command. Nearest-neighbor alignment counts future observations. Provenance preserves original acquisition times through cleaning and selection.
- Read-back checks cover boundaries, tasks, axis order, units, numeric types, timestamps and image pixels. One-dimensional states and actions accept scalar and legacy single-element list representations.
- Both Python versions run the two-camera round trip.

## 1.0.0

- [Visual policy evaluation](VISION.md) adds `vision-prepare`, `grasp-demo`, `vision-train` and `vision-eval`. Separate visual checkpoints support inference and reevaluation.
- Camera selection checks both the re-encoded presentation timestamp and the stored source time. Regression coverage appears in `tests/test_vision_data.py`.
- A shared visual encoder supports ordered camera inputs, attention conditioned on state, visual action chunking and conditional diffusion. Standalone reports include demonstrations and closed-loop playback.
- The MuJoCo environment introduces a Cartesian parallel gripper, contact and lift criteria, paired scenes, Wilson intervals and temporal ensembling experiments.

## 0.9.0

- [Training and evaluation](TRAINING.md) adds optional PyTorch support with `train`, `benchmark` and `evaluate`. Policies include a multilayer perceptron, Transformer, conditional variational action model and conditional diffusion.
- Episode windows, validity masks, three replay modes, paired seeds and resumable checkpoints support controlled comparisons. `load_policy` exposes both chunks and single actions.
- Examples cover planar reaching, shifted goals, fixed data budgets and a joint-state baseline on SO-101. Reports include interactive HTML, JSON and JSON Lines.
- Dataset loading rechecks the robot type and identical streams across splits. See `tests.test_training.Training.test_identical_stream_or_wrong_robot_after_export_rejected`.
- Python 3.12 exercises CPU training, resumption and reevaluation. Python 3.11 tests the installation without PyTorch.

## 0.8.0

- [Subset selection](CURATION.md) adds `curate`, fixed-scale grouping of near duplicates, source and session isolation, training-pool deduplication and six sampling methods.
- The split algorithm avoids filling the validation set with large duplicate groups. See `tests.test_curate_select.Curation.test_groups_do_not_pack_duplicates_into_validation`.
- Independent training and validation exports preserve episode and frame provenance for tables and multi-camera recordings.
- Replaceable models, policies and replay components preserve nested configuration when copied and reset learned state.
- GitHub Actions, Ruff, pull request templates and bug reports support the contribution workflow. Earlier commands remain available.
