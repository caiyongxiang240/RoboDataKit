# Command reference

[Overview](../README.md) · [Guided investigation](../GUIDE.md) · [Architecture](architecture.md) · [Examples](../examples/README.md) · [Experiment records](../reference/README.md)

Start with the input you have. A recording needs alignment and review. A training set lets you compare policies. A versioned collection lets other workers repeat an experiment or serve a trained model.

Run `robodatakit --help` to list commands or `robodatakit scenario-eval --help` to inspect one command. The [command dispatcher](../robodatakit/cli.py) loads optional integrations when needed. Each chapter introduces its input format before the first example.

## Build a set of demonstrations

A command, the observed state and the images available at that instant form a decision. When you already have a LeRobot v3 dataset, begin with `check`. For other formats, first map the recording fields to decisions with `convert`.

| Task | Commands | Chapter and implementation |
|---|---|---|
| Import recordings and verify decisions | `convert`, `verify-conversion` | [HDF5 and LeRobot](../CONVERSION.md) · [Robot Operating System 2 and Reinforcement Learning Datasets](../INTEROP.md) · [Conversion](../robodatakit/conversion.py) |
| Validate tables and motion | `check`, `check --trajectory` | [Dataset checks](../AUDIT.md) · [Motion](../TRAJECTORY.md) · [Detector](../robodatakit/trajectory.py) |
| Inspect the camera evidence | `replay`, `review` | [Playback](../REPLAY.md) · [Human review](../REVIEW.md) · [Review workspace](../robodatakit/review.py) |
| Rebuild episodes | `clean` | [Cleaning](../CLEAN.md) · [Interval planning](../robodatakit/clean_plan.py) |
| Describe the task and its stages | `annotate`, `finalize-annotation`, `annotation-stats` | [Annotation](../ANNOTATION.md) · [Visual evidence](../robodatakit/annotation.py) |
| Score and compare demonstrations | `score`, `analyze` | [Quality](../QUALITY.md) · [Distributions](../DISTRIBUTION.md) · [Diversity](../robodatakit/diversity.py) |
| Select a training subset | `curate` | [Curation](../CURATION.md) · [Split assignment](../robodatakit/curate_split.py) |

## Evaluate a policy

Use recorded demonstrations to measure prediction error. To see how actions change future observations, start with a simulated task. The [architecture guide](architecture.md) explains which input each policy accepts.

| Task | Commands | Chapter and implementation |
|---|---|---|
| Learn from joint states | `train`, `benchmark`, `evaluate` | [Learning from demonstrations](../TRAINING.md) · [Training loop](../robodatakit/training.py) |
| Train and test visual grasping | `grasp-demo`, `vision-prepare`, `vision-train`, `vision-eval` | [Visual policies](../VISION.md) · [Grasp trials](../robodatakit/vision_rollout.py) |
| Compare matched experiments | `study`, `study-report` | [Data quality study](../STUDY.md) · [Statistics](../robodatakit/study_stats.py) |
| Adapt a vision-language-action model | `vla-train`, `vla-predict`, `vla-grasp` | [Language and action](../VLA.md) · [Model interface](../robodatakit/vla.py) |
| Generate a search trajectory | `scenario`, `scenario-replay` | [World and observations](../SCENARIO.md) · [Simulator](../robodatakit/scenario.py) |
| Change the instruction | `vla-scenario-demo`, `vla-scenario` | [Activity decisions](../VLA.md) · [Observation adapter](../robodatakit/vla_scenario.py) |
| Compare steering and recovery | `scenario-eval`, `scenario-report` | [Closed-loop evaluation](../CLOSED_LOOP.md) · [Scoring](../robodatakit/scenario_eval.py) |
| Reproduce a run and locate the first change | `scenario-verify`, `scenario-diff` | [Deterministic replay](../FAILURES.md#reconstruct-the-run) · [Frame checks](../robodatakit/scenario_diagnostics.py) |
| Test a failure explanation | `failure-study` | [Matched interventions](../FAILURES.md) · [Study runner](../robodatakit/failure_study.py) |
| Replay a timed decision | `latency-run`, `latency-verify` | [Event order](../LATENCY.md#put-the-events-on-one-clock) · [Simulator](../robodatakit/scenario_async.py) |
| Compare sensor and command delays | `latency-study` | [Matched timing study](../LATENCY.md) · [Study runner](../robodatakit/latency_study.py) |
| Build and audit training windows | `trajectory-build`, `trajectory-verify` | [Closed-loop datasets](../TRAJECTORIES.md) · [Exporter](../robodatakit/trajectory_dataset.py) · [Window reader](../robodatakit/trajectory_windows.py) |
| Evaluate visual perception | `perception-score`, `perception-camera`, `perception-study` | [Experiment](../PERCEPTION.md) · [Detector](../robodatakit/perception_camera.py) · [Matching](../robodatakit/perception_metrics.py) · [Closed-loop replay](../robodatakit/perception_replay.py) |
| Follow a designated person | `identity-track`, `identity-score`, `identity-study`, `identity-verify` | [Experiment](../IDENTITY.md) · [Association](../robodatakit/identity_tracker.py) · [Target selection](../robodatakit/identity_policy.py) · [Replay](../robodatakit/identity_replay.py) |
| Separate memory from steering | `memory-study`, `memory-verify` | [Experiment](../MEMORY.md) · [Paired training](../robodatakit/memory_cpu.py) · [Decision clock](../robodatakit/memory_replay.py) · [Recorded calls](../robodatakit/memory_recording.py) |
| Review failures and retrain a policy | `mining-collect`, `mining-train`, `mining-verify` | [Study](../MINING.md) · [Scheduling](../robodatakit/mining_store.py) · [Review](../robodatakit/mining_review.py) · [Training](../robodatakit/mining_train.py) · [Audit](../robodatakit/mining_study.py) |
| Compare two policies on matched scenarios | `benchmark-run`, `benchmark-verify`, `benchmark-fit` | [Closed-loop policy evaluation](../BENCHMARK.md) · [Scenarios](../robodatakit/bench_plan.py) · [Execution and verification](../robodatakit/bench_runs.py) · [Policy selection](../robodatakit/bench_fit.py) |
| Audit repeated observations and executed motion | `benchmark-audit`, `benchmark-audit-verify` | [Evaluation integrity](../INTEGRITY.md) · [Decision records](../robodatakit/bench_audit.py) · [Execution](../robodatakit/bench_events.py) · [Group comparisons](../robodatakit/bench_statistics.py) |
| Find the first observation that distinguishes two scenes | `pair-plan`, `pair-run`, `pair-verify`, `pair-confirm` | [Paired scenes and observability](../OBSERVABILITY.md) · [Session assignment](../robodatakit/pair_plan.py) · [Scene generation](../robodatakit/pair_world.py) · [First differences](../robodatakit/pair_observe.py) · [Coverage](../robodatakit/pair_analysis.py) |
| Choose a recovery timer under a fixed budget | `search-plan`, `search-run`, `search-validate`, `search-verify`, `search-confirm` | [Policy search](../SEARCH.md) · [Proposals](../robodatakit/search_proposals.py) · [Experiment ledger](../robodatakit/search_ledger.py) · [Selection](../robodatakit/search_runs.py) · [Confirmation](../robodatakit/search_confirm.py) |
| Use recent sightings to choose when and where to turn | `active-study`, `active-verify` | [Active perception and policy memory](../ACTIVE.md) · [Motion estimates](../robodatakit/active_memory.py) · [Timing and direction](../robodatakit/active_policy.py) · [Execution](../robodatakit/active_engine.py) · [Paired comparisons](../robodatakit/active_analysis.py) |
| Decide whom to follow after an interruption | `reid-study`, `reid-verify` | [Identity uncertainty and target re-identification](../REID.md) · [Candidate matches](../robodatakit/reid_selector.py) · [Observation and control](../robodatakit/reid_engine.py) · [Evaluation](../robodatakit/reid_analysis.py) · [Replay](../robodatakit/reid_runs.py) |
| Test identity decisions under measured sensor errors | `fidelity-study`, `fidelity-verify`, `fidelity-render` | [Sensor modeling and simulation fidelity](../FIDELITY.md) · [Camera motion](../robodatakit/fidelity_motion.py) · [Detection](../robodatakit/fidelity_detector.py) · [Depth](../robodatakit/fidelity_depth.py) · [Closed-loop evaluation](../robodatakit/fidelity_runs.py) |

## Preserve the experiment across machines and releases

A batch job publishes a collection. Packing it into a stream fixes the input windows for training. Only a checkpoint from `stream-train` or its registered model version can enter the deployment workflow.

| Task | Commands | Chapter and implementation |
|---|---|---|
| Publish a versioned collection | `batch`, `batch-verify`, `batch-diff`, `batch-select` | [Parallel conversion](../INFRASTRUCTURE.md) · [Checkpoints](../robodatakit/batch_store.py) |
| Recover on another worker | `s3-stage`, `ray-batch`, `s3-verify`, `s3-fetch` | [Distributed processing](../DISTRIBUTED.md) · [Scheduling](../robodatakit/distributed.py) |
| Stream training data | `stream-pack`, `stream-publish`, `stream-train`, `stream-benchmark` | [Data loading](../STREAMING.md) · [Training](../robodatakit/stream_train.py) |
| Register and reproduce models | `stream-train --experiment`, `experiment-compare`, `experiment-reproduce` | [Experiments](../EXPERIMENTS.md) · [Tracking](../robodatakit/experiment.py) |
| Verify a policy before a switch | `deploy-export`, `deploy-verify`, `deploy-benchmark`, `deploy-serve` | [Deployment](../DEPLOYMENT.md) · [Service](../robodatakit/deploy_service.py) |
| Learn from reviewed incidents | `feedback-profile`, `feedback-ros`, `feedback-inspect`, `feedback-review`, `feedback-train` | [Online monitoring](../FEEDBACK.md) · [Metrics and alerts](../monitoring/) · [Feedback](../robodatakit/feedback.py) |
