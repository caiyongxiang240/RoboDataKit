# Experiment records

[Overview](../README.md) · [Run the examples](../examples/README.md) · [Command reference](../docs/README.md)

The repository includes measurements that you can inspect before training a model. Start with the outcome you want to verify. The records distinguish physical observations, simulated tasks and measurements of the software itself.

## Camera timing and simulated grasp success

The [study plan](../examples/study_grasp.json) specifies two policy architectures, six data conditions and 12 training seeds. The [recorded study](study-grasp.json) contains 144 training runs, each evaluated at 12 standard and 12 edge positions in MuJoCo. This yields 3,456 simulated grasps. The scripted controls are separate.

To verify the timing comparison in the [overview](../README.md#experimental-results), run these commands from the repository root after installing the base package.

```bash
robodatakit study-report reference/study-grasp.json --output lab14/check
python examples/plot_alignment.py --output lab14/check/alignment.svg
```

1. The [analysis code](../robodatakit/study.py) verifies the fingerprint of the observations. It recomputes `stats.comparisons` in `lab14/check/report.json`.
2. Select `variant = lagged` and `domain = in_domain`. Each model has 12 pairs of training runs. Within each pair, the aligned and delayed policies face the same cube positions.
3. For the Action Chunking Transformer (ACT), 69 matched trials favor alignment, 15 favor delay and 60 tie. The difference is (69 − 15) / 144, or 37.5 percentage points. The [chart](grasp-alignment.svg) shows all 12 seed pairs.
4. The [paired analysis](../STUDY.md) uses whole training runs for inference. The field `p_holm` accounts for all eight planned comparisons. The edge positions provide a separate test of behavior outside the training region.

## Robot recordings and simulated tasks

| Evidence | How to interpret it |
|---|---|
| [SO-101 tables](so101.json) and [motion statistics](so101-motion.json) | The public robot arm recording contains 50 episodes and 11,939 frames. Excluding episode boundaries leaves 11,889 adjacent pairs. |
| [SO-101 review](so101-simulated-review.json) | The [guide](../GUIDE.md) uses simulated review decisions to demonstrate trimming. See the [recording notice](SO101-NOTICE.md) for provenance and licensing. |
| [Example errors](broken.json) and [motion events](motion.json) | Generated datasets illustrate how [structural checks](../AUDIT.md) and [trajectory checks](../TRAJECTORY.md) locate different faults. |
| [Language-conditioned grasping](vla-lab.json) | A small CPU policy predicts continuous gripper commands. The [experiment](../VLA.md) also trains a separate mobile activity policy. |
| [Mobile comparison](scenario-lab.json) and [recorded gait](scenario-gait.json) | The [six scenarios](../examples/scenario_plan.json) use simulated people and robot routes. Only the second experiment replays measured Go2 body tilt. |
| [SmolVLA outage trial](scenario-smolvla.json) | Eight training updates and one [outage scene](../examples/scenario_outage.json) exercise the pretrained model. Both approaches time out after losing the person. [Inspect the failure](../CLOSED_LOOP.md#check-a-pretrained-model-on-one-outage). |
| [Outage trials](outage-results.csv) and [paired outcomes](failure-study.json) | The [study](../FAILURES.md) reproduces 252 simulated approaches from the original timing experiment. The summary adds three interventions per fixed burst and counts the pairs that differ at each stage. |
| [Timing study](latency-study.json) | Each of 15 [profiles](../LATENCY.md#compare-the-same-252-approaches) runs on all 252 approaches. The synchronous baseline reproduces the [original rows](outage-results.csv). Each summary pools applied commands within one controller and profile. |
| [Training windows](trajectory-lab.json) and [decision timeline](decision-window.svg) | The [four-route experiment](../TRAJECTORIES.md) compares capture and delivery at 10,810 decisions. The [data card](../docs/trajectory-data-card.md) gives the route split and class frequencies. |
| [Camera detections](camera-detection.json) | The [camera experiment](../examples/camera_lab.py) records the threshold sweep, transition counts, input digests and CPU timings for two annotated videos. |
| [Visual perception](perception-study.json) | The [paired study](../PERCEPTION.md) scores 2,444 simulated views and traces 216 approaches and five interventions to their outcomes. |
| [Camera tracking](camera-tracking.json) | [Reuse the detections](../examples/identity_lab.py) from the camera experiment to compare identity switches and correct returns for the same gaps. |
| [Higher Order Tracking Accuracy](reid-camera.json) | [Evaluate both trackers](../examples/identity_lab.py) on the same two annotated recordings. Each record reports detection and association accuracy across 19 overlap thresholds. |
| [Target selection](identity-study.json) | [Compare three selectors](../IDENTITY.md) in 48 paired conditions. Departure trials measure whether a robot refrains from approaching a distractor. |
| [Policy memory](memory-study.json) | [Reproduce the classifier comparison](../MEMORY.md) with three paired seeds. The fixture excludes machine timings and measured-delay trials. |
| [Mobile training snapshot](memory-activities.zip) | [Extract the six synthetic episodes](../MEMORY.md) with the exact arrays used to train the recorded model. The two files are `dataset.npz` and `manifest.json`. |
| [SmolVLA proposals](memory-smolvla.json) | [Reconstruct 60 runs](../MEMORY.md) from the local adapter's decisions, call times and observation digests. Each replay checks its inputs and outcome. |
| [Failure mining](mining-study.json) | [Reproduce the 456 episodes](../MINING.md) from the mobile snapshot. Simulated interventions supply the two labels. The summary includes each seed, sampling counts and paired path differences. |
| [Simulation scheduling](mining-cluster.json) | [Run the storage benchmark](../MINING.md#measure-the-cost-of-recovery) on 1,008 development jobs. The recorded timings describe one local Ray node and an emulated object store. |
| [Mobile benchmark](benchmark.json) and [all seeds](benchmark-full.json) | [Replay the paired policies](../BENCHMARK.md) for 50 or 150 episodes. Both scorecards preserve per-case outcomes and separate arrivals from searches after departure. |
| [Evaluation integrity](integrity.json) | [Rebuild the audit](../INTEGRITY.md#reproduce-the-study) from 150 benchmark trials, 360 development probes and the [activity archive](memory-activities.zip). The scorecard fixes the original outcomes, overlap counts, grouped estimates, probe records and expiry control. |
| [Paired scenes and observability](observability.json) | [Replay 144 development pairs](../examples/README.md#compare-two-futures-behind-the-same-screen) with the original policy and training seed 29. The scorecard groups results by sensor timing and search direction. It also records coverage, matches with earlier observations and a separate 16-condition depth study. [Inspect the first difference](../OBSERVABILITY.md). |
| [Policy search](search.json) and [recorded proposals](search-agent.json) | [Replay seven searches](../examples/README.md#choose-a-recovery-timer) with 12 proposals each. The transcript pairs 36 Codex responses with digests of the development feedback. The [study](../SEARCH.md) reports episode budgets, cache hits, finalists and the validation decision. |
| [Active perception](active.json) | [Compare ten policies](../examples/README.md#choose-when-and-where-to-turn) on 72 validation pairs. The [study](../ACTIVE.md) separates the effect of turn direction from the effect of timing and reports changes within each session. |
| [Identity uncertainty](reid.json) | [Replay the selection rules](../examples/README.md#decide-whom-to-follow-after-an-interruption) under two activity policies. The [study](../REID.md) measures accepted matches, missed arrivals and time spent approaching the wrong person. |
| [Camera motion](fidelity-motion.json) | The [motion experiment](../examples/fidelity_motion.py) fits roll and pitch from the EIL Box walk and compares simulated motion with the EIL Mix walk. |
| [Detection errors](fidelity-detector.json) | The [detector experiment](../examples/fidelity_detector.py) measures misses and box errors on TUD-Campus and evaluates the model on TUD-Stadtmitte. |
| [Depth errors](fidelity-depth.json) | The [depth experiment](../examples/fidelity_depth.py) derives error quantiles from the Freiburg 3 large checkerboard recording and evaluates a later traversal. The recording comes from the [TUM RGB-D benchmark by Sturm et al. (2012)](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| [Sensor fidelity](fidelity.json) | [Compare identity decisions](../examples/README.md#test-identity-decisions-with-measured-sensor-errors) on familiar and new paths, then inspect pairs with indistinguishable identities. The [study](../FIDELITY.md) separates recorded sensor measurements from simulated outcomes. |
| [Live detection](fidelity-live.json) | The [camera experiment](../examples/fidelity_live.py) runs a pretrained detector on simulated crossings with recorded body motion. It compares the resulting identity decisions with those from the garment detector. |
| [SmolVLA development trials](bench-smolvla.json) | [Run the local adapter](../BENCHMARK.md#run-a-vision-language-action-model) on a crossing and a lateral approach. The record includes the model and corpus digests, proposed activities and observation hashes. |
| [Mobile simulation profile](bench-profile.json) | [Measure the simulation stages](../BENCHMARK.md#measure-the-cost-of-a-decision) on two paths and repeat one with recorded body motion. The file records the motion digest and timing samples. |
| [Distributed evaluation](bench-cluster.json) | [Replace a worker node](../BENCHMARK.md#distribute-the-same-experiment) on a local Ray cluster and compare 150 traces with serial execution. The storage endpoint runs on the same computer. |

## Processing and deployment

| Experiment | Reproduction check |
|---|---|
| [Batch conversion](batch-benchmark.json) | Compare `runs` across three repetitions. One and four workers publish the same version. A restart reuses 128 of 256 recordings. [Protocol](../INFRASTRUCTURE.md) |
| [Distributed conversion](distributed-benchmark.json) | The recorded benchmark uses Ray processes on one host and a local object storage emulator. [Worker replacement](../DISTRIBUTED.md) |
| [Streaming](stream-benchmark.json) | Compare first-batch latency and steady throughput for cold and repeat reads under the same cache budget. [Loader settings](../STREAMING.md) |
| [Experiment tracking](experiment-lab.json) and [loss curves](experiment-loss.svg) | The second policy and its replay share the same batch order, loss history and weights. [Run comparison](../EXPERIMENTS.md) |
| [Deployment](deployment-lab.json) | Each version produces 192 action values on 24 observations. Compare the exported predictions with PyTorch, then check rollback. [Service verification](../DEPLOYMENT.md) |
| [Reviewed feedback](feedback-lab.json) | Mean absolute command error falls from 0.1415 to 0.0597 radians across two held-out synthetic sessions. This measures prediction accuracy for a reaching task. [Session split](../FEEDBACK.md) |

## Recreate an environment

The Python 3.12 constraint files record dependency versions for [analysis](analysis-py312.txt), [curation](curation-py312.txt), [state training](training-py312.txt), [visual training](vision-py312.txt) and the [grasp study](study-py312.txt). Use the matching file with the installation command in the corresponding chapter. For example, `python -m pip install -c reference/study-py312.txt ".[vision,sim]"` prepares the grasp study environment.
