# RoboDataKit guide · From a recorded frame to a policy decision

A [public SO-101 dataset](reference/SO101-NOTICE.md) contains 50 pick-and-place demonstrations. All 11,939 frames have ordered timestamps and valid joint readings and commands. Yet the gripper in episode 1 triggers both a velocity alert and an acceleration alert at frame 126. **Should that frame stay in the training set?**

In this recording, the gripper reading falls as the fingers close. Around frame 126, its rate of change rises from approximately −159 to −46 recorded units per second. The fingers are slowing down. This explains how velocity can be negative while acceleration is positive. To decide whether the slowdown is appropriate, we need to see the object at that instant.

The first four chapters follow this observation from the table to the camera views. The next four extend the decision to a collection of demonstrations. The remaining chapters test the resulting policies, reconstruct the observations behind individual commands and preserve the exact data used for each experiment.

## Where does the alert come from?

An **episode** records one demonstration. Each frame associates a time with a measured state and a command. Multiple episodes can share a storage file, so an episode boundary matters whenever two consecutive rows enter a calculation.

| Chapter | Question | Evidence to inspect |
|---|---|---|
| [v0.1 · Dataset checks](AUDIT.md) | Which row belongs to which episode? | A repeated timestamp within an episode is an error. A new episode can restart its clock. |
| [v0.2 · Trajectory anomalies](TRAJECTORY.md) | How do three measurements yield two velocities and one acceleration? | The same change can trigger alerts one frame apart. |
| [v0.3 · Synchronized playback](REPLAY.md) | Which image corresponds to a command? | A common cursor links camera frames, joint readings and derivatives. |
| [v0.4 · Human review](REVIEW.md) | Do simultaneous alerts describe the same problem? | Reviewers can record a distinct decision and rationale for each event. |

## Which demonstrations should enter training?

Joining the frames on opposite sides of a removed interval creates a new discontinuity. Keeping the fragments in different splits can also place nearly identical motion in training and validation. Preserve their common origin through every subsequent decision.

| Chapter | Decision | Evidence to inspect |
|---|---|---|
| [v0.5 · Cleaning and export](CLEAN.md) | Retain both continuous fragments or remove the episode? | Compare the video cuts, rebuilt indices and original frame numbers. |
| [v0.6 · Quality scoring](QUALITY.md) | Which high-scoring episodes still warrant review? | Inspect the measurements behind seven quality dimensions. |
| [v0.7 · Distribution and diversity](DISTRIBUTION.md) | Do demonstrations of the same task follow the same path? | Compare three task labels with four motion patterns. |
| [v0.8 · Subset selection](CURATION.md) | Which 16 demonstrations best cover the training pool? | Compare six methods against a fixed holdout and check for shared sources and near duplicates. |

## Can the policy perform the task?

During offline evaluation, the expert has already moved toward the target. During execution, the policy must choose its own first move. [v0.9 · Learning from demonstrations](TRAINING.md) compares the two settings on a planar reaching task. [v1.0 · Visual grasping](VISION.md) adds a physical simulator and two cameras. The resulting trials distinguish accurate predictions, contact and sustained lift.

## What did the robot observe before it acted?

A photo taken 20 milliseconds after a command is closer in time than one taken 30 milliseconds before it. Only the earlier photo was available when the robot acted. [v1.1 · HDF5 and LeRobot](CONVERSION.md) reconstructs that choice from two camera clocks.

A recorder may write a frame after the command even when the camera captured it earlier. A final observation may have no subsequent action. [v1.2 · ROS 2 and RLDS](INTEROP.md) explains how 31 messages and seven recorded steps can each describe six valid decisions.

## Did the object stay between the fingers?

[v1.3 · Visual annotation](ANNOTATION.md) compares two identical command sequences. Follow the object from frame 29 to frame 34 to identify a slip. Then return to frame 126 of the SO-101 recording to check whether the model described the destination as well as the initial grasp.

[v1.4 · Paired experiments](STUDY.md) asks what happens when training views lag commands by two frames. Inspect each matched grasp before comparing 12 training seeds. The same design tests state corrections, phase labels and demonstration selection.

## Can another run recover the same data?

A delayed camera can change what a policy learns. An interrupted conversion can change which episodes it sees. [v1.5 · Data infrastructure](INFRASTRUCTURE.md) follows one recording through a parallel conversion, a restart and a mapping correction. Verify the published version before comparing throughput or training a policy.

Now remove the machine that wrote the first checkpoint. [v1.6 · Distributed processing](DISTRIBUTED.md) moves the recording and its evidence to shared storage. Follow a replacement worker as it decides what to reuse, then compare its output with a local conversion of the same observations.

A verified collection can still reach the optimizer in the wrong proportions. [v1.7 · Streaming and distributed training](STREAMING.md) follows 24 decisions across five archives. Predict what happens when one of two training processes runs out of data, then check the last update against a single-process reference.

Once the training processes agree on the data, can another run recover the same policy? [v1.8 · Experiments and model versions](EXPERIMENTS.md) changes one learning rate, traces two registered versions to their training histories and repeats the second run. Compare the weights even when the checkpoint files differ.

## Does the deployed policy preserve the decision?

The same weights can produce different actions if a client reverses the two cameras. [v1.9 · Policy deployment](DEPLOYMENT.md) sends the views in reverse key order, verifies the returned commands and switches the running service to the second policy. Roll back to the first version, then compare inference time with the time the client waits for a response.

What if the camera order is correct, but the side view becomes brighter? [v2.0 · Online monitoring and policy updates](FEEDBACK.md) returns to the question that opened this guide. A flagged frame needs context before anyone can decide whether to train on it. Follow six incidents through review, compare the updated policy on separate sessions and restore the original release.

## Can the same observation justify two actions?

A reviewer needs the intended task to decide whether a command is appropriate. [v2.1 · Language-conditioned policies](VLA.md) gives the policy that instruction, adapts a small set of weights and checks whether a grasp survives the lift. The [mobile simulation](SCENARIO.md) then changes only the instruction in the first frame. Follow the two resulting paths to see when the person leaves the camera view and how the robot finds them again.

## Can the robot keep the person in view?

Choosing to approach still leaves a steering decision. [v2.2 · Closed-loop evaluation](CLOSED_LOOP.md) compares two ways to make that decision on the same six paths. Inspect the moment a turn keeps the person in view, then follow a sensor outage through loss and recovery. Replay measured body motion to see whether a reported arrival still agrees with the distance in the scene.

## Why does the robot stop too far away?

Three consecutive missing observations can force a new approach. [v2.3 · Failure analysis](FAILURES.md) asks why that interruption sometimes improves the final distance. Replay the same outage with the previous heading intact, then change only the activity decisions. The two interventions separate a change in policy from a change in motion.

## When does a measurement change the robot’s path?

A missing observation and a late observation can look identical at decision time. [v2.4 · Sensor timing](LATENCY.md) returns to the same crossing with separate camera clocks. Follow an image through inference and command delivery, then move 100 milliseconds of delay between those stages. Count how many observations the policy can still use during the outage.

## Which observations belong in a training example?

At decision 78, two newer images have already left the camera. Neither has reached the policy. [v2.5 · Closed-loop training data](TRAJECTORIES.md) follows the last available image into a four-decision history, pairs it with six action targets and holds out every version of one path for validation.

## When does a good detection lead to a poor decision?

A camera can deliver the right image on time and still leave the robot with a poor estimate of distance. [v2.6 · Visual perception](PERCEPTION.md) follows a person at the edge of that held-out path. Compare the visible box with the true distance, then replay the approach with a single detection missing.

## Whom does the robot follow?

A second person enters the scene. The robot stops 1.09 m from that person while the intended person stands 2.11 m away. [v2.7 · Target identity](IDENTITY.md) traces this error to the first change in selection. Compare the same crossing with a motion estimate and a reference image, then remove the target entirely.

The tracker recovers the right person, yet the robot turns away. [v2.8 · Policy memory](MEMORY.md) follows the first decision that separates two classifiers trained on the same demonstrations. Replay the failed sequence under a different controller, then let the policy respond to the new camera views.

What should the policy learn from that turn? [v2.9 · Failure mining](MINING.md) traces six timeouts to two decisions. Review the camera history, test a single change, and compare the retrained policy with its starting checkpoint on reserved paths. A separate departure test reveals the cost of waiting.

## When does waiting help?

A person who steps behind a screen and a person who leaves can produce the same camera view. [v3.0 · Closed-loop policy evaluation](BENCHMARK.md) pairs the original and retrained policies on the same scenes. Find the first decision where the policies disagree. Follow its effect on the next image, then compare two outcomes. Does the robot reach the intended person when they return? Does it resume searching when they leave?

A search request appears in the log at four seconds. The robot stays still. [v3.1 · Evaluation integrity](INTEGRITY.md) follows that request to its deadline, then examines a second source of ambiguity. Two test sessions repeat the observation history of earlier decisions. How much of the measured gain comes from those sessions?

## When can the robot tell the two scenes apart?

At two seconds, a person walks behind a screen. In one scene the person continues across the room. In the other they leave. [v3.2 · Paired scenes and observability](OBSERVABILITY.md) keeps the screen in place for the same interval in both scenes. Check that every image and tracking state matches while the person is hidden. Then delay the sensor readings by 60 milliseconds and follow the first visible difference to the policy call that receives it.

## How long should the robot wait for evidence?

A longer wait gives the camera another chance to see the returning person. It also costs the robot time when the person has left. [v3.3 · Policy search under a fixed budget](SEARCH.md) gives a grid search, a random search and a language model the same number of attempts to choose when to turn. Inspect one rejected timer, then follow the finalists to a separate set of paths.

## Which way should the robot turn?

A person disappears on the left and continues walking to the right behind the screen. By the time the robot turns toward the last sighting, the person may have crossed to the other side. [v3.4 · Active perception and policy memory](ACTIVE.md) estimates motion from recent sightings. Change the timing of the search and the direction of the turn separately to see which choice affects recovery.

## Is this the same person?

The next image may show someone else in the predicted position. [v3.5 · Identity uncertainty and target re-identification](REID.md) compares each person’s appearance, motion and depth with the robot’s earlier observations. Follow a case where turning brings the intended person back into view, then try a crossing where the camera cannot distinguish two possible identities.

## Does the decision survive a change of sensors?

Each step tilts the camera. A detector can lose the person for several frames, and a depth reading can shift the predicted position. [v3.6 · Sensor modeling and simulation fidelity](FIDELITY.md) measures these effects in recordings. Compare the fitted models with separate observations, then follow the same identity rules through familiar crossings and two new paths.

## Reproduce the SO-101 investigation

Start from the repository root on macOS or Linux with Python 3.12. The first download retrieves the numeric tables and two camera streams. For a local introduction, start with the [three synthetic episodes](AUDIT.md). Choose new output paths on subsequent runs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[replay,clean,score]"
sh examples/fetch_so101.sh so101-full --video
robodatakit check so101-full --json so101-check.json
robodatakit check so101-full --trajectory examples/stats.json --json so101-motion.json
```

Each episode lacks a predecessor for its first frame. Subtracting 50 boundaries from 11,939 frames leaves 11,889 valid adjacent pairs. Compare the [dataset report](reference/so101.json) and [motion statistics](reference/so101-motion.json).

```bash
robodatakit replay so101-full --episode 1 --output so101-replay.html
robodatakit review so101-full --episode 1 \
  --trajectory examples/so101_review.json --width 512 --output so101-review.html
```

Open `so101-replay.html`. Frame numbers start at zero. At 30 frames per second, frame 126 occurs 4.2 seconds into the episode. Both video segments start at 10.1 seconds, so both views should show 14.3 seconds on their respective video clocks. In `so101-review.html`, select the gripper velocity alert at frame 126. Step through adjacent frames and compare the command with `gripper.pos`.

The [simulated review](reference/so101-simulated-review.json) marks one alert at frame 125 and two at frame 126 as confirmed for this exercise. The task context determines how a real reviewer should classify them.

```bash
robodatakit clean so101-full \
  --review reference/so101-simulated-review.json --pad 1 --dry-run
robodatakit score so101-full --profile examples/quality_so101.json \
  --review reference/so101-simulated-review.json \
  --html so101-quality.html --json so101-quality.json \
  --note "Episode 1 uses a simulated review. The other 49 episodes have no review."
```

The dry run merges three decisions into two affected frames. One frame of padding on each side excludes frames 124 through 127. The original 266 frames yield two continuous segments of 124 and 138 frames. Open `so101-quality.html` to inspect the same two affected frames before padding. Episodes without a review have less supporting evidence.

## Compare controlled experiments

| Experiment | Input | Result to reproduce |
|---|---|---|
| [Coverage and deduplication](CURATION.md) | 72 original episodes and 12 additional copies, variants or damaged recordings | Exclude 3, reserve 16 for validation, remove 9 training duplicates and select 16 from the remaining 56. |
| [Planar reaching](TRAINING.md) | 64 independent training candidates | Hold the model and test goals fixed while varying the number of demonstrations. |
| [Cube grasping](VISION.md) | 96 simulated training demonstrations and 16 validation demonstrations | Match policies on 20 scenes inside and 20 outside the training region. |
| [Data quality study](STUDY.md) | 48 demonstrations per condition | Compare matched outcomes and separate training variation from repeated scene evaluations. |
| [Batch conversion](INFRASTRUCTURE.md) | Independent two-camera HDF5 recordings | Check that restarted and uninterrupted runs produce identical verified outputs. |
| [Distributed conversion](DISTRIBUTED.md) | Two camera views per command, a shared input snapshot and a replacement worker | Reuse two checkpoints on new nodes and verify that the restored version matches the local baseline. |
| [Streaming and training](STREAMING.md) | Five archives with 24 decisions shared by two training processes | Account for 14 and 10 decisions across four updates. Compare cold and repeat reads on a larger stream. |
| [Experiment tracking](EXPERIMENTS.md) | The same 24 decisions, two learning rates and one replay | Retrieve both registered policies and reproduce the second policy’s batch order, loss history and weights. |
| [Policy deployment](DEPLOYMENT.md) | Two registered policies and 24 paired observations | Compare 192 action values per version, reject a stale request and recover the original predictions after rollback. |
| [Online monitoring](FEEDBACK.md) | Six new two-camera sessions and 24 original decisions | Recover one incident per session, exclude a rejected clip, train with reviewed corrections and compare both releases on the same held-out commands. |
| [Language and action](VLA.md) | 16 training grasps and four validation grasps | Compare physical command errors with contact and lift in 24 new scenes. |
| [Mobile simulation](SCENARIO.md) | Two instructions at each of three starting distances | Test both requests at a fourth distance and replay the resulting camera trajectories. |
| [Tracking and recovery](CLOSED_LOOP.md) | Six scenes with paired controllers and two instructions | Identify an early stop, time the return of a lost track and count the losses that persist until timeout. |
| [Failure analysis](FAILURES.md) | 252 simulated approaches and 162 additional runs | Check the sensor frames, find the first change in motion and test whether it alters the final distance. |
| [Sensor timing](LATENCY.md) | 252 approaches under 15 timing and sensor configurations | Compare the age of the inputs at actuation, missed opportunities to decide and verified arrivals on matched paths. |
| [Closed-loop training data](TRAJECTORIES.md) | 64 simulations of four paths | Trace 10,810 training windows to the observations available at each decision. Keep all 16 variants of the validation path together. |
| [Visual perception](PERCEPTION.md) | Two annotated videos and 216 simulated approaches | Score detections on a separate recording. Compare missed observations, tracking losses and incorrect stops under three inference delays. |
| [Target identity](IDENTITY.md) | Two annotated recordings and 144 simulated approaches | Follow the original person across a gap. Separate a change in track number from an approach to the wrong person. |
| [Policy memory](MEMORY.md) | Three training seeds, two controllers and four timing conditions | Separate the effect of prior observations from the effect of steering. Replay recorded SmolVLA decisions on a CPU. |
| [Failure mining](MINING.md) | 456 simulated episodes across development, validation and test paths | Separate label correction from repeated sampling. Resume interrupted simulations with Ray and shared object storage. |
| [Closed-loop policy evaluation](BENCHMARK.md) | 25 scenarios, two policies and three training seeds | On the [test paths](reference/benchmark-full.json), verified arrivals rose from 15 of 36 to 21 of 36. Searches after departure fell from 12 of 12 to 4 of 12. |
| [Evaluation integrity](INTEGRITY.md) | 150 benchmark trials and 360 development probes | Compare 1,173 test calls with earlier observations. Trace each search to measured motion and estimate the change across seven groups. |
| [Paired scenes and observability](OBSERVABILITY.md) | 72 conditions in each of two new development sessions | Locate the first different observation in 136 pairs. Inspect the eight pairs whose observations match through the last shared frame. |
| [Policy search](SEARCH.md) | One grid, three random searches and three adaptive searches with 12 proposals each | [Replay the proposals](examples/README.md#choose-a-recovery-timer), compare the number of simulations each search reuses and check the validation decision. |
| [Active perception and policy memory](ACTIVE.md) | Ten policies on 72 validation pairs across four sessions | [Replay a turn](examples/README.md#choose-when-and-where-to-turn), compare it with the predicted direction and check when the robot first receives evidence of a return. |
| [Identity uncertainty and target re-identification](REID.md) | Two policies and 13 selection rules on 80 primary episodes and 72 depth challenges | [Replay an uncertain match](examples/README.md#decide-whom-to-follow-after-an-interruption) and compare the cost of following the wrong person with the cost of declining a correct match. |
| [Sensor modeling and simulation fidelity](FIDELITY.md) | Four identity rules under six sensor conditions | [Reconstruct an episode](examples/README.md#test-identity-decisions-with-measured-sensor-errors) at fixed robot poses. Compare the measurements with a closed-loop run where each command changes the next view. |

[Command reference](docs/README.md) · [Examples](examples/README.md) · [Roadmap](ROADMAP.md) · [Release history](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
