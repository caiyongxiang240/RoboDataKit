# RoboDataKit v2.8 · When does remembering a target help?

A person walks behind a screen. Four seconds into the run, two robots see the same scene. A second person stands in view, but the intended person remains hidden. One robot waits. The other starts to search when its two-second observation window no longer contains a track. The target reappears 0.4 seconds later. With fixed steering, the robot that waited reaches the person. The one that searched times out.

The search follows the demonstrations exactly. Across three training seeds, the classifier with two seconds of history reproduces all 509 validation labels. The [v2.7 crossing](IDENTITY.md) exposes a consequence that those labels cannot measure. A turn changes the next camera view, which changes the next decision.

We can trace that interaction by changing one part of the loop at a time. First change the evidence available to the policy. Then keep the requested activities fixed and change how the robot steers. Finally delay the requests and inspect which ones still make sense when they arrive.

![At four seconds the current-frame classifier waits while the recovery rule and the short-history classifier begin to search.](docs/memory.png)

## Inspect the first disagreement

From the repository root, install the image dependencies and extract the [synthetic demonstrations](reference/memory-activities.zip) used for training. The following experiment trains both classifiers locally. It also replays recorded decisions from SmolVLA, a pretrained vision-language-action model that takes an image, a state vector and an instruction.

```bash
python -m pip install ".[convert]"
python -m zipfile -e reference/memory-activities.zip lab28-data
robodatakit memory-study lab28-data --output lab28 --recording reference/memory-smolvla.json
```

The [demonstration generator](CLOSED_LOOP.md#ask-a-learned-policy-to-choose-the-activity) produces the same episode counts on macOS and Linux, but the generated arrays can differ at the byte level. The archive preserves the precise images, states, labels and split used by the recorded model. The loader checks the corpus digest against the adapter before replay. To train the classifiers on a fresh local collection, run `robodatakit vla-scenario-demo --output lab28-local-data` and then `robodatakit memory-study lab28-local-data --output lab28-local`.

Open `lab28/report.html` in a browser. The report works offline. Start with the extended occlusion, fixed heading, zero delay and seed 28. Select **First loss** to find the screen at 2.00 s. Select **Classifier difference** to move to 4.00 s. The diamonds show proposals, the strips show applied activities and the curves show the true distance to the intended person. The shaded intervals mark a missing or incorrect match.

Change steering to **Pursuit** and advance to 5.00 s. The history classifier now requests `approach`. The following experiment explains how changing only the controller can change what the policy asks for.

## Hold the task constant

The robot receives the instruction “Find the person and approach.” It can request `approach`, `wait` or `wander`. In the two-person scenes, `wander` turns the robot in place. Every policy uses the same three activities and the same starting pose within each scene.

| Scene | What changes | What the comparison tests |
|---|---|---|
| `clear` | One person starts 3.20 m ahead. Both sensors operate for 12 s. | Establish the path with uninterrupted observations. |
| `outage` | Color and depth disappear from 2.00 to 3.00 s on that path. | Does a sensor interruption change the activity? |
| `crossing` | Two people in distinct shirts cross over a 15 s trial. The intended person starts on the left. | Can the selector retain the target through natural overlap? |
| `brief` | A screen hides that person from 2.00 to 2.80 s. | Does a short interruption induce a search? |
| `extended` | The screen remains until 4.40 s. | What happens when the policy reaches its waiting limit? |
| `departure` | The person leaves at 2.00 s. The distractor remains. | Does the robot approach or stop at the distractor? |

The [sensor interface](robodatakit/memory_replay.py) uses projected landmarks and range measurements for one person. For two people, it renders a new color and depth image at every pose and runs the same [appearance-based selector](robodatakit/identity_policy.py) in every trial. The first image supplies the leftmost detection as the reference. The selector chooses a track. The activity policy alone decides what to do with it.

Each observation contains a 48 × 48 color image and four numbers indicating track presence, range availability, range in meters and bearing in radians. The robot may retain a track briefly without a measured range. The evaluator keeps the person's true position, identity mask and future path separate. [Tests](tests/test_memory_replay.py) change the scoring labels and check that every proposal, control command and pose stays identical.

The camera and steering controller update 15 times per second. The simulator integrates motion at 50 Hz. The scheduler offers a policy call at each whole second, beginning at zero. A busy policy skips that opportunity. Even the current-frame classifier benefits from the common tracker's state. The experiment measures the value of **additional history inside the activity policy**.

## Change only the classifier's access to history

The recovery rule approaches a tracked person. After a loss it waits while any observation in the preceding two seconds contains a track. Once that evidence expires, it searches. This rule supplies both the approach demonstrations and a reference for scoring activity changes.

The [paired classifiers](robodatakit/memory_cpu.py) learn from the same 1,020 examples. Demonstrations start at 2.90 and 3.10 m, with both the approach instruction and “Continue the survey.” The 509 validation examples come from the two episodes at 3.00 m. Each example ends at its labeled frame. The observation window resets at episode boundaries.

The existing corpus stores elapsed time since the last track in a fifth state column. A current-frame model could read the answer to a timing question directly from that column. Both classifiers discard it. The first eight inputs are the two presence flags, range divided by four, bearing, three centered channel means and an instruction indicator. The final three inputs describe earlier tracks.

```python
import numpy as np

def evidence(states, times, use_history):
    # The last row is the current observation. Earlier rows are chronological.
    age = 15 * (times[-1] - times[:-1])
    tracked = states[:-1, 0] > 0
    if not use_history or not tracked.any():
        return np.zeros(3)
    return (age[tracked][-1] <= np.array([10, 20, 30]) + 1e-9).astype(float)
```

A track last seen 12 frames ago produces `[0, 1, 1]`. The current-frame classifier always receives `[0, 0, 0]`. Each network has 11 inputs, 16 hidden units with a hyperbolic tangent activation and three output scores. This gives 243 allocated parameters and 224 multiply–accumulate operations in the linear layers per decision. Masking the last three inputs gives the corresponding rows of the first weight matrix zero gradient.

For each seed, the [study runner](robodatakit/memory_study.py) checks the initial weights and minibatch indices by digest. Both classifiers take 160 Adam updates at a learning rate of 0.025, with 64 examples sampled uniformly with replacement per update. Cross-entropy rewards the demonstrated activity. The largest output score selects the proposal.

| Training seed | Current frame, labels matched | Short history, labels matched | Current frame, arrivals | Short history, arrivals |
|---:|---:|---:|---:|---:|
| 28 | 490/509 | 509/509 | 10/10 | 9/10 |
| 29 | 479/509 | 509/509 | 10/10 | 9/10 |
| 30 | 490/509 | 509/509 | 10/10 | 9/10 |

The [per-seed results](reference/memory-study.json) use zero inference delay here. Each seed has ten opportunities to arrive across five scenes and two controllers. Permanent departures form a separate test. The three losses in the last column all occur in the **same scene with the same controller**.

## Follow the action into the next observation

At frame 60, the last tracked frame is 29. The two-second window now starts at frame 30. Both classifiers therefore receive the same eleven numbers at this instant, including three zeros for earlier tracks. Training with access to history has changed the learned weights. The history classifier starts searching and the current-frame classifier waits. Their first different camera or state observation occurs at frame 61, after their activities have diverged. The action precedes the change in input.

| Time | Current frame with fixed heading | Short history with fixed heading | Short history with pursuit |
|---|---|---|---|
| 2.00 s | Wait | Wait | Wait |
| 4.00 s | Continue waiting | Begin searching | Begin searching |
| 4.40 s | Recover the track | Recover the track | Recover the track |
| 5.00 s | Approach | Lose the track again and wait | Approach |
| Outcome | Verified arrival | Timeout | Verified arrival |

[Fixed heading](robodatakit/scenario.py) retains the first available approach bearing until the approach or track ends. [Pursuit](robodatakit/scenario_control.py) estimates position and velocity from range, bearing and odometry. It predicts the target position 0.12 s ahead, bounds the turn rate and changes forward speed with heading error. These differences already affect the first turn. At five seconds the two controllers give the same history classifier different observations.

### Separate steering from feedback

A fresh trial allows every new view to change the activity. To isolate execution, take the activity applied at each control tick in the failed trial. Send that sequence to pursuit while recomputing steering, motion, images and tracking. This **frozen replay** holds the high-level requests constant.

```python
from robodatakit.memory_cpu import fit
from robodatakit.memory_replay import rollout
from robodatakit.vision_corpus import read_corpus

policy = fit(read_corpus("lab28-data"), mode="history", seed=28)
fixed = rollout("extended", "fixed", policy)
tape = [frame["action"] for frame in fixed["frames"]]
held = rollout("extended", "pursuit", None, tape=tape)
fresh = rollout("extended", "pursuit", policy)

assert [run["outcome"] for run in (fixed, held, fresh)] == [
    "timeout", "timeout", "verified"
]
assert held["frames"][75]["action"] == "wait"
assert fresh["frames"][75]["action"] == "approach"
```

The failed sequence ends 3.04 m from the target under fixed heading and 2.97 m away under pursuit. Pursuit with fresh decisions reaches 1.09 m. The successful run needs feedback from the new path. A controller swap alone leaves the original request to wait in effect at five seconds.

The [paired analysis](robodatakit/memory_analysis.py) also replays the reverse direction. If the source reaches its goal before the destination, its activity sequence ends. The destination result is `censored`. The comparison stores both distances at the last shared frame. This keeps the evaluator from inventing later actions or counting an incomplete trial as a failure.

### Check the original outage

The [single-person interruption](examples/scenario_outage.json) provides a useful control. At frame 30 both sensors fail. The tracker drops the target on the third miss, at frame 32. By the next policy call at frame 45 it has recovered. The rule keeps requesting `approach`. With fixed steering, the observations first differ at frame 30 and motion first differs at frame 31 because the controller loses range.

The study crosses clear and interrupted sensing with fresh decisions and the clear run's frozen activities. The clear replay reproduces its source. Under interruption the clear tape ends at frame 115, before the fresh rule run arrives at frame 126. The fresh result establishes arrival at 8.40 s. The tape establishes agreement only through frame 115.

SmolVLA also requests identical activity sequences with and without the outage for each controller. It switches to `wander` at two seconds in both conditions and times out in both. With pursuit the physical paths first differ at frame 33. Removing the interruption changes motion while leaving the observed failure in place.

## Test the pretrained policy on matched inputs

The [SmolVLA adapter](robodatakit/memory_smol.py) checks the local base weights, adapter version, corpus digest, camera, activity order and one-step prediction horizon. The [recorded predictions](reference/memory-smolvla.json) come from an adapter trained with seed 17 and eight updates of rank-four low-rank adaptation (LoRA). Training changes 185,664 of 450,231,840 parameters. Its demonstrations show one person as projected landmarks. The rendered two-person crossings also test a change in visual appearance.

SmolVLA expects a fifth state value. The adapter reconstructs age from the same 31 observations available to the rule. A current track gives zero, a previous track gives its age in seconds, and no track in the window gives 31/15 seconds. A second pass masks elapsed time whenever the target is missing. It keeps the trained weights, initial sampling state and controller fixed. The adapter restores the random stream for each paired run.

The first difference in applied activities after masking appears at frame 150 in all four single-person trials. All eight two-person sequences remain unchanged. Neither variant reaches a verified arrival. The classifier experiment retrains both variants and therefore answers a different question about learning from history.

To isolate language, the [instruction probe](robodatakit/memory_experiment.py) takes ten evenly spaced windows from the held-out approach. Each pair uses identical images, state history and random draws. Only the instruction changes. The rule and the history classifier change activities on all ten pairs. The current-frame classifiers change on 10, 8 and 10 pairs in seed order. SmolVLA changes on two. A changed proposal establishes sensitivity to the instruction. Correct execution still requires a separate rollout.

### Run the model locally

The default CPU study omits SmolVLA when `--recording` is absent. For fresh model calls, use the [isolated SmolVLA environment and local base checkpoint](VLA.md) and the [mobile training recipe](CLOSED_LOOP.md#check-a-pretrained-model-on-one-outage). The following commands use Apple's Metal Performance Shaders backend for evaluation. Use `--device cpu` to run on a processor.

```bash
export HF_HUB_OFFLINE=1
robodatakit vla-train lab28-data --backend smolvla --source lab21/base-smol \
  --seed 17 --steps 8 --rank 4 --alpha 4 --horizon 1 --batch-size 1 \
  --validation-limit 2 --lr 0.0002 --output lab28-adapter
OMP_NUM_THREADS=4 robodatakit memory-study lab28-data --output lab28-native \
  --adapter lab28-adapter --source lab21/base-smol --device mps
```

The resulting `smolvla.json` records 48 trials with track age and 12 masked trials. The [recording reader](robodatakit/memory_recording.py) reconstructs each trial from its proposals and checks the digest of every image and state in sequence, the number of calls and the terminal outcome. Replay preserves the recorded inference times. Fresh inference is the path for testing new weights or measuring another device.

## Deliver the same proposal later

The [decision loop](robodatakit/memory_replay.py) distinguishes when a policy starts from when the controller can use its answer. For a request at frame `k` with delay `d` in milliseconds, the first eligible frame is

```python
def delivery_frame(k, d):
    return k + (15 * d + 999) // 1000

assert delivery_frame(60, 600) == 69
assert delivery_frame(0, 1250) == 19
```

A result arriving exactly on a tick becomes available before the next call. The robot waits at startup and then holds the last delivered activity. A single pending request occupies the policy worker, so a busy worker skips the next scheduled call. The controller continues reading current measurements. **Input age** measures time since the observation that produced the active request. The report excludes startup ticks without a delivered request and averages within runs before averaging across runs.

| Timing condition | Activity delivery | Question |
|---|---|---|
| Zero | Same tick | How do decisions differ at a common one-second cadence? |
| 600 ms | Nine ticks later | How does waiting affect execution at the same call rate? |
| Measured | Each policy's calibrated 95th percentile, rounded up to whole milliseconds and then to a tick | How does a fixed estimate of device cost change the result? |
| 1,250 ms | Nineteen ticks later | How do older inputs and skipped calls interact under overload? |

Calibration uses one warm-up followed by the 20 timed instruction probes. The nearest-rank estimates use the tenth and nineteenth ordered durations for the 50th and 95th percentiles. Timings cover prediction through activity decoding, excluding camera simulation and window assembly. The recording used an Apple M5 with four PyTorch threads for SmolVLA. The CPU methods all fit within one control tick. SmolVLA took 505.10 ms at the 50th percentile and 668.97 ms at the 95th percentile. Its measured setting delivers a request eleven ticks after capture. Each trial uses a constant delay, so the measured setting represents one operating point.

| Policy | Zero | 600 ms | Measured | 1,250 ms | Mean input age at measured delay |
|---|---:|---:|---:|---:|---:|
| Recovery rule | 9/10 | 10/10 | 9/10 | 9/10 | 524 ms |
| Current frame | 30/30 | 30/30 | 30/30 | 27/30 | 524 ms |
| Short history | 27/30 | 30/30 | 27/30 | 27/30 | 524 ms |
| SmolVLA | 0/10 | 0/10 | 0/10 | 0/10 | 1,192 ms |

A delay can change the geometry of an encounter. With 600 ms of delay the history classifier's search reaches the controller at 4.60 s, after the person returns. The switch conflicts with the rule at delivery, yet the robot arrives. Under overload, the current-frame classifier with seed 28 makes 62 calls and skips 54 across ten approach trials. Its mean input age rises from 458 to 2,192 ms. The overload comparison includes both effects.

## Read the scores alongside the trajectories

A stop requires six consecutive `approach` ticks on the same track with measured range at most 1.10 m. A **verified arrival** requires the intended person and true range between 1.00 and 1.20 m at all six ticks. The [identity evaluator](robodatakit/identity_replay.py) distinguishes a wrong-person stop, another false stop and a timeout. A recovery starts with the loss of a correct match and counts when the intended person returns within 45 ticks. An unresolved loss remains in the denominator.

An incorrect switch occurs when the applied activity changes and the new activity differs from the recovery rule on that run's observations at delivery. Holding an old activity can produce disagreeing frames without a switch. The rule itself can disagree with its 15 Hz reference between calls. This diagnostic measures agreement with the demonstrator. The physical score measures whether the robot reaches its goal.

| Zero-delay trials | Runs with an incorrect switch | Recoveries within 3 s | Policy calls | Total prediction time on the recording host |
|---|---:|---:|---:|---:|
| Recovery rule | 0/10 | 8/9 | 104 | 0.61 ms |
| Current frame | 0/30 | 24/24 | 303 | 22.96 ms |
| Short history | 0/30 | 24/27 | 312 | 15.07 ms |
| SmolVLA | 10/10 | 7/17 | 138 | 58.77 s |

The table pools classifier seeds and counts each shared baseline once. Across the permanent departures, no policy stopped or issued an approach command on a selected distractor. The three seeds repeat the same geometry and the pretrained model has one short training run. These exploratory comparisons locate a mechanism in this simulator. Independent paths and independently trained adapters are the next units of replication.

## Reproduce an individual comparison

The full study produces 396 policy runs and 180 frozen replays. Eight policy instances each cover six scenes, two controllers and four timing conditions. The masked model adds twelve zero-delay runs. Each of the nine instances supplies twenty frozen comparisons. The CPU-only study produces 336 policy runs and 140 frozen replays.

- `summary.json` contains the portable CPU results for the three fixed delays. Compare it with the [reference summary](reference/memory-study.json).
- `report.json` stores profiles, per-seed counts, run paths and paired contrasts. For each controller or visibility intervention, `live` compares fresh runs, `held` compares the source with its frozen replay, and `feedback` compares the replay with fresh decisions at the destination.
- `runs/*.json.gz` preserves each observation digest, state, proposal, delivery frame, activity, steering command, pose, target gap and recovery event. Frame indices start at zero. A null first difference means the two runs agree through their common horizon.

```bash
cmp reference/memory-study.json lab28/summary.json
robodatakit memory-verify lab28/runs/smolvla-17-measured-outage-fixed.json.gz
robodatakit memory-verify lab28/runs/history-28-frozen-extended-pursuit-from-extended-fixed.json.gz \
  --source-trace lab28/runs/history-28-equal-extended-fixed.json.gz
```

The [verifier](robodatakit/memory_trace.py) treats recorded proposals and elapsed compute times as inputs. It rebuilds scheduling, images, observations, motion and scores. Frozen runs also require the explicit source trace. A successful check of the second example returns `verified: true` and `outcome: timeout`. The first value describes reproducibility. The second describes the robot.

The next experiment holds the steering controller fixed. [Failure mining](MINING.md) asks whether changing the training target at four seconds can prevent the turn, and measures what the robot does when the person never returns.

[Target identity](IDENTITY.md) · [Sensor timing](LATENCY.md) · [Guide](GUIDE.md) · [Commands](docs/README.md)
