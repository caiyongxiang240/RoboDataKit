# RoboDataKit v2.9 · What should a policy learn from a failed approach?

At four seconds the robot starts to turn. The person it follows has been out of sight for two seconds. At 4.4 seconds the tracker finds the person again. The turn continues until the next policy call at five seconds. By then the tracker has lost the person a second time. The [policy memory study](MEMORY.md) showed how a different steering controller changes this outcome. Can the policy learn to wait while the controller stays fixed?

Two corrections from simulated interventions raised verified arrivals from **48 of 54 to 54 of 54** on reserved paths. The same policy searched less often when the person left permanently, falling from **18 of 18 to 6 of 18**. Two paths account for all six gains. One repeats an observation window from training. The experiment measures both the benefit of waiting and the cost of applying that lesson elsewhere.

![A development replay at the four-second search decision, with the simulated correction and arrival and departure counts on reserved paths.](docs/mining.png)

## Reproduce the comparison

Run these commands from the repository root in a fresh Python environment. The [archived demonstrations](reference/memory-activities.zip) preserve the exact camera images, state vectors and activity labels used in v2.8. The experiment trains a small classifier on the CPU. It requires no model download.

```bash
python -m pip install '.[replay]'
python -m zipfile -e reference/memory-activities.zip lab29-data
robodatakit mining-collect lab29-data --output lab29-dev
robodatakit mining-train lab29-data lab29-dev --simulate-review --output lab29
robodatakit mining-verify lab29
cmp reference/mining-study.json lab29/summary.json
```

Open `lab29-dev/review.html` to replay the failed approaches. Use **Return to decision** after scrubbing through the video. Open `lab29/report.html` to see the recorded corrections and switch between validation and test results. Both pages work offline. The example uses simulated corrections so that anyone can reproduce the [reference counts](reference/mining-study.json). A [human review](#review-the-correction) produces a separate experiment.

The three commands separate evidence collection, learning and verification. The reviewer can inspect all development failures before training starts. The training process selects a candidate on validation paths before it schedules a single test. The verifier checks the published record without spending another test run.

## Fix the comparison before collecting failures

The robot follows one of two people through a crossing. The [identity tracker](IDENTITY.md) starts with a box around the intended person, then matches detections by appearance and motion. On a mirrored path the initial box comes from the opposite side. An identity mask lets the evaluator identify the person under a detection. Only the evaluator sees that mask.

The [scene generator](robodatakit/mining_scene.py) varies the depth of the intended path and alternates the initial side. It preserves the other person's motion. For each path, the simulator runs an open crossing, a brief occlusion from 2.0 to 2.8 seconds, an extended occlusion from 2.0 to 4.4 seconds, and a permanent departure at 2.0 seconds. All four variants and all training seeds stay together. The first development path reproduces the original 3.45 m crossing.

| Partition | Paths | Policies per seed | Episodes with three seeds | Decision it supports |
|---|---:|---:|---:|---|
| Development | 6 | 1 | 72 | Which decisions merit review? |
| Validation | 4 | 5 | 240 | Which training condition should advance? |
| Test | 6 | 2 | 144 | How does that condition compare with its starting policy? |

The [decision loop](robodatakit/memory_replay.py) captures a view and updates steering 15 times per second. The policy chooses an activity once per second. `approach` moves toward the tracked person, `wait` holds position and `wander` initiates a search. Fixed steering, the same detector, zero added inference delay and a 15-second horizon apply throughout. Every policy controls its own trajectory. Its actions change the images it receives next.

A verified arrival requires six consecutive approach frames within the measured stopping threshold of 1.1 m on one track. On all six frames, the [physical check](robodatakit/identity_replay.py) must confirm the intended identity and a true distance between 1.0 and 1.2 m. A track loss begins when a correct track becomes absent or incorrect. A recovery counts if the correct person returns within three seconds of that loss. One episode can contribute several losses.

When the person leaves permanently, a timeout is the expected outcome. The study counts stops on those paths separately. It also counts whether the policy requests `wander` at least once without a track after departure. This second measure distinguishes a robot that searches from one that simply waits until the horizon.

## Locate the decision that changes the outcome

The [collector](robodatakit/mining_runs.py) flags an episode when the outcome differs from the expected outcome or when the robot applies an approach command to the other person. The [locator](robodatakit/mining_review.py) first checks for an approach proposal aimed at the distractor. Next it looks for the first untracked search. Its fallbacks are a disagreement with the recovery rule and the final policy call. This procedure identifies a decision to investigate. A replay tests whether changing it helps.

On the first development path, frame 29 is the last correct observation before the screen hides the person. At frame 60, the classifier receives frames 30 through 60. The last positive observation has just left its two-second history. The classifier asks to search. It continues turning through the brief recovery at frame 66, then loses the person at frame 75.

The following example repeats this trial and changes exactly one proposal. The simulator computes every later image, proposal and steering command from the new trajectory.

```python
from robodatakit.memory_cpu import fit
from robodatakit.mining_review import locate
from robodatakit.mining_scene import execute, jobs_for, score, simulate, unpack
from robodatakit.vision_corpus import read_corpus

policy = fit(read_corpus("lab29-data"), mode="history", seed=28)
job = jobs_for(policy, "development")[0]
raw = simulate(job)
run = unpack(raw)
frame = locate(run, score(raw))
trial = execute(job, override=(frame, "wait"))
assert (frame, run["outcome"], trial["outcome"]) == (60, "timeout", "verified")
```

The collector groups identical failures within a path and scene. It compares the decision index and the full sequence of image digests, states, proposals and applied activities. The three seeds produced identical failures on each of two paths, `development-01` and `development-05`. The queue therefore contains **two decisions from six timeouts**. Each entry in `batch.json` lists all source traces. The simulator tests the first representative of each group and offers `wait` only if it produces a verified arrival with zero approaches to the distractor. A departure never receives this suggestion.

## Review the correction

A reviewer needs to see what happened after a decision to judge its consequences. A policy needs the information that was available when it made the decision. The [review page](robodatakit/mining.html) separates these roles. Its timeline shows future motion for inspection, while its export records only the reviewer, the batch identifier and one decision with a reason for each event.

1. Open `lab29-dev/review.html` and enter a reviewer name. Inspect the camera view, target match, distance and applied activity at the marker.
2. **Keep** preserves the original proposal. **Replace** assigns a different activity. **Exclude** removes the event from every continuation run. Record the reason for each choice.
3. Complete the queue and retain at least one example. Export `review.json`, place it in the repository root and run the following commands with the same collection and runtime.

```bash
robodatakit mining-train lab29-data lab29-dev --review review.json --output lab29-human
robodatakit mining-verify lab29-human
```

The [validator](robodatakit/mining_review.py) rejects unknown or duplicate decisions, missing reasons, stale batch identifiers and inconsistent labels. It also distinguishes an imported human review from `--simulate-review`. The latter mode accepts verified interventions and excludes cases without a verified correction. The reference run uses this mode for both labels. The batch digest ties the review to the corpus, training seeds, simulator and observed results. A new collection can require a new review.

The trainer rebuilds each input from the original trace. The relevant slice in `example` ends at the decision itself.

```python
start = max(0, index + 1 - WINDOW)
frames = run["frames"][start : index + 1]
views = np.stack([image(run, i) for i in range(start, index + 1)])
states = np.array([f["state"] for f in frames], dtype=np.float32)
times = np.array([f["t"] for f in frames])
return _features(views, states, times, APPROACH, "history")
```

The [feature extractor](robodatakit/memory_cpu.py) uses track presence, range availability, normalized distance, bearing, three centered color averages from the current 48 × 48 image, the instruction and three indicators for a track in the preceding 10, 20 and 30 frames. The input has eleven values. The true identity, true distance and future outcome remain in the evaluation record. [Regression tests](tests/test_mining_review.py) check the observation boundary and review provenance.

## Separate the effect of a label from the effect of repetition

For each of seeds 28, 29 and 30, the [v2.8 classifier](robodatakit/memory_cpu.py) learns from 1,020 demonstration windows for 160 updates. Its 16 hidden units and three activity outputs give 243 trainable parameters. The original 509 validation windows stay outside the training pool. Each continuation copies the same starting weights for its seed and resets the Adam optimizer. It takes 64 more updates of 64 examples at a learning rate of 0.025.

The [training plan](robodatakit/mining_train.py) draws 256 background windows without replacement. The reference review retains two hard examples, meaning observations at which the starting policy failed. These occupy the first two rows whenever a condition uses them. The other 254 rows stay fixed. The plan also draws one shared matrix of row indices so a comparison can hold the order of updates constant.

| Condition | Training pool | Sampling | Question |
|---|---|---|---|
| `baseline` | Original checkpoint | No additional updates | What did the starting policy do? |
| `random` | 256 demonstration windows | Uniform | What does more training alone change? |
| `hard` | Replace two rows with failures and their own proposals | Same draws | Does replaying uncorrected failures help? |
| `corrected` | Same inputs with reviewed targets | Same draws | What changes when only the labels change? |
| `resampled` | Same inputs and reviewed targets | Reserve 16 draws per batch for failures | What changes when the labels appear more often? |

The first comparison changes the update budget. Moving from `random` to `hard` changes both the observations and the source of their targets. The two cleanest contrasts are `hard` against `corrected` for label quality and `corrected` against `resampled` for sampling frequency.

For `n` retained events the implementation uses the same random generator for all four continuations within a seed.

```python
rng = np.random.default_rng([seed, 29])
sample = rng.choice(len(x), 256, replace=False)
uniform = rng.integers(256, size=(64, 64), dtype=np.int64)
concentrated = uniform.copy()
concentrated[:, :16] = rng.integers(n, size=(64, 16))
```

The remaining 48 draws still cover the entire pool. For two events, the expected share of hard draws is `16/64 + (48/64) × (2/256)`, about 25.6%. The uniform conditions drew 33, 32 and 38 hard examples across 4,096 draws per seed. Resampling drew 1,051 for each seed. `training.json` records those counts with the background indices and digests of the starting weights, inputs, labels, batches and final weights.

## Select once and test on reserved paths

The [selection rule](robodatakit/mining_train.py) first requires every seed, path, scene and training condition exactly once. It ranks the four continuations across all seeds. It minimizes the sum of incorrect approach commands, wrong-person stops, false stops and stops on departure trials. It then maximizes verified arrivals, followed by searches after departure. Any remaining tie follows the order of the training table.

| Validation condition | Verified arrivals | Recoveries within three seconds | Searches after departure |
|---|---:|---:|---:|
| Starting policy | 33/36 | 36/39 | 12/12 |
| Random demonstrations | 33/36 | 36/39 | 12/12 |
| Uncorrected failures | 33/36 | 36/39 | 12/12 |
| Corrected labels | 36/36 | 36/36 | 4/12 |
| Resampled corrections | 36/36 | 36/36 | 0/12 |

Every condition had zero incorrect approach commands and zero incorrect stops. Changing the labels recovered the three missed arrivals. Increasing their sampling frequency added no arrivals and removed the four remaining searches. The search criterion therefore selected `corrected`. The [study driver](robodatakit/mining_study.py) writes `selection.json` with the validation digest, review, training record and finalist checkpoint identities before calling `run_split` on the test paths.

| Test seed | Starting arrivals | Corrected arrivals | Starting searches after departure | Corrected searches after departure |
|---|---:|---:|---:|---:|
| 28 | 16/18 | 18/18 | 6/6 | 0/6 |
| 29 | 16/18 | 18/18 | 6/6 | 3/6 |
| 30 | 16/18 | 18/18 | 6/6 | 3/6 |
| All | 48/54 | 54/54 | 18/18 | 6/18 |

Both policies recovered 54 losses within three seconds. The starting policy had 60 losses and the corrected policy had 54. The improvement came from avoiding six additional losses. Neither policy stopped after departure or approached the distractor. The drop in search frequency matters for tasks that require active reacquisition. A system that rewards arrivals alone would miss that change.

### How much independent evidence supports the gain?

The comparison pairs outcomes by path, visibility schedule and training seed. Let `d[g]` be the sum of corrected arrival indicators minus starting arrival indicators for path `g`. The observed gain is `100 × sum(d) / 54 = 11.11` percentage points. The six path differences are `[3, 0, 3, 0, 0, 0]`. The six wins all occur after extended occlusion on two paths.

The [paired calculation](robodatakit/mining_train.py) flips the sign of each whole path difference. This keeps repeated scenes and seeds together. Under a null model in which each path's sign is independently exchangeable, two of the four equally likely sign assignments have an absolute sum at least as large as six. The exact two-sided probability is **0.50**. These deliberately constructed paths give an exploratory comparison with two informative groups. They provide little evidence for a population-wide effect.

A second check asks whether different paths can produce the same observation. After evaluation, `overlap.json` compares the first untracked search in each failed baseline test run with retained development decisions. It hashes the preceding window through the decision frame, including every image digest, state and timestamp. On `test-03` at 3.43 m, all 31 observations match `development-01` at 3.45 m for every seed. The person is behind the screen throughout this window.

Removing the entire matching path, including all schedules and seeds, leaves **42/45 versus 45/45** verified arrivals. The remaining gain comes from `test-01`. This post hoc check preserves the original selection and the primary result. It examines exact matches at those specific decisions. Broader claims about transfer would need independently recorded scenes and a new test set.

## Schedule simulations with Ray and Amazon S3

The same experiment can send each simulation to a Ray worker. Ray schedules Python tasks across available processors. Amazon Simple Storage Service (S3) holds the evidence so another worker can resume a job after an interruption. The driver trains the small classifiers, prepares the schedule, assembles the review queue and selects the candidate. Each worker runs a complete episode and writes its own trajectory. Only scores and execution statistics return through Ray.

For a cluster, install the same package, Python, NumPy and Pillow versions on every node. Run the driver on a machine attached to the trusted cluster. Give each worker access to the same existing bucket and a dedicated prefix through its runtime identity. The [distributed processing guide](DISTRIBUTED.md) covers shared storage and worker setup. Replace the example bucket with your own.

```bash
python -m pip install '.[distributed,convert]'
store=s3://example-bucket/robodatakit/mining-v29
robodatakit mining-collect lab29-data --output lab29-ray-dev \
  --store "$store" --address auto --workers 8
robodatakit mining-train lab29-data lab29-ray-dev --simulate-review \
  --output lab29-ray --store "$store" --address auto --workers 8
robodatakit mining-verify lab29-ray
cmp lab29/summary.json lab29-ray/summary.json
```

Omitting `--address` with a store starts a local Ray runtime. Omitting both runs simulations serially. In the Ray version, `--workers` limits the number of outstanding tasks. Each requests one CPU. The [scheduler](robodatakit/distributed.py) uses Ray's `SPREAD` strategy, waits for one completion and fills the available slot. Bounded submission limits outstanding references even when a few episodes take much longer than others. The driver still holds the job list and result index in memory.

### Keep simulation and scoring independent

The [storage protocol](robodatakit/mining_store.py) uses two keys. The simulation key identifies the trajectory. It includes the implementation revision, sensor settings, path, visibility schedule, controller, latency and policy snapshot. A learned policy includes its training seed, corpus digest and weights. Identical jobs under different condition names can share one simulation. Each condition keeps its own evaluation row.

The score key adds a scoring revision and the recovery deadline. For example, a return after 2.4 seconds counts under a three-second deadline and misses a one-second deadline. The camera history stays the same. In the same Python session as the single-decision replay, the following calls change only that deadline for the 24 development episodes of one policy.

```python
from robodatakit.mining_store import run_jobs

jobs = jobs_for(policy, "development")
options = dict(store="s3://example-bucket/robodatakit/mining-v29", address="auto", workers=8)
rows, first = run_jobs(jobs, recovery_s=3.0, **options)
revised, second = run_jobs(jobs, recovery_s=1.0, **options)
assert [r["key"] for r in rows] == [r["key"] for r in revised]
assert all(a["score_key"] != b["score_key"] for a, b in zip(rows, revised))
```

Each worker compresses a trace with a table of unique camera images. It removes measured execution time from the deterministic record and reports timing separately. The worker uploads the content by digest, checks the stored bytes and publishes a small receipt that points to the verified object. It then writes a score receipt bound to that object. Conditional writes guard against replacing a newer receipt during repair. Even a score hit requires a verified trajectory download.

If a worker exits between those publications, Ray can retry the task twice by default. The replacement reads the completed trace and computes the missing score. The storage client handles transient transport failures separately. Application exceptions propagate to the driver. The scheduler stops if no job completes within the progress timeout, which defaults to 180 seconds. To resume an interrupted study, repeat the command with the same inputs and store. Completed receipts survive the loss of the local staging directory.

The driver restores submission order, checks every job and score key and publishes one complete index under `mining/indexes/`. A repeated attempt cannot add another sample. Local output appears only when the stage finishes and the destination must be new. The local study keeps every failed trace and one verified success per policy when available. The shared store keeps every simulated trajectory. The [storage tests](tests/test_mining_store.py) exercise missing and damaged artifacts and the [training tests](tests/test_mining_training.py) check pairing and publication order.

## Measure the cost of recovery

The [benchmark](examples/mining_cluster.py) starts a disposable local Ray runtime and a loopback S3 emulator called Moto. It uses test credentials and first runs a cold schedule, then repeats it in a fresh prefix and deliberately terminates one worker after another client can read the published trace. A replacement process must finish the same job. The benchmark then reuses all scores and finally shortens the recovery deadline.

```bash
python -m pip install '.[distributed,convert,emulator]'
python examples/mining_cluster.py lab29-cluster --workers 2 --hourly-usd 1.0
python examples/mining_cluster.py lab29-scale --workers 2 --hourly-usd 1.0 \
  --dataset lab29-data --seeds $(seq 28 68)
```

The first command after installation runs the recovery rule on 24 development episodes. The larger schedule adds 41 independently initialized classifiers to that rule, giving 42 policies × 6 paths × 4 schedules = **1,008 jobs per pass**. This benchmark measures infrastructure separately from the three-seed training experiment.

| Pass on one local node | Seconds | Jobs/s | Reused traces | Reused scores | Estimated USD per 1,000 jobs |
|---|---:|---:|---:|---:|---:|
| Cold | 68.47 | 14.72 | 0 | 0 | 0.01887 |
| One worker interrupted | 61.08 | 16.50 | 1 | 0 | 0.01683 |
| Repeat | 7.50 | 134.38 | 1,008 | 1,008 | 0.00207 |
| Shorter recovery deadline | 10.48 | 96.16 | 1,008 | 0 | 0.00289 |

The [recorded benchmark](reference/mining-cluster.json) uses two workers on one arm64 Mac. Peak resident memory reached 173.47 MiB for a returning worker. The first three passes produced the same ordered index digest. Rescoring changed 504 results. Each timing is a single observation. The interrupted run establishes that a replacement preserves the result. It cannot establish a speed advantage.

The estimate multiplies elapsed seconds by the assumed price of the entire cluster per hour and by `1000 / (3600 × jobs)`. The table assumes one US dollar per cluster hour. It covers scheduling through index publication on an already running cluster. Training, startup, independent verification, storage fees and network charges fall outside this estimate. Actual cloud throughput and costs require measurements on the intended deployment.

## Audit a saved result

`mining-verify` reads `audit.json`, checks the review and training digests, reconstructs the checkpoint identities and repeats selection from the validation index. It verifies test pairing, recomputes the aggregate comparison and scores the retained traces again. The reference study checks 36 retained validation and test trajectories. The audit detects inconsistent artifacts within a saved study. Keep the original output and use a new directory for each review or training change.

The test reveals where the next data collection would be most useful. Include temporary occlusions and permanent departures that look alike up to the decision. Measure when a new observation distinguishes the two cases. A policy that can use that evidence may learn when to stop waiting.

Does the correction still help when the controller changes or a command arrives late? [Closed-loop policy evaluation](BENCHMARK.md) puts both checkpoints through the same changes. Start with the crossing at four seconds, then compare the decisions on a path where the tracker selects the wrong person.

[Policy memory](MEMORY.md) · [Distributed processing](DISTRIBUTED.md) · [Guide](GUIDE.md) · [Commands](docs/README.md)
