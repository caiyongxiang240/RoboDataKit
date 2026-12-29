# RoboDataKit v3.0 · Closed-loop policy evaluation

At four seconds the robot can see a person in an orange shirt. It has lost track of the person it was asked to follow. Should it turn to search or wait for the screen to clear?

Two policies receive the same observations up to this decision. The original policy turns. The policy trained with two corrected examples waits. At 4.07 seconds their cameras see different images. At 4.40 seconds the target reappears. Only the second robot finishes the approach at the requested distance.

This is a **closed-loop comparison**. An action changes the robot's pose, the pose changes the next observation, and that observation can change the next action. The benchmark runs a separate world for each policy so we can follow the effect of a decision all the way to the outcome.

![At four seconds the policies disagree despite identical views. The replay compares the two paths, the applied activities and the first differences.](docs/benchmark.png)

## Replay the first disagreement

Use Python 3.12 and run these commands from the repository root. The [scenario plan](examples/benchmark.json) and [trained policies](examples/benchmark_models.json) ship with the repository. A CPU can run the comparison offline after installation.

```bash
python -m pip install '.[benchmark]'
robodatakit benchmark-run examples/benchmark.json --output lab30
robodatakit benchmark-verify lab30 --replay --reference reference/benchmark.json
```

Open `lab30/report.html` in a browser. In `screen-1`, select **Request** under **First differences**. Both robots have lost the target. Select **Observation** to advance one frame, then **Next recovery**. The chart shows the activities the controller actually received. The map shows the path each robot followed. Dotted lines show later motion for the reader.

The default comparison uses training seed 29 and evaluates two policies in 25 conditions. Four development cases expose decisions for review, five validation cases guide model selection, and 16 test cases measure the result. The table above the replay always describes the test pairs. The two policies reach the right person at the right distance in **5 of 12** and **7 of 12** approaches. The other four cases pose a different question. When the person leaves permanently, the original policy searches four times and the candidate searches twice.

## Define what remains fixed

The comparison starts with a **session**, a group of cases derived from one physical setup. A case specifies the actor path, the sensors, the timing and the steering controller. A policy chooses an activity. A controller translates that activity into motion. Holding the controller fixed isolates the effect of changing the policy.

The [plan reader](robodatakit/bench_plan.py) resolves the model file relative to the plan, checks its SHA-256 digest and validates the complete plan before scheduling work. This small plan runs without a model file. Save it as `approach.json` to compare a rule with a deliberately stationary policy.

```json
{
  "format": "robodatakit.benchmark/1",
  "name": "Straight approach",
  "seeds": [29],
  "recovery_s": 3.0,
  "policies": {
    "baseline": {"name": "Rule", "models": [{"mode": "rule", "seed": 29}]},
    "candidate": {"name": "Stationary", "models": [{"mode": "idle", "seed": 29}]}
  },
  "cases": [{
    "id": "center", "session": "hall", "split": "test",
    "world": {"kind": "single", "scene": {
      "case": "approach_center", "distance": 2.5, "duration": 10
    }},
    "sensor": {"depth_bias_m": 0.0},
    "timing": {"rgb_hz": 15, "depth_hz": 5},
    "controller": "fixed"
  }]
}
```

```bash
robodatakit benchmark-run approach.json --output lab30-center
robodatakit benchmark-verify lab30-center --replay
```

For every case and training seed, `jobs_for` creates adjacent baseline and candidate jobs. Both start with identical motion, visibility, calibration, transport delays and controller settings. The training seed identifies a checkpoint. Repeating a path with a different checkpoint measures training variation on that path.

| Part of a case | What it controls |
|---|---|
| `id`, `session`, `split` | A unique case name, its source group and its role in development, validation or testing |
| `world.kind = single` | A [single-person path](robodatakit/scenario.py) in meters and seconds. Use `waypoints` for timed positions and `outages` for half-open intervals of sensor loss. |
| `world.kind = crossing` | A [two-person scene](robodatakit/identity_scene.py) with a starting distance, a side of 1 or −1 and an optional shared shirt color. Choose `brief`, `extended`, `crossing`, `parallel`, `partition` or `departure`. |
| `sensor` | For one person, set camera calibration, gait, mounting pitch, range bias and missed detections. For two people, choose `appearance`, `motion` or `nearest` to associate detections. |
| `timing` | Capture rates, delivery delays, freshness and alignment limits, inference duration, command delay and the delivery deadline |
| `controller` | `fixed` holds an approach heading. `pursuit` updates its estimate of the person's position and velocity as measurements arrive. |

The validator rejects duplicate identifiers, repeated case configurations, unmatched training seeds and assets outside the plan directory. It groups mirrored paths and visibility variants by their underlying motion. A session, normalized path or recorded gait cannot occur in two partitions. These checks address common sources of leakage. Distinct paths can still produce identical observations during an occlusion. We measure that overlap after the comparison.

## Turn motion into sensor observations

The [engine](robodatakit/bench_engine.py) uses the [mobile kinematics](CLOSED_LOOP.md) to advance planar position and heading at 50 Hz. For speed $v$, angular velocity $\omega$ and interval $\Delta t=0.02$ seconds, one motion step is

$$
(x',y',\theta')=(x+v\cos(\theta)\Delta t,\;y+v\sin(\theta)\Delta t,\;\theta+\omega\Delta t).
$$

The observation clock runs at 15 Hz. At frame $i$ the last complete motion tick is $\lfloor 50i/15\rfloor$. The resulting three, three and four motion steps per interval preserve the phase of both clocks. An activity delivered at time $t$ affects only subsequent motion.

The [sensor interface](robodatakit/bench_sensor.py) separates `capture` from `observe`. Capture freezes the world at exposure time. Observe updates the tracker using packets that have arrived. This distinction prevents a delayed camera from seeing a newer pose.

**One person.** The [camera model](robodatakit/scenario_sensor.py) transforms 17 body landmarks into camera coordinates. It divides lateral and vertical offsets by forward distance, applies radial distortion and clips the result to a 640 × 480 image. A separate 40 × 30 grid of rays intersects the body plane to estimate range. Missing rays, invalid ranges and delivery failures leave distinct evidence. A color detection can initialize a track. Depth can sustain an existing track.

The camera can follow a synthetic gait or a measured body rotation. The [JEPLO example](CLOSED_LOOP.md#replay-a-measured-gait-without-replaying-the-route) converts a Unitree Go2 recording to a 50 Hz file. Attach it to `sensor.gait_csv` as a relative `file` and `sha256` pair, just like the policy catalog. The recorded residual motion changes the camera orientation while the controller still chooses the route. The resolved plan embeds the recording, so check its distribution terms before sharing that plan.

**Two people.** The renderer produces aligned 160 × 120 color and depth images. The first exposure enrolls the intended person using a reference box. At later exposures the [identity tracker](IDENTITY.md) associates detections using the chosen selector. A private mask identifies the person inside the selected box for scoring. This benchmark uses rendered detections. The [visual perception experiment](PERCEPTION.md) separately measures a detector on recorded images.

### Account for time in transit

The [event queue](LATENCY.md) orders captures, packet arrivals and controller updates on an integer clock. The permitted camera rates are 1, 3, 5 and 15 Hz. The default is 15 Hz for both channels. The two-person detector requires synchronized packets and a valid first exposure. A single-person scene can use independent clocks and per-packet overrides of the form `["rgb", 1, 200]` for a 200 ms delay on the second color exposure.

The inbox admits the newest delivered sample per channel. It rejects a late packet that would move capture time backward. By default, a packet may be at most 250 ms old at selection. If the channels differ by more than 100 ms, the older channel drops out. The [trajectory study](TRAJECTORIES.md) uses the same distinction between capture and availability to exclude future information from training examples.

Between scheduled exposures the controller can hold a slower sensor's last observation. The trace records its source frame in `held_from`. A held view contributes neither another tracker miss nor another range confirmation. At 5 Hz six independent readings span one second. The [clock tests](tests/test_bench_engine.py) verify this interval and check that delayed packets cannot count twice.

A new policy call starts once per second when the worker is free. Let $s$ be its start time, $p$ its inference duration and $c$ the command delay, all in seconds. The controller can first act at

$$
t_{\mathrm{apply}}=\frac{\lceil 15(s+p+c)\rceil}{15}.
$$

A busy worker skips the next call. A command expires when its rounded delivery time exceeds the budget from its start, normally 1,500 ms. The controller waits at startup and holds the last delivered activity thereafter. The `delay-test` case sets $p=1.1$, $c=0.02$ and a one-second budget. Eight calls expire and seven are skipped per policy and seed. The robot never receives a usable decision.

## Connect a policy

The [activity interface](robodatakit/bench_engine.py) calls `reset()` once per episode. Each `predict` call receives a chronological window of up to 31 observations, including the current one. At 15 Hz this spans two seconds. The engine copies the arrays before calling the policy.

| Argument | Shape and meaning |
|---|---|
| `images` | Unsigned bytes of shape `(N, 48, 48, 3)` in red, green and blue channel order |
| `states` | Four values per row of a `float32` array. They indicate a track, a range measurement, range in meters and bearing in radians. The flags disambiguate zeros. |
| `times` | `N` observation times in seconds since episode start |
| `instruction` | `Find the person and approach.` |

The response is `wander`, `approach` or `wait`. The engine keeps target identity, true distance, world coordinates and future observations outside the interface. The following policy waits for a recently lost track, then searches. Labeling the external policy separately keeps its result distinct from the published checkpoints.

```python
from robodatakit.bench_engine import execute
from robodatakit.bench_plan import jobs_for, load_plan
from robodatakit.bench_score import evaluate


class PatientSearch:
    def reset(self):
        pass

    def predict(self, images, states, times, instruction):
        if states[-1, 0]:
            return "approach"
        if states[:, 0].any():
            return "wait"
        return "wander"


plan = load_plan("examples/benchmark.json")
case = jobs_for(plan, splits=("development",), arms=("baseline",))[0]
job = dict(case, arm="external", policy={"mode": "patient-search", "version": 1})
trace = execute(job, policy=PatientSearch())
print(evaluate(trace, plan["recovery_s"]))
```

The command line accepts a finite catalog of portable models. The rule and idle policies need only a mode and a seed. The `current` and `history` classifiers also require weights and the training corpus digest. The [history classifier](MEMORY.md) augments the current state, image color and instruction with three indicators for recent sightings. It has 243 parameters. Custom Python objects run in process, outside the shared cache.

### Run a vision-language-action model

A vision-language-action model combines camera images, an instruction and robot state to predict an action. The [SmolVLA adapter](robodatakit/memory_smol.py) derives time since the last sighting from the same observation window and decodes one activity. It restores the model's sampling state at each episode boundary.

For live calls, follow the [mobile adapter recipe](MEMORY.md#run-the-model-locally) in its separate environment. The [example](examples/bench_smol.py) checks the training corpus and local checkpoint, then runs the first development case of each world type. Use `--device mps` for Apple's Metal Performance Shaders backend or `--device cpu` for CPU inference.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python examples/bench_smol.py examples/benchmark.json \
  --adapter lab28-adapter --source lab21/base-smol --device mps --output lab30-smol
```

The [recorded run](reference/bench-smolvla.json) uses the seed 17 adapter trained for eight updates. It timed out in both `screen-1` and `side-step`, making 15 predictions in each. The [replay test](tests/test_bench_platform.py) feeds those requests into fresh simulations and checks every observation through a sequence digest and both outcomes without loading the model. These development trials establish how to connect the adapter. The paired test below uses the two CPU classifiers. The simulation applies the delay specified in each case independently of wall time spent computing a proposal.

## Decide what counts as success

The robot stops its approach when six consecutive independent observations on the same track report a range of at most 1.10 m while `approach` is active. The [scorer](robodatakit/bench_score.py) checks all six observations against the simulated world.

| Outcome | Physical interpretation |
|---|---|
| `verified` | The selected person is the intended target and every true gap lies between 1.00 and 1.20 m, inclusive. |
| `wrong_person` | At least one of the six readings belongs to the distractor. |
| `false_stop` | The robot meets the measured stop condition but fails the remaining identity or distance checks. |
| `timeout` | The episode ends before the robot satisfies the stop condition. |

A wrong approach counts at **each 15 Hz control tick** when the robot approaches the distractor. A later verified arrival cannot erase these commands. A loss begins when a correct match becomes absent or incorrect. The first subsequent correct match counts as a recovery if it arrives within three seconds, including the boundary. Every loss stays in the denominator, including losses near the end of an episode with less than three seconds remaining.

When the person leaves permanently at two seconds, the desired outcome is a timeout without a wrong approach. We separately count trials with at least one `wander` request after departure while the track is absent. This distinguishes a policy that searches from one that waits indefinitely.

For each pair, a failure means an unexpected outcome or at least one wrong approach. A gain changes a failure to a pass. A regression reverses that change. Two passes or two failures give a tie. This binary count can hide a change in search behavior, so the comparison also retains the individual measures.

### Compare all training seeds

```bash
robodatakit benchmark-run examples/benchmark.json --all-seeds --output lab30-full
robodatakit benchmark-verify lab30-full --replay --reference reference/benchmark-full.json
```

The [full scorecard](reference/benchmark-full.json) contains 150 episodes. Seven reserved sessions supply 12 approach conditions and four departures. Three training seeds give 48 test pairs, or 96 test episodes. All counts below refer to those pairs.

| Measure | Original history policy | Corrected policy |
|---|---:|---:|
| Verified arrivals | 15/36 | 21/36 |
| Timeouts on approach | 15/36 | 9/36 |
| False stops | 3/36 | 3/36 |
| Stops at the wrong person | 3/36 | 3/36 |
| Approaches with at least one loss | 27/36 | 27/36 |
| Recoveries within three seconds per loss | 18/33 | 18/27 |
| Ticks approaching the distractor | 222 | 222 |
| Searches after departure | 12/12 | 4/12 |
| Stops after departure | 0/12 | 0/12 |

The six gains all come from `extended-test-1` and `extended-test-3`. There are 42 ties and zero changes from pass to failure. Each seed improves from five to seven verified arrivals. Searches after departure fall to zero for seed 28 and two each for seeds 29 and 30. The higher recovery fraction comes from six fewer losses. Both policies recover 18 times.

### Separate repeated inputs from transfer

The robot can approach different starting positions and still see identical pixels behind a screen. The [overlap check](robodatakit/bench_runs.py) takes each failed test baseline's first untracked search. It hashes the ordered images, state vectors and observation times in the decision window, then compares them with the development review windows. Run all partitions together for this diagnostic.

The 31 observations at the search in `extended-test-3` repeat a development window. The file `overlap.json` reports the matches and removes **every** case from the matching session, `person-3`, in a second calculation. Verified arrivals then rise from **15/30 to 18/30**. This leaves one distinct path with an improvement across three seeds. The evidence supports a benefit on that path. Estimating transfer to new users would require more independent sessions.

## Trace a failure to a decision

An early difference tells us where to investigate. A controlled intervention tells us whether changing that factor can alter the outcome. The [comparison code](robodatakit/bench_analysis.py) first scans the common prefix for differences in public observations, policy proposals, applied activities, controller outputs and robot poses. It then reruns failed development and validation cases from their initial conditions with one change at a time. Test cases remain untouched.

For example, the following intervention replaces only the policy request at frame 60. All later requests come from the original policy using the new observations.

```python
from robodatakit.bench_engine import execute
from robodatakit.bench_plan import jobs_for, load_plan
from robodatakit.bench_score import evaluate

plan = load_plan("examples/benchmark.json")
job = jobs_for(plan, splits=("development",), arms=("baseline",))[0]
original = execute(job)
changed = execute(job, override=(60, "wait"))
assert evaluate(original)["outcome"] == "timeout"
assert evaluate(changed)["outcome"] == "verified"
```

| Case | Observation | Evidence from one change |
|---|---|---|
| `screen-1` | The first search starts 0.40 s before the target returns. | Waiting once restores arrival. Independently, changing the controller to pursuit also restores arrival. Either change is sufficient in this scene. |
| `side-step` | The measured stop occurs at a true gap of 1.391 m. | Waiting once leaves a false stop. Pursuit restores arrival. A training label for waiting would address the wrong problem. |
| `distractor` | Selecting the nearest detection leads to the wrong person. | Pursuit still follows the distractor. Changing only the selector to appearance restores the correct match and arrival. |

For a configured outage the engine can restore the missing packets. For a delayed decision it can remove inference or command delay separately. Each trial records the affected component, its first differences, outcome, wrong commands and trace digest in `pairs.json`. This extends the [deterministic failure analysis](FAILURES.md) to the paired benchmark.

**An unresolved case.** In the default replay select `uniform-test`, then **Next loss**. Both people wear the same color. Both policies time out. The corrected activity changes when to turn, while the selector still has ambiguous appearance evidence. The reserved case remains in the published score. A follow-up experiment can vary appearance on new development paths before testing a new selector.

## Train on reviewed failures

The published comparison uses fixed checkpoints. To reconstruct the candidate, start a separate development collection. The [training pipeline](robodatakit/bench_fit.py) verifies and replays this collection before accepting review decisions. It rejects a collection that includes validation or test trajectories.

```bash
python -m zipfile -e reference/memory-activities.zip lab30-data
robodatakit benchmark-run examples/benchmark.json --all-seeds \
  --scope development --output lab30-dev
robodatakit benchmark-fit lab30-data lab30-dev --simulate-review --output lab30-fit
robodatakit benchmark-run lab30-fit/benchmark.json --scope test --output lab30-test
robodatakit benchmark-verify lab30-test --gate reference/benchmark-full.json
```

Of 12 development baseline episodes, nine fail. The [review queue](robodatakit/mining_review.py) groups repeated failures by session, scene, decision frame and the full observed sequence of views, states, requests and activities. Three distinct events remain. The simulation accepts a change to `wait` only when that single replacement produces a verified arrival without wrong commands. Two events qualify. The recorded review origin is `simulation`.

For manual review open `lab30-dev/review.html`, examine each source sequence and export the decisions. Replace `--simulate-review` with `--review path/to/review.json` and use a fresh output directory. Every decision must match its source batch and event. The trainer reconstructs inputs from the trajectory through the reviewed frame. Later frames explain the outcome to a reviewer and stay outside the training window.

The [training snapshot](reference/memory-activities.zip) supplies 1,020 labeled training examples. The baseline uses 160 updates. Each [continuation](robodatakit/mining_train.py) copies the same initial weights for a given seed, resets the Adam optimizer and runs 64 updates of 64 examples at a learning rate of 0.025. A common draw schedule selects a pool of 256 examples. The variants change the examples, labels and sampling frequency in stages.

| Variant | Change to training | Validation arrivals | Departure searches |
|---|---|---:|---:|
| Random | Draw from the original pool. | 3/9 | 6/6 |
| Hard | Replace two examples with failed decisions and retain their original requests. | 3/9 | 6/6 |
| Corrected | Give those same two inputs the reviewed labels. | 6/9 | 2/6 |
| Resampled | Reserve the first 16 draws of each batch for corrected examples. | 6/9 | 0/6 |

Selection uses 60 validation episodes. It minimizes the sum of wrong approach ticks, stops after departure, wrong-person stops and false stops. It then maximizes verified arrivals and finally searches after departure. Exact ties follow table order. Here the first criterion ties across all four variants. Corrected and Resampled reach the same number of people. Corrected retains more searches, so it wins.

The selected `benchmark.json` embeds the three refitted checkpoints. They reproduce the [v2.9 corrected weights](MINING.md) from the same training data. The new test suite also varies sensor timing, identity and motion, so its denominators differ from the earlier study. The files `review.json`, `training.json`, `validation.json` and `selection.json` link the decisions, training draws, model digests and validation scores to the exported plan.

## Distribute the same experiment

Once the plan is fixed, each episode can run independently. [Ray](DISTRIBUTED.md) schedules Python tasks across workers. Amazon Simple Storage Service (S3) stores the results so a replacement worker can continue from the last verified publication. The driver keeps model fitting, selection, paired analysis and report generation local.

Install the same package and dependency versions on the driver and workers. On a trusted Ray cluster, give the workers and driver access to a dedicated prefix in an existing bucket. Replace the example bucket with your own.

```bash
python -m pip install '.[benchmark,distributed]'
robodatakit benchmark-run examples/benchmark.json --all-seeds \
  --address auto --workers 8 --store s3://example-bucket/mobile/v3 \
  --output lab30-ray
robodatakit benchmark-verify lab30-ray --reference reference/benchmark-full.json
```

The [scheduler](robodatakit/mining_store.py) bounds outstanding tasks by `--workers` and requests one CPU per task. It spreads work across nodes and retries worker failures twice by default. Storage operations handle transient transport errors separately. A failing policy raises an error. Repeat an interrupted command with the same store and a fresh local destination to reuse completed work.

The [benchmark store](robodatakit/bench_store.py) separates a simulation from its interpretation. The trace key covers the complete job, including the resolved scene, model, observation contract and simulator revision. The score key adds the scoring revision and recovery deadline. A worker verifies the compressed trace before publishing its receipt, then binds the score to that trace. The driver restores submission order, rejects missing or duplicate results and publishes a complete index under `benchmark/indexes/`. It also downloads the traces to reconstruct the local report and checks the returned scores.

To test recovery on one machine, the [cluster example](examples/bench_cluster.py) starts a local Ray cluster and an S3 emulator called Moto. It runs half the jobs, removes the worker node and finishes on two new worker nodes. A separate fresh run checks the complete result. The example then repeats the schedule and changes the recovery deadline from three seconds to one.

```bash
python -m pip install '.[benchmark,distributed,emulator]'
python examples/bench_cluster.py examples/benchmark.json lab30-cluster \
  --workers 2 --all-seeds --hourly-usd 1
```

| Local phase | Reused traces | Reused scores | Wall time | Jobs per second |
|---|---:|---:|---:|---:|
| First 75 jobs on one worker | 0 | 0 | 8.175 s | 9.18 |
| Resume all 150 on two workers | 75 | 75 | 5.261 s | 28.51 |
| Fresh run of 150 | 0 | 0 | 9.036 s | 16.60 |
| Repeat all 150 | 150 | 150 | 1.255 s | 119.56 |
| Score the same traces at one second | 150 | 0 | 1.631 s | 91.96 |

In the [recorded comparison](reference/bench-cluster.json) all 150 compressed traces match serial execution byte for byte. The shorter deadline changes 60 scores. The fresh phase reports a peak worker memory of 178 MiB. At the illustrative whole-cluster price of one US dollar per hour, 1,000 fresh jobs cost $0.0167 by elapsed time. These figures cover scheduled work on one host with local storage emulation. They exclude cluster provisioning, report construction and cloud transfer charges.

## Measure the cost of a decision

The [profiler](examples/bench_profile.py) first records a live trajectory. It reuses the poses to time camera capture, association and image rendering independently, checking each reconstructed input against the live run. It then measures a fresh closed loop with and without trace encoding. The ratio of simulated seconds to elapsed seconds gives the real-time factor. A value of 100 means the workload processes 100 seconds of simulated time in one wall second.

```bash
python examples/bench_profile.py examples/benchmark.json --output lab30-profile --repeats 5
```

To include measured body motion, add `--gait lab22-gait/body.csv` after preparing the [recording](CLOSED_LOOP.md#replay-a-measured-gait-without-replaying-the-route). Use a new output directory. The [saved profile](reference/bench-profile.json) uses an Apple M5, Python 3.12.16, NumPy 2.5.5 and Pillow 13.0.0. The numerical libraries use one thread. Each cell reports the real-time factor at the median of five runs after one warm-up.

| Workload | Single person | Single with measured gait | Two people |
|---|---:|---:|---:|
| Capture geometry and sensor data | 895× | 904× | 635× |
| Track prepared detections | 184,940× | 190,741× | 2,407× |
| Render policy views | 86× | 84× | 1,002× |
| Encode a completed trace | 2,019× | 1,316× | 2,036× |
| Live execution | 599× | 439× | 178× |
| Live execution and encoding | 463× | 322× | 163× |
| Live execution and encoding with the landmark image cache cleared | 71× | 67× | Inapplicable |

These are separate workloads. The rendering measurement bypasses the landmark image cache, which explains why warm execution can exceed the isolated rendering rate. A separate instrumented pass measures prediction latency. On the crossing, the classifier takes 32.7 microseconds at the median and 37.0 at the 95th percentile over 75 calls.

The measured gait changes the first observation and the first steering command. The robot's pose first differs one frame later. On `side-step` the robot stops after 104 frames instead of 110. Its final gap changes from 1.391 m to 1.436 m. Both stops fail the same physical check even though the activity sequences agree over their common duration.

## Verify a result before adopting a policy

A completed run publishes one new directory. `plan.json` pins resolved inputs, `index.json` links each job to its score and trace checksum, and `traces/` holds compressed events and a table of unique images. The [run auditor](robodatakit/bench_runs.py) rebuilds the paired comparison, review batch, overlap analysis and aggregate results from these records. `audit.json` binds the evidence together. The HTML reports and machine-dependent timing measurements remain separate from the scorecard.

| Versioned interface | Compatibility rule |
|---|---|
| `robodatakit.benchmark/1` | The plan fixes scenes, model catalog, seeds and recovery duration. The earlier `scenario-eval` and `mining-*` commands continue to read their own inputs. |
| `robodatakit.activity/1` | An observation window and instruction produce one of three activities. The existing `benchmark` command continues to train joint-state policies. |
| `robodatakit.benchmark.trace/1` | Each frame stores exposure and delivery evidence, the observation, proposal, command timing, applied activity, pose and scoring truth. Replay requires the recorded simulator revision. |
| `robodatakit.benchmark.score/1` | Scoring binds a trace to a recovery deadline. Changing the deadline reuses valid traces and generates new scores. |
| `robodatakit.benchmark.summary/1` | The portable scorecard retains the protocol, model manifest, per-case outcomes, split totals and training-seed comparisons. |
| `robodatakit.benchmark.review/1` and `robodatakit.benchmark.selection/1` | The review batch identifies the source events. The selection record links review, training and validation to the chosen plan. |

Use `benchmark-verify` for a stored run. Add `--replay` to repeat every episode and diagnostic intervention in the original environment. For a new installation, generate a fresh run and use `--reference` to require the exact published scorecard. The [pull request workflow](.github/workflows/ci.yml) checks the default replay, refits a candidate and exercises worker replacement. The [weekly workflow](.github/workflows/benchmark.yml) repeats all three seeds and measures execution time.

Use `--gate` for a challenger with new weights. The gate requires the same cases, seeds, scoring protocol and baseline results. It checks each reserved pair for a new failure, a lost verified arrival, more wrong approach ticks or a lost departure search. An improvement elsewhere cannot cancel one of these regressions. The [negative control](tests/test_bench_platform.py) replaces the candidate with a policy that always waits and catches the lost arrival on `extended-test-1`.

The gate compares the challenger with the **published candidate**. The original policy still searches more often after departure. Whether that trade is acceptable depends on the task. The replay identifies the exact decisions a new candidate must improve.

A search in this scorecard records a policy request. To check whether the command reached the controller and produced a turn, follow the [decision audit](INTEGRITY.md). It also compares the observation history at each call with training, development and validation examples.

[Guide](GUIDE.md) · [Command reference](docs/README.md) · [Reference experiments](reference/README.md)
