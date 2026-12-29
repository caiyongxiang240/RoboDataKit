# RoboDataKit v3.1 · Evaluation integrity

At four seconds the policy asks the robot to search. The benchmark records the request. The robot spends all 225 frames in the same pose.

The explanation lies between the policy and the controller. In this timing experiment each prediction takes 1.10 seconds, and the command takes another 20 milliseconds to travel. The deadline is one second. Every prediction expires. A score based on requests alone gives the robot credit for a search it never executes.

The [mobile benchmark](BENCHMARK.md) also raises a question about the inputs to a decision. A retrained policy reaches the intended person in **21 of 36** approaches, up from **15 of 36**. All six additional arrivals occur in two sessions. At the moment the original policy starts searching, both sessions reproduce an observation history seen earlier in development or validation.

We can investigate both findings with the same unit of evidence, **one call to the policy**. Looking backward from that call reveals the observations the policy could use. Looking forward reveals whether its decision reached the controller and changed the robot's motion.

![A shared 31-frame input at four seconds, the resulting search intervals and the measured turn at 7.60 seconds.](docs/integrity.png)

## Reproduce the study

Use Python 3.12 from the repository root. The [plan](examples/benchmark.json), [checkpoints](examples/benchmark_models.json) and [training archive](reference/memory-activities.zip) ship with the project. After installation the study runs offline on a CPU.

```bash
python -m pip install '.[benchmark]'
python -m zipfile -e reference/memory-activities.zip lab31-data
robodatakit benchmark-run examples/benchmark.json --all-seeds --output lab31-source
robodatakit benchmark-verify lab31-source --replay --reference reference/benchmark-full.json
robodatakit benchmark-audit lab31-source --corpus lab31-data --probes --output lab31
robodatakit benchmark-audit-verify lab31 --reference reference/integrity.json
```

Open `lab31/report.html`. Select **Inspect expired requests** to see the stationary robot. Then select **Inspect** beside `extended-test-1` and choose seed 28. Follow **Search requested**, **Search active** and **Turn observed**. Use **Same input** to compare the validation call with the test call. Each link preserves the selected observation history.

The first verification reruns the benchmark and compares its original scores with the [150-trial reference](reference/benchmark-full.json). The second checks the saved audit against the [integrity reference](reference/integrity.json). The two experiments answer different questions.

| Evidence | Construction | Role |
| --- | --- | --- |
| 150 benchmark episodes | 25 cases × 3 training seeds × 2 policies | Reproduce the original outcomes. Only the 16 test cases enter the paired test comparison. |
| 360 development probes | 4 distances × 2 sides × 3 seeds × 3 policies × 5 visibility conditions | Test whether two hidden futures produce distinguishable observations. |
| 1 timing control | One validation setup with a deliberately short deadline | Expose the difference between a request and motion. It stays outside both counts. |
| 1,529 labeled windows | 1,020 training examples and 509 validation examples | Check which inputs also occur in the archived activity corpus. |

For an existing run, `robodatakit benchmark-audit lab30 --output lab31-small` needs only the saved benchmark. Add `--compare other-run` to index another verified benchmark under its own dataset name. Add `--corpus lab31-data` to compare labeled examples. The fixed `--probes` experiment requires all partitions of the original three-seed plan. Each command writes to a new directory outside its inputs.

## Trace the evidence behind a decision

The [engine](robodatakit/bench_engine.py) updates the robot's observations 15 times per second. Once per second it asks the policy to choose `approach`, `wait` or `wander`. A busy inference worker can skip a decision slot. The [index](robodatakit/bench_overlap.py) starts a record only when the policy actually returns a proposal, including a proposal that later expires.

At frame $i$, the [policy window](robodatakit/memory_replay.py) starts at $\max(0,i-30)$ and includes $i$. A full window contains 31 observations spanning two seconds. Each observation contains a 48 × 48 color image, the tracking and measurement flags, range, bearing and a timestamp. The instruction remains fixed throughout the window. The tracker's internal identity labels, true target position and future outcome stay outside the comparison.

The [training reader](robodatakit/memory_cpu.py) creates an example at every labeled frame. The audit follows that sampling rule, resets the history at episode boundaries and uses the same four state values. The archive's fifth column, time since tracking, never enters the policy. The archive label remains available for inspection after matching.

These rules yield **1,806 benchmark calls** and **5,210 probe calls**. Of the benchmark calls, 264 belong to development, 369 to validation and 1,173 to test. Adding the labeled examples gives **8,545 indexed windows**. Several calls can share a window, so a count of calls answers a different question from a count of distinct inputs.

### Follow one row back to the camera

The [audit writer](robodatakit/bench_audit.py) gives every call an identifier derived from its dataset, trace key and frame. That identifier locates the call even if two supplied datasets contain the same trace. A separate window identifier lets the auditor recognize the same input in unrelated traces. Both use SHA-256, a deterministic digest of the recorded values.

Run the following examples from the directory containing `lab31`.

```python
from pathlib import Path

import pyarrow.parquet as pq

from robodatakit.bench_analysis import window_id
from robodatakit.bench_engine import unpack

root = Path("lab31")
calls = pq.read_table(root / "decisions.parquet").to_pylist()
call = next(
    r for r in calls
    if r["dataset"] == "reference" and r["episode"] == "extended-test-1"
    and r["arm"] == "baseline" and r["seed"] == 28 and r["frame"] == 60
)
path = root / "traces" / call["dataset"] / (call["trace_key"] + ".json.gz")
run = unpack(path.read_bytes(), call["trace_key"])
assert window_id(run, call["frame"]) == call["window"]
assert (call["start_frame"], call["length"]) == (30, 31)

for i in range(call["start_frame"], call["frame"] + 1):
    frame = run["frames"][i]
    origin = frame["held_from"]
    packets = run["frames"][i if origin is None else origin]["source"]
    for packet in packets.values():
        if packet is not None:
            assert packet["capture"] <= packet["available"] <= frame["tick"]
```

A camera running at 5 Hz can supply one measurement for several control ticks. The intervening frames link to the original observation through `held_from`. A dropped packet has no source. The [execution checker](robodatakit/bench_events.py) reconstructs packet arrivals and checks which captures were eligible at each tick. Reusing a held observation cannot manufacture a new measurement.

The trace key binds the scene, timing, controller, model and seed to a simulation job. `episodes.json` adds the normalized path, recording fingerprint, transformation digest, simulator revision and trace checksum. `sources.json` retains the resolved plans and review batches. The policy digest identifies the underlying checkpoint. A probe that wraps it with a waiting rule also records the wrapper in its transformation digest.

A call's `review` field links it to a development review event and its source traces. A review link establishes that a decision entered the queue. Establishing which label a training run consumed also requires that run's [review and selection records](robodatakit/bench_fit.py). A validation match alone provides no such evidence.

## Find repeated observation histories

A test path can be physically distinct and still yield familiar inputs. A screen can hide the displacement that distinguishes two paths. The audit therefore compares the actual inputs after rendering, tracking and packet delivery.

The [matcher](robodatakit/bench_overlap.py) first verifies the image bytes against their recorded digests. It then compares only different dataset or partition pairs. Every match requires the same instruction. Three disjoint categories preserve how much information the inputs share.

| Match | Required evidence | Interpretation |
| --- | --- | --- |
| Exact | The ordered image digests, states and absolute episode times agree under the original [window identifier](robodatakit/bench_analysis.py). | The full available history repeats, including its position in the episode. |
| Relative | Images and states agree. Time offsets from the first sample agree to the nearest nanosecond. Absolute identifiers differ. | The same sequence occurs at a different time. |
| Near | Relative timing and binary flags agree. Every frame passes the image and state tolerances. The histories differ under the relative comparison. | Inspect these similar histories before assigning a shared cause. |

For a near match, the largest range difference may reach 0.02 m and the largest bearing difference may reach 0.01 radians. In every aligned image pair, the mean absolute difference across all color samples may reach one intensity level on the 0–255 scale. A single frame outside any bound rejects the pair. A static image with both flags clear throughout the window carries a `low_information` flag. The audit keeps these matches visible.

To reduce work, the matcher partitions histories by instruction, relative times and flag sequences, then orders each partition by peak range. A difference between peaks greater than the range tolerance rules out a match. The absolute difference of two image sums also gives a lower bound on the sum of absolute pixel differences. Both checks discard impossible candidates before the full comparison.

The [development tests](tests/test_bench_overlap.py) perturb one frame in each of three histories. All nine changes just inside the image, range and bearing bounds pass. All nine larger changes fail. These controlled examples establish the behavior of the thresholds. Estimating detection accuracy on a new camera would require labeled pairs from that camera.

### Read the cross-dataset comparison

The 1,173 test calls contain **291 distinct absolute histories**. Six histories account for 21 calls that match development. Another 28 account for 96 calls that match benchmark validation. A history can occur in several partitions.

| Source compared with the benchmark test set | Exact | Relative | Near |
| --- | ---: | ---: | ---: |
| Activity corpus, training | 1 | 1 | 23 |
| Activity corpus, validation | 0 | 1 | 9 |
| Benchmark development | 6 | 5 | 3 |
| Benchmark validation | 28 | 7 | 38 |
| Development probes | 46 | 17 | 54 |

Each cell counts rows in `matches.parquet`. An exact row connects two absolute histories. Relative and near rows group calls by relative history and retain one concrete pair of absolute identifiers for inspection. `pairs` counts the represented call pairs. For a relative match, the calculation subtracts pairs already counted as exact. Across **all** partition pairs the file contains 270 exact, 35 relative and 227 near rows.

The one exact training match is the first frame of `3.1-recover` and `lateral-test`. Both start with the same visible target and an approach decision. This history has length one. A different pair of development cases, `side-step` and `side-mask`, shares six calls before a sensor outage changes the inputs. Both examples illustrate why identical inputs need context.

```python
examples = pq.read_table(root / "examples.parquet").to_pylist()
training = {
    (r["instruction"], r["window"]): r
    for r in examples if r["split"] == "train"
}
hits = [
    (r["episode"], r["frame"], training[key]["episode"], r["length"])
    for r in calls if r["dataset"] == "reference" and r["split"] == "test"
    if (key := (r["instruction"], r["window"])) in training
]
assert len(hits) == 6
assert set(hits) == {("lateral-test", 0, "3.1-recover", 1)}
```

### Locate the two decisions behind the gain

A narrower question connects the overlap analysis to performance. For each failed baseline episode, take the first untracked search request. Match test requests against the same event in development and validation. All three seeds reproduce each of the following two matches at frame 60.

| Test case | Earlier case | Source | Window digest prefix |
| --- | --- | --- | --- |
| `extended-test-1` | `extended-1` | Validation | `c39184961c` |
| `extended-test-3` | `screen-1` | Development review | `0ad7b22f49` |

Both matches span frames 30 through 60. The first frame of the window coincides with the start of the occlusion. Inspecting only the paths or only the training archive would miss this evidence. The [original comparison](BENCHMARK.md) checked the development review queue. The broader audit also checks validation, where the candidate was selected.

## Follow the command into motion

An observation match tells us what the policy saw. We can now ask what the robot did. The [event reader](robodatakit/bench_events.py) reconstructs the inference schedule independently of the saved status fields. All timing arithmetic uses integer ticks.

For a call starting at tick $t$, let $I$ be inference time, $C$ command latency and $P$ the control period. The first eligible delivery is

$$
d = P \left\lceil \frac{t+I+C}{P} \right\rceil .
$$

If $d-t$ exceeds the deadline, the request expires. A valid command due beyond the recorded horizon remains pending. A new call cannot begin while inference is busy. The controller keeps the last delivered activity until another command takes effect.

The audit checks each frame's action and the call that issued it. It reconstructs the controller output from the recorded observation, then integrates the checked command on the 50 Hz motion clock and compares the resulting pose with the trace. At a delayed call, `action` and `control` describe what is active **at request time**. `applied_frame` and `applied_control` locate delivery. The two headings `applied_yaw_rad` and `next_yaw_rad` expose the first measurable response.

Three episode metrics capture progressively stronger evidence.

| Field in `episodes.json` | First qualifying event |
| --- | --- |
| `requested_frame` | The policy proposes `wander` without a track. This preserves the original `first_search`. |
| `applied_frame` | The robot has no track and `wander` is active. A previously delivered command can still be active when the track disappears. |
| `swept_frame` | During one continuous untracked search, the absolute change in unwrapped heading from its start reaches 0.05 radians, about 2.9 degrees. |

For a permanent departure, counting starts at two seconds. Each search interval ends when the person is tracked again, the activity changes or the trace ends. A renewed command can prolong a search. Reacquisition resets its heading reference. The command at frame $i$ can first affect the pose at $i+1$. The last observed pose bounds the measurement. Missing events remain null.

```python
from robodatakit.bench_events import analyze, searches

metrics, events = analyze(run)
assert (metrics["requested_frame"], metrics["applied_frame"]) == (60, 60)
assert metrics["swept_frame"] == 114
first, resumed, later = searches(run)
assert abs(first["sweep_rad"] - 0.036) < 1e-9
assert first["swept_frame"] is None
assert (resumed["frame"], resumed["search_start"]) == (60, 70)
assert resumed["swept_frame"] is None
assert (later["search_start"], later["swept_frame"]) == (105, 114)
```

At four seconds the first search turns the robot by only 0.036 radians before tracking resumes. The robot loses the track again at frame 70. The same command still applies and produces a second short search. A new command at seven seconds starts a third search, which reaches the threshold at 7.60 seconds. Assigning the later turn to the earlier command would exaggerate the delay. `search_events.parquet` records all three intervals, including the call active at each onset.

The expiry control exercises the other extreme. Eight calls expire and seven opportunities pass while the worker is busy. All 225 observations retain `wait`. A [second control](tests/test_bench_events.py) delivers a search to a robot with zero turn speed. It records an active search with zero displacement. Together these controls distinguish a missing delivery from a controller that cannot turn.

### Measure the cost of a mistake

The original arrival criterion still requires six fresh readings on one track, with the intended person between 1.00 and 1.20 m away at every confirmation. The audit also reports arrivals with no wrong approach, exposure to the distractor and the minimum true target distance.

| Test measurement | Baseline | Candidate |
| --- | ---: | ---: |
| Verified arrivals without a wrong approach | 15/36 | 21/36 |
| Search requests after departure | 12/12 | 4/12 |
| Active searches after departure | 12/12 | 4/12 |
| Measured turns by six seconds after episode start | 12/12 | 4/12 |
| Wrong approach ticks | 222 | 222 |
| Episodes with a wrong approach | 3/48 | 3/48 |
| Distinct wrong approach intervals | 3 | 3 |
| Observed time approaching the distractor | 14.6 s | 14.6 s |
| Closest approach to the intended person | 0.210 m | 0.210 m |
| Timely recoveries with a full three-second horizon | 18/33 | 18/27 |

Every wrong approach occurs in `nearest-test`. Each of its three seeds has 74 affected samples through the terminal frame. Only 73 intervals have two observed endpoints, giving $3 \times 73/15 = 14.6$ seconds. The minimum target distance comes from a different case, `walking-test`. Keeping both measurements prevents a successful final stop from obscuring a close pass.

A loss begins when a correct match disappears or becomes incorrect. The original recovery count includes every loss. The second denominator includes only losses with at least three seconds of follow-up, even if a return happens sooner. A return exactly at three seconds is timely. The report separately counts late returns, unresolved losses and the unresolved subset whose follow-up ends early. These last events are **right-censored** because the observation ends before the deadline. Neither policy has censored losses in the original test set. The candidate recovers the same 18 times and loses the target six fewer times.

## Estimate the effect across scene groups

The 36 approach pairs include several versions of the same scene. A new training seed changes the model. A new steering controller changes its response. Neither creates another independent path.

The [grouping code](robodatakit/bench_statistics.py) first pairs policies by test case and seed. It joins sessions that share a normalized path or gait recording, including indirect links through other cases. It fixes these groups before separating arrival trials from departures. A second comparison joins entire scene families to reveal how much the conclusion depends on the choice of unit.

For each group $g$, subtract the baseline arrival fraction from the candidate fraction. Average these differences with equal weight across the $G$ groups.

$$
\Delta_g = \frac{1}{n_g}\sum_{i \in g}
  (y_{i,\mathrm{candidate}}-y_{i,\mathrm{baseline}}),
\qquad
\Delta = \frac{1}{G}\sum_{g=1}^{G}\Delta_g .
$$

Here $y$ is one for a verified arrival and zero otherwise. $n_g$ counts matched pairs in the group. Each group contributes equally, regardless of its number of variants.

| Unit | Units observed | Change in arrival rate |
| --- | ---: | ---: |
| Case and seed pair | 36 | +16.67 percentage points |
| Linked session group | 7 | +14.29 percentage points |
| Scene family, crossing or single person | 2 | +12.50 percentage points |

Two groups improve by 50 percentage points each. Five tie. Omitting one group at a time gives estimates from +8.33 to +16.67 percentage points. For departures, the candidate completes fewer measured searches in all four groups. The mean change is **−66.67 percentage points**.

The two-sided sign test discards ties. Under independent, equally likely directions of change, two gains in two informative groups give $p=0.50$. Four declines in four departure groups give $p=0.125$. The shared simulator makes independence an assumption. The two-family analysis exposes how little independent variation is available.

For eight or more groups, the implementation also draws 10,000 bootstrap samples with seed 31. Each draw samples whole groups with replacement, preserving both policies, all seeds and all variants within each group. The 2.5th and 97.5th percentiles give a descriptive interval. We use eight groups as a reporting convention. The current seven-group estimate has a null interval. The [statistical tests](tests/test_bench_statistics.py) cover unequal group sizes, linked sessions, missing pairs and reproducible resampling.

### Check how much the two repeated histories matter

Remove whole sessions in a separate calculation. Keep every seed and variant of a session together. The original test result remains the first row.

| Sessions excluded | Baseline arrivals | Candidate arrivals | Baseline measured searches | Candidate measured searches |
| --- | ---: | ---: | ---: | ---: |
| None | 15/36 | 21/36 | 12/12 | 4/12 |
| `person-3`, the published development match | 15/30 | 18/30 | 9/9 | 4/9 |
| `person-3` and `person-1`, including validation | 12/24 | 12/24 | 6/6 | 4/6 |

The last comparison is **post hoc**. It removes the two sessions that contain all six gains and changes the mix of tasks. It describes the concentration of the result. It cannot establish memorization, identify a training leak or predict the effect on fresh scenes.

## Test what the policy could know

The [development probes](robodatakit/bench_probe.py) separate the movement of a person from the visibility of a screen. At two seconds the target either continues behind the screen or leaves permanently. The screen clears at 4.4 or 6.4 seconds in both worlds. An additional departure condition clears it at 2.8 seconds.

Each trial receives a fresh sensor rig and a reset policy. **History** uses the original checkpoint. **Corrected** uses the retrained checkpoint. **Wait once** wraps History with one Boolean value. Seeing a tracked person enables a single substitution of `wait` for the next untracked `wander` proposal. Only a later sighting enables another substitution. Every policy then receives the camera views produced by its own motion.

For each distance, side, seed and policy, compare the ordered public observations up to but excluding the first clear frame. All **144 matched pairs** share the same visible prefix and the same four-second proposal. Comparing the early and later departure screens changes the four-second input in **72 of 72** comparisons. The screen itself can therefore reveal information about a condition.

| Condition | Endpoint | History | Wait once | Corrected |
| --- | --- | ---: | ---: | ---: |
| Return at 4.4 s | Verified arrival | 18/24 | 24/24 | 24/24 |
| Return at 6.4 s | Verified arrival | 12/24 | 12/24 | 23/24 |
| Departure, clear at 2.8 s | Active search by 5 s | 24/24 | 24/24 | 8/24 |
| Departure, clear at 4.4 s | Active search by 5 s | 24/24 | 24/24 | 8/24 |
| Departure, clear at 6.4 s | Active search by 5 s | 24/24 | 24/24 | 9/24 |

The five-second endpoint preserves the pilot's original definition. For the longer return, Wait once succeeds in 12 of 12 trials on one side and 0 of 12 on the other. Each cell contains only four starting distances, mirrored and repeated across three seeds.

Does the robot see the returning person as soon as the screen clears? [Paired scenes and observability](OBSERVABILITY.md) revisits these traces. In 15 of the 72 pairs where the screen clears at 6.4 seconds, the observations remain identical through the last shared frame. A new experiment varies the direction of the first search turn independently of the person's starting side to investigate which movements reveal the difference.

## Inspect and verify the saved evidence

The report directory contains everything needed to revisit the decisions offline. Keep the original activity archive if you want to rebuild the labeled windows from pixels.

| Artifact | How to use it |
| --- | --- |
| `sources.json` and `episodes.json` | Join the resolved plan, model, review batch, source path, recording and score to each episode. |
| `traces/<dataset>/<key>.json.gz` | Recover the exact job, image bytes, packet times, actions, controller outputs and poses. |
| `decisions.parquet` and `examples.parquet` | Compare actual calls and labeled windows. Use `dataset`, `split`, `instruction` and `window` to locate exact matches. |
| `matches.parquet` and `overlap.json` | Inspect match witnesses, multiplicities and the first-search comparison. Use `relative` for the grouped histories. |
| `search_events.parquet` | Join on `decision` and distinguish multiple intervals by `search_start`. |
| `probes.json` and `expiry.json.gz` | Inspect the optional development records and the separate delay control. |
| `summary.json`, `report.html` and `receipt.json` | Compare portable results, navigate the offline replay and verify the files in the bundle. |

The audit retains `robodatakit.benchmark.score/1` and writes the execution metrics under `robodatakit.benchmark.score/2`. The new score key binds the trace checksum, job, recovery deadline and turn threshold. Changing the analysis leaves the original benchmark store untouched.

`benchmark-audit-verify` checks the file receipt, reconstructs source indexes, recalculates the execution events and simulation matches, and recomputes the grouped results. The external `--reference` also pins the portable results and the digests of the labeled examples, matches and pilot records. The [integration tests](tests/test_bench_audit.py) modify a decision and update its file checksum. Verification still detects the disagreement with the stored trace.

The private simulation helper used by the probes changes the simulator revision. Existing v3.0 directories remain readable with `benchmark-verify` and `benchmark-audit`. An exact `--replay` of an archived run requires its original simulator and dependency versions. A fresh run can compare directly with the unchanged v3.0 scorecard.

[Mobile benchmark](BENCHMARK.md) · [Paired scenes](OBSERVABILITY.md) · [Command reference](docs/README.md) · [Reference experiments](reference/README.md) · [Guide](GUIDE.md)
