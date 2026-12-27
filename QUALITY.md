# RoboDataKit v0.6 · Assessing a demonstration across seven dimensions

In one synthetic demonstration, both cameras supply a numbered image for every one of 20 observations. The episode scores 94.51 out of 100. Why does the report still recommend review?

Each camera records ten images per second, 100 milliseconds apart. The side camera's images appear 40 milliseconds late. That difference falls within the half-frame matching tolerance but exceeds the 37.5 ms review threshold. **Every image matches, yet the timing still warrants investigation.**

After [cleaning and export](CLEAN.md), three complementary results describe the remaining risks. The **quality score** summarizes measured risks. **Evidence coverage** indicates how much of the scoring weight has supporting data. **Screening status** identifies issues that require attention. All three can be traced to the underlying counts.

## 1. Which demonstrations pass screening?

Run the example from the repository root with Python 3.11 or 3.12 and fresh output paths. Once installed, the example runs entirely offline.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[score]"
python examples/make_quality_demo.py exercise
robodatakit score exercise/raw --profile examples/quality_demo.json --review exercise/simulated-review.json --json lab.json --html lab.html
```

The generator creates ten demonstrations of 20 frames each, with synthetic test cards in both views. EP denotes an episode and F a frame. Both counts start at zero. EP 1 contains an invalid joint reading (`NaN`), so the command writes `lab.json` and `lab.html` and returns `1`. It returns `0` when no episode is blocked and `2` for invalid arguments, incompatible reviews or report failures.

Open `lab.html`, select EP 5 and inspect side-camera skew under synchronization. Then select EP 9 and set the human review weight to zero in the interactive calculation. The score increases from 85 to 100. The confirmed anomaly stays in the review queue. The browser leaves the source data and original report unchanged.

The following table uses the presentation timestamp (PTS) to locate a video frame in time. Jerk is the rate of change of acceleration. A count of 2/19 means that two of 19 valid windows exceed the limit.

| Episode | Controlled change | Expected result |
|---|---|---|
| EP 0 | Smooth movement, no review | Automatic score 100, coverage 85%, passed |
| EP 1 | Invalid position at F7 | Integrity 25, overall score 80.63, blocked |
| EP 2 | Position spike of +0.6 at F10 | Speed 2/19, acceleration 3/18, jerk 4/17, motion score 0 |
| EP 3 | Command spike of +1 at F10 | Jumps 2/19, action score 0, no speed violation |
| EP 4 | Black side view at F5–12 | 8 extreme exposures, 8 low-sharpness images and 7 frozen transitions, video score 0 |
| EP 5 | Side-camera PTS delayed by 40 ms | 20/20 matches, skew at 80% of half a frame, synchronization score ≈68.89 |
| EP 6 | Position fixed from F3 onward | Stationary for 1.6 of 1.9 s, redundancy score 30 |
| EP 7 and 8 | Identical task, time, position and command sequences | Each bears half the duplicate risk, scores 85 for redundancy and requires review |
| EP 9 | Simulated confirmation of F8–9 | 2/20 confirmed frames, review score 0, automatic score 100, overall score 85 |

The dataset scores 90.13, yet only one episode passes. One is blocked and eight require review. To explain this gap, start with the contribution of a single violation.

## 2. From a threshold violation to a dataset score

### Separate physical limits from scoring thresholds

In the SO-101 example in Section 5, a change in gripper command greater than 7.2 in magnitude triggers a warning. This limit uses the original command units. Across all enabled axes, four of 265 valid windows exceed a limit, giving a dimensionless risk $r=4/265$. By default, a 10% violation rate exhausts this metric's score.

Each metric has a full-score threshold $g$ and a zero-score threshold $b$, where $0\le g<b$. Lower risk earns a higher score.

```python
def risk_score(r, g, b):
    if r is None:
        return None
    if not 0 <= g < b:
        raise ValueError("invalid anchors")
    return 100 * (1 - min(1, max(0, (r - g) / (b - g))))
```

The score is 100 for $r\le g$, zero for $r\ge b$ and linear between the two. Setting $g=0$ and $b=0.1$ gives action continuity of $100(1-4/26.5)\approx84.91$. Fixed thresholds keep the mapping stable as new samples arrive. Compare raw rates and peaks to distinguish cases that all score zero.

### Combine metrics within dimensions, then combine dimensions

Each contribution has nominal weight $w$, evidence coverage $c$ and score $s$. Its effective weight is $wc$.

```python
from robodatakit.quality_score import combine

# The first metric has weight 30 and scores zero. The next two have no coverage and half coverage.
score, coverage = combine([(30, 1, 0), (50, 0, None), (20, .5, 100)])
assert score == 25 and coverage == .4
```

The effective weights are 30, 0 and 10. A measured zero retains its full weight of 30. A missing observation contributes no weight. The last metric contributes $10\times100$, giving a score of 25 and coverage of 40%.

$$
S=\frac{\sum_i w_i c_i s_i}{\sum_i w_i c_i},\qquad C=\frac{\sum_i w_i c_i}{\sum_i w_i}.
$$

Apply these formulas first to metrics within each dimension and then to the resulting scores and coverage across dimensions. When the effective weights sum to zero, the score is unavailable and the interface displays a dash. The report stores `coverage` as a fraction and the browser displays it as a percentage.

The six automatic dimensions yield `auto_score` and `auto_coverage`. Adding human review gives the overall score and coverage. Its default weight is 15%, so EP 0 can earn 100 from complete automatic evidence and still have only 85% overall coverage.

### Pool episodes by frame count and evidence

For episode $e$, let $N_e$ be the declared frame count, $C_e$ its coverage and $S_e$ its score. The nominal episode weight is its frame count.

$$
S_{\mathrm{data}}=\frac{\sum_e N_e C_e S_e}{\sum_e N_e C_e},\qquad C_{\mathrm{data}}=\frac{\sum_e N_e C_e}{\sum_e N_e}.
$$

Pooling each dimension across episodes before applying dimension weights gives the same result. The unit tests verify both orders.

Consider 100 frames scoring 90 at full coverage and 300 frames scoring 60 at half coverage. The effective counts are 100 and 150. The score is (100×90 + 150×60)/250 = 72 and coverage is 62.5%. Each episode's score is bounded before pooling, so scoring a single pooled violation rate can produce a different answer.

Blocked episodes remain visible. `summary.counts` reports the three screening counts separately. If the training sampler gives each task or episode equal probability, recompute the summary using those weights to estimate the quality of examples the model actually sees.

## 3. Default scoring parameters

The profile expresses risk rates as fractions. A value of 0.1 denotes 10%. To compare cameras at different frame rates, the synchronization metric divides the 95th percentile (P95) of absolute time error by half the camera frame period.

| Dimension | Weight | Risk metrics | Internal weights | Risk at full and zero credit |
|---|---:|---|---|---|
| Data integrity | 20 | Invalid slots, irregular intervals | 75, 25 | 0–5%, 0–10% |
| Motion smoothness | 15 | Excess speed, acceleration, jerk | 20, 35, 45 | 0–10% each |
| Action continuity | 10 | Single-step command jumps | 100 | 0–10% |
| Video quality | 15 | Extreme exposure, low sharpness, suspected freezes | 35, 35, 30 | 0–10%, 1–25%, 2–30% |
| Synchronization | 15 | Unmatched frames, normalized P95 | 60, 40 | 0–5%, 0.10–1.00 half-frame periods |
| Redundancy | 10 | Stationary time, duplicate share | 70, 30 | 15–65%, 0–100% |
| Human review | 15 | Fraction of frames covered by confirmed anomalies | 100 | 0–10% |

`profile.weights` and `profile.anchors` control dimension weights and scoring thresholds. [`SPECS`](robodatakit/quality_score.py) defines within-dimension weights. The version constant, metric definitions and resolved configuration determine `profile_id`. Record the dataset revision and review snapshots alongside the profile for comparisons across batches.

## 4. Measure each dimension

### Data integrity

Every rate requires a denominator. Start by establishing the expected frame count for an episode. In [LeRobot v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3) multiple episodes can share a file. The [data reader](robodatakit/quality_data.py) uses `manifest`, `read_shards` and `inspect_rows` to determine boundaries, read shards and check numbering, lengths and global ranges.

Allocate $N$ slots for the declared frames. Check frame numbers, global indices, time, task bounds, vector dimensions and finite values. Missing or duplicated slots are invalid. A slot with both a bad index and a NaN counts once. Let $B$ denote invalid slots and $E$ extra or out-of-range rows. The risk is $(B+E)/(N+E)$, accounting for both ambiguity and surplus records.

Adjacent usable timestamps follow the [basic audit](AUDIT.md) tolerance of 20% of a nominal period plus one microsecond. The number of comparable pairs divided by $N-1$ gives interval coverage. Repeated, decreasing or invalid timestamps invalidate affected slots. An invalid position can still have a usable timestamp for camera checks.

A valid global manifest establishes episode boundaries. Local failures, such as a corrupt row or missing shard, block the affected episodes while the remaining checks continue.

### Motion smoothness

The [motion scorer](robodatakit/quality_motion.py) reuses the [trajectory detector](TRAJECTORY.md). Let $q_i$ and $t_i$ denote position and actual sample time. The following expressions allow unequal intervals.

```python
v_i = (q[i] - q[i-1]) / (t[i] - t[i-1])
a_prev = 2 * (v_i - v_prev) / (t[i] - t[i-2])
jerk = 3 * (a_prev - a_prevprev) / (t[i] - t[i-3])
```

`a_prev` belongs at frame $i-1$. Jerk uses four consecutive samples and equals six times the third divided difference. At constant spacing this reduces to the third position difference divided by $\Delta t^3$. A test using irregular samples of $q(t)=t^3$ recovers 6. Higher derivatives amplify sensor noise, so thresholds depend on units, sampling rate and sensor characteristics.

For $N$ frames, the maximum window counts are $N-1$, $N-2$ and $N-3$. Invalid positions, excessive time deviations and episode boundaries break continuity. Any enabled axis over the limit marks the window once, even if several axes exceed it. Divide violations by valid windows for risk and valid windows by possible windows for coverage. A missing threshold or no valid windows leaves a metric unscored. A per-axis `null` disables that axis.

### Action continuity

Commands $u$ can have different units from positions $q$. Compare each absolute step $\lvert u_i-u_{i-1}\rvert$ with `max_action_step`. At most $N-1$ windows contribute. In EP 3, one command pulse creates two jumps, entering and leaving the pulse, while measured position remains smooth.

Binary gripper switches, control mode changes and angle wraparound can all produce legitimate jumps. Disable discrete axes with `null`, unwrap periodic angles upstream or calibrate separate limits for each control mode.

### Video quality

Smooth motion cannot reveal the eight black side-camera frames in EP 4. The [video scorer](robodatakit/quality_video.py) preserves aspect ratio while resizing matched images to grayscale at a default width of 160 pixels. Floating-point conversion prevents overflow during differencing. A single decoding pass measures three risks.

**Extreme exposure.** Flag an image when at least 95% of its pixels have intensity at most 8 or at least 247. Divide flagged images by matched images. Very high-contrast patterns can also meet this condition.

**Low sharpness.** A four-neighbor [Laplacian](https://docs.opencv.org/4.x/d5/db5/tutorial_laplace_operator.html) measures spatial variation on interior pixels. Variance below 12 indicates low sharpness.

```python
y = gray.astype("float32")
lap = (y[1:-1, :-2] + y[1:-1, 2:] + y[:-2, 1:-1]
       + y[2:, 1:-1] - 4*y[1:-1, 1:-1])
sharpness = lap.var(dtype="float64")
```

**Suspected freezes.** Count transitions with mean absolute grayscale difference at most 0.3 when this persists for at least 0.5 seconds. Eight identical images yield seven transitions. A missing image or PTS gap exceeding 1.5 times the slower sampling period plus one microsecond breaks the sequence. Short isolated runs cannot establish the absence of freezing.

Each metric uses the highest measured camera risk. Exposure and sharpness coverage divide total matched frames by expected frames across cameras. Freeze coverage counts transitions in sufficiently long runs against all possible transitions.

The same eight black frames in EP 4 trigger both exposure and sharpness checks. Low-texture scenes and genuine pauses can produce similar readings. Compare the other camera and joint motion during review.

### Synchronization

[PyAV's time base](https://pyav.org/docs/stable/api/time.html) converts video timestamps to seconds. Each camera supplies its own episode offset within its source shard.

```python
target = camera_start + row_timestamp
observed = float(frame.pts * frame.time_base - stream_origin)
error_ms = abs(observed - target) * 1000
```

Within the half-open clip, select the nearest unused candidate in time order, preferring the earlier frame on ties. The default tolerance is half a camera period plus one microsecond. Unmatched observations contribute to the missing rate. Treat errors of at most one microsecond as zero and include those zeros in P95. For each camera, divide P95 by `500 / fps_camera` milliseconds. Take the worst unmatched rate and worst normalized skew independently.

In EP 5, both cameras match every observation and earn 100 on the first metric. The side camera's normalized skew is $40/50=0.8$, worth $100(1-0.8)/(1-0.1)=22.22$. Combining the metrics at weights 60 and 40 yields 68.89. The other five automatic dimensions each score 100, with no human review.

$$
\frac{70\times100+15\times68.89}{85}\approx94.51.
$$

The normalized skew of 0.8 exceeds the review threshold of 0.75, equivalent to $50\times0.75=37.5$ milliseconds. This explains both the high score and the review decision.

A missing camera file yields a 100% unmatched rate for that camera and blocks the episode. Only matched frames supply skew evidence. If the dataset declares no cameras, video and synchronization remain unmeasured. Testing actual exposure time against motor sampling requires a shared hardware clock, a trigger or an independently observable event.

### Redundancy

A pause must satisfy the enabled joints' speed and range limits for at least `idle_seconds`. Divide stationary duration by the duration of valid continuous runs long enough to evaluate. Fractions up to 15% earn full credit and 65% or more earns zero. Measure normal grasps, waits and post-task pauses separately when setting limits.

Exact duplication uses structurally valid episodes without interval faults in the selected cohort. A fingerprint covers the ordered values of `task_index`, `timestamp`, `observation.state` and `action`, ignoring global and episode indices. Each of $m$ identical episodes receives duplicate risk $(m-1)/m$. Two copies therefore share the risk equally at 50% each. One comparable episode supplies no evidence for duplication.

Changing `--episode` can change the reference cohort and the result. Keep the cohort fixed when comparing profiles. [The selection chapter](CURATION.md) handles similar demonstrations performed at different speeds using progress alignment and distance thresholds.

### Human review

[`read_reviews` and `verify_snapshot`](robodatakit/clean_review.py) reconstruct the detection run, camera timestamps, events and joint information from the source. A different run or missing candidate stops scoring. Reviewer notes stay in the snapshot.

For $M$ events, let $D$ count confirmed and dismissed decisions. Merge confirmed intervals on the original frame grid. Divide the number of distinct confirmed frames by $N$ for risk and use $D/M$ for decision coverage. No snapshot, no events or no decisions leaves this dimension empty. Confirmed, pending and uncertain events all trigger review.

Decision coverage describes only listed candidates. Estimating missed detections requires sampling unflagged frames. Automatic and human evidence can refer to the same fault, so consider overlap when choosing weights.

## 5. Reproduce the SO-101 score for episode 1

The [public SO-101 recording](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/tree/f641879e22172be7e8161d5e6c1503c2d2feb657) contains 50 episodes and 11,939 frames at 30 Hz. Only episode 1 has a simulated review. The example uses rounded per-axis 99.5th percentiles of absolute jerk from this batch as illustrative limits. Use an independent calibration set for evaluation.

```bash
sh examples/fetch_so101.sh so101-full --video
robodatakit score so101-full --profile examples/quality_so101.json --review reference/so101-simulated-review.json --json so101.json --html so101.html --note "Only episode 1 has a simulated review. Thresholds are illustrative."
```

Skip the download if the full pinned dataset is available. Score the entire cohort before selecting EP 1 to retain duplicate evidence.

| Dimension | Evidence for EP 1 | Score |
|---|---|---:|
| Integrity | 266 slots and 265 intervals without errors | 100.00 |
| Smoothness | Speed 4/265, acceleration 4/264, jerk 7/263 | 79.70 |
| Action | 4/265 at F42, F122, F196 and F201 | 84.91 |
| Video | No flagged images or freezes in either camera | 100.00 |
| Synchronization | Both cameras match 266/266, P95 ≈0 ms | 100.00 |
| Redundancy | Stationary for approximately 1.567 of 8.833 s, no exact duplicate | 96.17 |
| Review | 14/14 simulated decisions, three confirmations at F125 and F126 | 92.48 |

The three motion scores are 84.9057, 84.8485 and 73.3840. Weights of 20%, 35% and 45% yield 79.7009. The union of confirmed frames is `[125, 127)`, or 0.75188% of the episode, giving 92.4812. Cleaning with `--pad 1` removes four frames. Scoring uses the original two confirmed frames.

Full precision gives an automatic score of 94.1914, an overall score of 93.9349 and 100% coverage. The confirmed events still require review.

Across the dataset, the automatic score is 89.36, the overall score 89.37 and coverage 85.33%. The reviewed episode represents only $266/11939\approx2.23\%$ of the frames. Twenty-two episodes pass, 28 require review and none are blocked.

Action continuity has the lowest dimension score at 57.86. Motion smoothness scores 70.26 but carries weight 15 against action's 10. Smoothness therefore costs 5.23 points overall and continuity costs 4.94. The largest raw risk and the largest contribution to the total can lead to different priorities.

## 6. Interpret screening status

Screening takes precedence over the score. The following default rules are configurable through `profile.gates`.

| Status | Conditions |
|---|---|
| Blocked (`blocked`) | Numeric shard fault, invalid or extra rows, unreadable required video, or more than 2% unmatched in any camera |
| Review (`review`) | Irregular intervals, some unmatched images, P95 above 0.75 half-frame periods, exact duplicates, confirmed or unresolved events, score below 80, coverage below 80%, enabled dimension below 60 or enabled metric scoring zero |
| Passed (`ok`) | None of the above. Human review may be absent |

The scorer reads the source without modifying it. Investigate shards and capture logs for blocked episodes. Open flagged frames in the [review interface](REVIEW.md) and generate a [cleaning plan](CLEAN.md). After trimming, frame and episode identifiers may change. Save new reviews against the new data.

## 7. Configure and test a scoring run

```python
import json
from pathlib import Path
from robodatakit import score_dataset, write_report

profile = json.loads(Path("examples/quality_demo.json").read_text())
r = score_dataset("exercise/raw", profile,
                  reviews=["exercise/simulated-review.json"],
                  title="Seven dimensions of data quality", note="Synthetic data and simulated reviews")
write_report(r, "exercise/raw", json_path="scores.json", html_path="scores.html")

for ep in r["episodes"]:
    if ep["status"] != "ok":
        print(ep["episode"], ep["score"], ep["reasons"])
print(r["episodes"][5]["evidence"]["cameras"])
```

Establish sensor units, image width, joint types and task requirements before changing weights. To emphasize action continuity, apply the following changes before calling `score_dataset` and write a fresh report.

```python
profile["weights"].update(action=20, video=10)
profile["anchors"]["action"] = [0.005, 0.08]
profile["gates"]["min_dimension"] = 65
```

The scorer normalizes weights automatically. On the same labeled episodes, compare false alarms, missed detections, precision among the first K review candidates and changes in queue membership. The interactive browser calculation affects the selected episode's score and coverage only. It preserves the official screening decision.

Use `--review-camera`, `--review-tolerance`, `--review-max-skew-ms` or `--review-config` to reconstruct review conditions. `--review-config` reads the v0.4 detector settings. `--profile` reads the scoring configuration, which can include `max_jerk`. Supply at most one `--review` per episode and omit it when no snapshot exists. Every supplied snapshot must belong to the cohort selected with `--episode`.

| Source | What to inspect |
|---|---|
| [`quality_score.py`](robodatakit/quality_score.py) | Missing evidence and length weighting in `risk_score`, `combine`, `dimension` and `summarize` |
| [`quality_data.py`](robodatakit/quality_data.py) | Misaligned frame numbers and corrupt values |
| [`quality_motion.py`](robodatakit/quality_motion.py) | Detector reuse and irregularly sampled jerk |
| [`quality_video.py`](robodatakit/quality_video.py) | PTS matching, image metrics and skew |
| [`quality.py`](robodatakit/quality.py) | Review verification, screening gates and report generation |
| [`score.html`](robodatakit/score.html) | Offline filtering, sorting, evidence inspection and weight changes |
| [`make_quality_demo.py`](examples/make_quality_demo.py) | End-to-end examples with known results |

Run the unit and integration tests below. Browser checks are optional.

```bash
python -m pip install ".[clean,score]"
python -m unittest discover -s tests -v
python -m pip install playwright
python -m playwright install chromium
python -m tests.browser_score lab.html
```

## 8. Calibrate for a training project

1. Group data by robot, task, sample rate and control mode. Check the units and distinguish rotating joints, grippers and discrete switches.
2. Collect routine, difficult but valid, and damaged episodes from an independent calibration set. Use known physical and recording constraints first. Percentiles suggest limits but cannot establish fault labels.
3. Define the faults reviewers should find, then select scoring thresholds. Include valid contact, waiting and low-texture scenes as counterexamples. Sample high-scoring episodes to estimate missed detections.
4. Freeze the profile and software revision. Measure review precision on a holdout. Match data volume, task distribution, seeds, model, training budget and evaluation environment across training comparisons.
5. Track each original demonstration through cleaning. Record retained duration, cut points, available training windows and task success. Trimming resets differences and changes the duplicate reference cohort, both of which can affect scores.

## 9. From individual quality to dataset coverage

The scorer reads local LeRobot v3.0 tables by shard, decodes silent color video frame by frame and retains episode statistics and a small sample of anomalies. Memory demand for a large shard depends on the selected row count.

Even if every demonstration passes, the robot may have practiced only one approach to the object. [The next chapter](DISTRIBUTION.md) uses the same 50 SO-101 demonstrations to measure variation within a task, then introduces a calibrated synthetic arm to measure workspace coverage.

---

[Return to the RoboDataKit guide](GUIDE.md)
