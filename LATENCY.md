# RoboDataKit v2.4 · When does a measurement change the robot’s path?

A person moves 0.70 meters to the left while a robot approaches. The color and depth sensors lose their measurements for 200 milliseconds (ms). In the [original crossing](FAILURES.md), three missed observations end the current track. When the person returns, the robot chooses a new heading and stops 1.060 meters away.

Now add 100 milliseconds of delay. If inference takes that long, the robot stops 1.360 meters away. If the command takes that long to reach the controller, it stops 1.042 meters away. Only the second stop meets the target of 1.10 ± 0.10 meters.

The difference begins before either command reaches the robot. A busy policy worker misses an opportunity to process a measurement. A command in transit leaves the worker free to process the next one. We can follow that distinction from an individual camera exposure to the outcome of a complete approach.

## Follow one decision

From the repository root, install the base package and run the [single crossing](examples/failure_smoke.json) with the [timing profiles](examples/latency_profiles.json). Choose a new output directory for each run.

```bash
python -m pip install .
robodatakit latency-study examples/failure_smoke.json \
  --profiles examples/latency_profiles.json --output lab24-small
```

Open `lab24-small/report.html`. Choose **Fixed** steering and the **Burst** outage. The timeline opens on **Mixed pipeline**, where the color and depth sensors capture at different rates. Select **Outage center** to return to 5.40 seconds. The upper timeline shows the synchronous reference. The lower timeline follows one decision in the selected run.

![The policy starts at 5,400 ms with a depth measurement captured at 5,300 ms. The resulting command takes effect at 5,455 ms.](docs/latency.png)

Read the lower timeline from left to right. The depth sensor captures a valid range at 5,300 ms and delivers it at 5,375 ms. The color camera captures a masked image at 5,366.667 ms and delivers it at 5,391.667 ms. Both packets are available when the policy starts at 5,400 ms. Inference ends at 5,440 ms. The command reaches the controller at 5,455 ms.

| Interval | Calculation | Elapsed time |
|---|---|---:|
| Depth capture to policy start | 5,400 − 5,300 | 100 ms |
| Inference | 5,440 − 5,400 | 40 ms |
| Command transport | 5,455 − 5,440 | 15 ms |
| Policy start to actuation | 5,455 − 5,400 | 55 ms |
| Oldest selected capture to actuation | 5,455 − 5,300 | **155 ms** |

The 55 ms **command latency** meets the 100 ms deadline. The 155 ms **input age at actuation** measures the end-to-end delay from the oldest selected exposure. The two sensors operate concurrently, so adding both transport times would count overlapping work twice.

## Put the events on one clock

The color camera samples at 30 hertz (Hz), the depth sensor at 10 Hz and the policy at 15 Hz. The robot integrates motion at 50 hertz. A frequency of 30 hertz gives one exposure every 33⅓ milliseconds. Rounding that period to 33 milliseconds would move the thirtieth exposure 10 milliseconds ahead of schedule.

[`Timing`](robodatakit/scenario_timing.py) takes the least common multiple of the rates, the original 15 hertz outage clock and 1,000 ticks per second for millisecond settings. In this example the common clock has 3,000 ticks per second. The four periods are exactly 100, 300, 200 and 60 ticks. The first exposure has index zero.

```python
import json
from pathlib import Path

from robodatakit.scenario_timing import Timing

settings = json.loads(Path("examples/latency_timing.json").read_text())
timing = Timing(**settings)
assert timing.hz == 3000
capture = 53 * (timing.hz // timing.depth_hz)
available = capture + timing.delay("depth", 53)
start = 81 * (timing.hz // timing.decision_hz)
complete = start + timing.ticks(timing.inference_ms)
apply = complete + timing.ticks(timing.command_ms)
assert (capture, available, start, complete, apply) == (15900, 16125, 16200, 16320, 16365)
```

The scheduler stores the next periodic events and packets in transit in a priority queue. At a shared timestamp, the drive completes the motion ticks ending at that instant under the previous command. It applies any earlier command due at that time. The sensors then capture, queued packets arrive, and the policy gets an opportunity to start. A zero-delay decision can take effect at its own start time. Its first possible effect on the pose occurs on the next motion tick.

The [capture module](robodatakit/scenario_capture.py) uses the robot pose at exposure, the person’s position at that time and the most recent completed gait sample. A packet retains those measurements while in transit. The simulator never renders an old image from the newer pose at delivery.

## Align observations without reading the future

The [outage schedule](robodatakit/scenario_faults.py) preserves the original physical interval. A burst at reference frames 80, 81 and 82 occupies `[80/15, 83/15)` seconds. At 30 hertz it covers color frames 160 through 165. At 10 hertz it covers depth frames 54 and 55. Applying the same three indices to both sensors would move the outage to different points in the crossing.

Each packet has a channel, an index within that channel, a capture time and an availability time. [`Inbox`](robodatakit/scenario_timing.py) maintains the newest delivered capture from each channel. At a policy start, every selected packet must satisfy the following order.

```text
capture ≤ available ≤ start ≤ complete ≤ due
```

The first two comparisons prevent future measurements from entering a decision. Three additional rules determine which available packets remain usable.

1. **Arrival order.** A packet with an older capture time cannot displace a newer packet. The example gives color packet 157 a 175 ms delivery delay. Later exposures arrive first, so the receiver discards packet 157. Its record remains available for inspection.
2. **Age.** A packet may be at most `max_age_ms` old when inference starts. The default is 250 ms. This check includes time spent waiting for the next policy opportunity.
3. **Skew.** When two capture times differ by more than `max_skew_ms`, the receiver drops the older input. The default is 100 ms. In the example the skew is 66.667 ms, so the policy can use both packets.

A masked packet arrived but carries no measurement. A missing selection means the channel supplied no eligible packet. The color sensor can also report landmarks outside the image or too few landmarks for detection. Depth distinguishes a ray miss from a return rejected by the configured range limits. These distinctions keep transport errors separate from sensor geometry.

The policy needs at least one new packet to start. It can reuse an aligned image with a newer depth packet. The pursuit estimator consumes each image as a fresh bearing at most once. A stop requires six distinct near-range observations. Reusing one reading cannot satisfy the confirmation rule.

## Move 100 milliseconds between stages

Select **Inference 100 ms**, then **Command 100 ms**. Inspect the decisions on either side of the outage center. The [simulator](robodatakit/scenario_async.py) gives each run one policy worker. If that worker is busy, the scheduled opportunity passes. At the next free opportunity the policy reads the latest eligible measurements. The tracker updates when the policy accepts a new input.

| Policy opportunity | Inference takes 100 ms | Command transport takes 100 ms |
|---|---|---|
| 5,333.333 ms | First miss. Start inference. | First miss. Send `approach`. |
| 5,400.000 ms | Worker busy until 5,433.333 ms. | Second miss. Send `approach`. |
| 5,466.667 ms | Second miss. Keep track 1. | Third miss. End track 1 and send `wait`. |
| 5,533.333 ms | Worker busy until 5,566.667 ms. | Acquire track 2. Send `approach` with a new bearing. |

During the entire burst both sensors miss the same three frames in both runs. The slower worker processes only two misses. Track 1 survives, so fixed steering retains the original heading. Command transport leaves the worker free at all four opportunities. The controller receives the wait at 5,566.667 ms and starts the new approach at 5,633.333 ms.

The following experiment starts from the same world twice. Each run generates its own subsequent measurements from its own motion.

```python
from robodatakit.scenario import Scenario
from robodatakit.scenario_async import run_latency, verify_latency
from robodatakit.scenario_faults import inject_outages
from robodatakit.scenario_timing import Timing

scene = Scenario("approach_side", distance=3.2, lateral=0.7)
burst = inject_outages(scene, [80, 81, 82])
for timing in (Timing(inference_ms=100), Timing(command_ms=100)):
    trace = run_latency(burst, timing)
    verify_latency(trace)
    result = trace["summary"]
    busy = sum(event["reason"] == "busy" for event in trace["skipped"])
    print(busy, result["losses"], round(result["final_gap_m"], 3), result["verified"])
```

The first run prints `59 0 1.36 False`. The second prints `0 1 1.042 True`. In the second run, losing the track allows the controller to choose a better heading. The [heading ablation](FAILURES.md#did-the-new-heading-matter) tests that mechanism directly.

## Decide which commands take effect

A policy selects an activity from an immutable observation and its decision history. The simulator models the time needed to produce that activity with `inference_ms`. A separate queue holds completed commands during `command_ms`. Constant delays preserve the order of commands even when several are in flight. Sensor packets can arrive out of order independently.

The actuator holds its previous command until a replacement arrives or the command expires. [Fixed steering](robodatakit/scenario.py) retains a heading during an approach. [Pursuit](robodatakit/scenario_control.py) updates its estimate when a command arrives and integrates its held speed and limited turn rate at 50 hertz. Neither controller receives a future camera measurement. Both use the current robot pose when applying the activity.

The deadline and the lifetime serve different purposes. A command applied more than `deadline_ms` after policy start counts as **late**. The default is 100 ms, so an application at exactly 100 ms is on time. A command delivered after `ttl_ms` has elapsed since policy start is **expired** and cannot take effect. The default lifetime of 500 ms covers the longest interval between policy start and the next replacement in the single-delay sweep. The drive stops applying a held command when its lifetime ends.

A command still in flight at termination is **pending**. Its recorded completion and delivery times describe the schedule. Its application time is null. A simulation ends at the sixth confirmed approach reading or at the time limit. The default synchronous configuration preserves the v2.3 convention of ending on the last scheduled decision.

## Verify a recorded trajectory

Run a single crossing with the [mixed timing settings](examples/latency_timing.json). The mask indices refer to the original 15 hertz clock.

```bash
printf '%s\n' '{"distance": 3.2, "lateral": 0.7}' > lab24-small/crossing.json
robodatakit latency-run approach_side --parameters lab24-small/crossing.json \
  --timing examples/latency_timing.json --mask-frames 80 81 82 \
  --output lab24-small/crossing-trace.json
robodatakit latency-verify lab24-small/crossing-trace.json
```

A `robodatakit.latency/1` trace stores the integer clock frequency, configuration, both packet streams, skipped opportunities, decisions and final state. Each decision refers to its input packets by index. The [verifier](robodatakit/scenario_async.py) checks time order and packet availability, rebuilds the world and compares every recorded event. It rejects an application before completion, altered measurements and inconsistent outcomes. Integer timestamps require exact equality.

For `recover` and `survey`, replay recomputes the policy. A Python callable can also supply activities to `run_latency`. Its replay uses the recorded activities. The configured inference duration is a simulation input. Measuring a particular model on a device requires a separate timing measurement.

## Compare the same 252 approaches

The [full grid](examples/failure_plan.json) crosses three distances, six lateral displacements and two controllers. Each combination has one clean run and six outage schedules. Each of the resulting 252 trials runs under 15 configurations, for **3,780 simulations**. The study uses synthetic body motion and the recovery rule.

```bash
robodatakit latency-study examples/failure_plan.json \
  --profiles examples/latency_profiles.json --output lab24
cmp reference/outage-results.csv lab24/baseline.csv
cmp reference/latency-study.json lab24/summary.json
robodatakit latency-verify lab24/traces/p11-s08-f81-fixed-burst.json
```

The first comparison checks every [v2.3 baseline row](reference/outage-results.csv). The second checks the [aggregated results](reference/latency-study.json) for both controllers. A verified arrival requires the actual distance to remain within 1.00–1.20 meters at all six confirming applications. The evaluator uses world coordinates only for scoring.

The 95th percentile, **p95**, uses the value at rank `ceil(0.95 × N)` in the sorted list of all N applied commands for a controller and profile. Expired and pending commands have no actuation time. The [study runner](robodatakit/latency_study.py) counts them separately. A profile with no applied commands has no latency percentile.

| Where the delay occurs | Added delay | Input age at actuation, p95 | Fixed steering | Pursuit |
|---|---:|---:|---:|---:|
| Synchronous reference | 0 ms | 0 ms | 47/126 | 126/126 |
| Both sensors | 50 ms | 66.667 ms | 48/126 | 126/126 |
| Both sensors | 100 ms | 133.333 ms | 50/126 | 126/126 |
| Both sensors | 200 ms | 200 ms | 51/126 | 126/126 |
| Inference | 50 ms | 50 ms | 48/126 | 126/126 |
| Inference | 100 ms | 100 ms | 42/126 | 125/126 |
| Inference | 200 ms | 200 ms | 34/126 | 93/126 |
| Command transport | 50 ms | 50 ms | 48/126 | 126/126 |
| Command transport | 100 ms | 100 ms | 50/126 | 126/126 |
| Command transport | 200 ms | 200 ms | 51/126 | 126/126 |

A sensor delay of 50 ms becomes an input age of 66.667 ms because a packet waits for the next 15 hertz decision. At 100 ms of inference, fixed steering gains two verified arrivals and loses seven relative to the baseline. At 100 ms of transport it gains three and loses none. At 200 ms of inference, the fixed controller receives 8,922 late commands and the worker skips 17,844 opportunities. The same transport delay allows 25,437 commands to arrive late without occupying the worker.

The number of late commands depends on how often the policy runs and how long the trial lasts. Read it alongside the number applied. Even equal input ages can produce different trajectories when the policy processes different observations during a crossing. These are matched simulations of related paths, so the counts describe this experiment.

## Separate timing from sensor geometry

The remaining five profiles test additional assumptions. **Mixed rates** changes only the camera rates to 30 and 10 hertz. **Mixed pipeline** adds transport, inference and a deliberately delayed packet. The oldest input has a p95 age of 188.333 ms even though the policy and command path take 55 ms. Both profiles yield 42 verified arrivals with fixed steering and 126 with pursuit. The first profile records 42 unverified stops under fixed steering. The second records none and times out on 84 paths. Equal arrival counts can hide different failures.

The three physical perturbations vary one quantity at a time. An upward mounting rotation of 0.05 radians reduces verified fixed arrivals from 47 to 46. Advancing the gait by eight motion ticks or adding 0.05 meters to depth returns leaves both controllers’ arrival counts unchanged. A valid color detection supplies the range estimate in this model. Depth provides a fallback when that estimate is unavailable.

To repeat the comparison with measured body tilt, first prepare the [recorded gait](CLOSED_LOOP.md#reproduce-the-measured-orientation-experiment). Supply the resulting `body.csv` with `--motion`. The study copies the original bytes to `motion.csv` and records digests of both the file and the processed signal. An original recording may contain additional fields, so review the copy before sharing a study directory.

The camera frame uses forward, left and up axes. The [motion reader](robodatakit/scenario_sensor.py) derives roll and pitch from gravity, unwraps all five angles, resamples timestamped recordings at 50 hertz and removes a centered 25-sample periodic mean. The phase offset selects the playback sample. The mounting rotation tilts the sensor pair about the color camera’s optical center. Depth bias applies before range rejection. Measured tilt supplies orientation alone. Calibration error would require corresponding image and depth measurements from a separate recording.

The output directory contains `report.html` for inspection, `report.json` for per-trial analysis, `summary.json` for the aggregate comparison and `baseline.csv` for the original grid. By default, `traces/` contains the clean, burst and spaced runs for the selected crossing under both controllers and every profile. Use `--save-traces` to retain every run. The [tests](tests/test_scenario_async.py) cover zero-delay equivalence, busy decisions, stale commands, repeated readings and replay integrity.

The same record also determines what a policy can learn from a demonstration. [Construct a training window](TRAJECTORIES.md) around the delayed color packet and compare the camera’s latest exposure with the last image the policy actually received.

[Guide](GUIDE.md) · [Command reference](docs/README.md) · [Examples](examples/README.md) · [Recorded results](reference/README.md)
