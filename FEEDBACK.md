# RoboDataKit v2.0 · Which observations should change the next policy?

The [deployment experiment](DEPLOYMENT.md) sends the same two images to PyTorch and a deployed model. Both return nearly identical commands. Now increase the brightness of the side camera while the arm follows the same path. The two implementations can still agree even when both predict the wrong motion.

Three questions follow. **What changed in the observation? Which commands should an expert correct? Does the updated policy improve on a different recording?** A brightness measurement answers the first question. A clip of the surrounding motion gives a reviewer the context for the second. Two policies evaluated against the same held-out commands answer the third.

This chapter follows one change through all three checks. It ends by activating the candidate in a monitor and restoring the original policy. The predictions stay on a diagnostic topic throughout the exercise.

## Reproduce the result on a laptop

Use Python 3.12 from the repository root. The first two examples train and export the two policies from the preceding chapters. If `lab18` and `lab19` already exist, keep the original directories and run only the installation and the last command.

```bash
python -m pip install ".[convert,experiments,deploy,feedback]"
python examples/experiment_lab.py lab18
python examples/deployment_lab.py lab18 lab19
python examples/feedback_lab.py lab18 lab19 lab20
```

The [feedback example](examples/feedback_lab.py) copies the second registered release into `lab20/releases` and generates six new reaching sessions. Each session starts at a different angle. The top camera stays unchanged. Every color channel of the side image increases by 32 on an eight-bit scale. The generator supplies the expert commands from the same rule as the [original demonstrations](examples/make_batch_demo.py).

| Evidence in [the recorded run](reference/feedback-lab.json) | Result |
|---|---|
| Reference | 24 decisions from the original training stream |
| Incident recovery | Six clips of 12 decisions, one per session |
| Review | Three training sessions, two validation sessions, one rejected clip |
| Incremental training | 36 corrected decisions and 24 original decisions |
| Validation | 168 action values across two held-out sessions |
| Export check | 480 values compared with the updated PyTorch policy |
| Activation | Original policy, candidate, then the original predictions restored exactly |

The mean absolute command error across the two validation sessions fell from **0.1415 to 0.0597 radians**. This measures agreement with the synthetic reference commands. A separate [paired grasp experiment](STUDY.md) measures how a policy changes task success.

## Trace one observation through the system

The example calls the monitor directly so it can run on a laptop. A robot can deliver the same inputs through **Robot Operating System 2 (ROS 2)**. ROS 2 nodes exchange typed messages on named topics. The adapter subscribes to the joint and image topics and publishes a proposed action sequence on a separate topic. This arrangement is called **shadow inference**. The existing controller retains authority over the actuators.

The monitor also exposes numerical measurements. **Prometheus** periodically reads these measurements from a web endpoint and stores their history. **Grafana** queries that history and draws the dashboard. The local incident recorder retains the images and joint readings needed for review.

```mermaid
flowchart LR
    Sensors["Joint readings and images"] --> Align["Match acquisition times"]
    Align --> Policy["Verified policy"]
    Policy --> Proposal["Prediction topic"]
    Policy --> Window["Rolling measurements"]
    Window --> Metrics["Prometheus"]
    Metrics --> Dashboard["Grafana"]
    Window --> Clip["Incident with context"]
    Clip --> Review["Expert review"]
    Review -->|Training sessions| Train["Update weights"]
    Earlier["Original decisions"] --> Train
    Train --> Compare["Compare both policies"]
    Review -->|Validation sessions| Compare
    Compare -->|Improvement and export checks| Candidate["Candidate release"]
    Candidate -->|Explicit activation| Policy
```

These paths operate at different speeds. A late scrape should never delay a prediction. A review might arrive days after an incident. The release identifier, session identifier and acquisition timestamps keep the three paths connected.

### Match observations before running inference

A [joint message](https://github.com/ros2/common_interfaces/blob/jazzy/sensor_msgs/msg/JointState.msg) carries a timestamp, names and positions. An [image message](https://github.com/ros2/common_interfaces/blob/jazzy/sensor_msgs/msg/Image.msg) has its own timestamp, dimensions, pixel encoding and row stride. The [ROS adapter](robodatakit/feedback_ros.py) uses the joint timestamp as the decision time and maintains a bounded buffer for each camera.

Suppose the joint message marks 10.000 seconds. The side buffer contains images from 9.970 and 10.010 seconds. The newer image is closer in time, but it shows the future. The adapter selects 9.970. If the latest top image is from 9.900, its age of 100 milliseconds exceeds the default 80-millisecond limit. The adapter rejects the whole observation and clears the policy history.

The implementation uses integer nanoseconds so it can distinguish adjacent timestamps. The essential selection in `CausalBridge.joint` is

```python
selected = max((t for t in pending if t <= stamp), default=None)
if selected is None:
    self._skip("missing_camera")
    return None
if stamp - selected > self.max_age:
    self._skip("stale")
    return None
```

A frame must already have arrived. The bridge never waits for a later callback to revise an earlier decision. All sensors need a shared acquisition clock. The age limit measures skew relative to the joint message. Measuring network delay from acquisition to receipt would also require a synchronized receiver clock.

The adapter reorders joints by training name and accepts positions in radians or meters. It removes row padding and converts blue-first `bgr8` images to red-first `rgb8`. The policy receives each image in training camera order. A clock regression or a gap longer than 250 milliseconds breaks the state history. After a gap the current valid sample can seed a new history. With two required states, only the next aligned sample produces a prediction.

[`Monitor.observe`](robodatakit/feedback.py) stacks the states from oldest to newest and arranges the current images by camera, color channel, height and width. It calls the [verified release](robodatakit/deployment.py) directly. A diffusion policy receives explicit initial noise seeded by the decision timestamp. The recorder keeps the sampled noise so the prediction can be repeated. Each response identifies the release and returns the full action sequence in the training units.

## Establish what the policy normally sees

We need a reference before deciding whether a new observation is unusual. [`build_profile`](robodatakit/feedback_drift.py) reads the stream identified by the release, reverses the loader's state normalization and runs the deployed policy. It collects three kinds of scalar values per decision.

| Channel | Value at one decision | Reason for measuring it |
|---|---|---|
| `state_i` | Latest raw position of joint `i` | Detect a change in the part of the workspace the arm visits. |
| `action_i` | First predicted command for action channel `i` | Compare proposals from the same policy at successive decisions. |
| `brightness_i` | Mean of all pixel values in camera `i` | Detect a change in exposure even when the arm follows its usual path. |

The action reference uses model predictions. Comparing live predictions with expert training labels would mix a change in input distribution with the policy's existing prediction error. The side camera occupies slot 0 and the top camera occupies slot 1 in this release.

The example already created `lab20/profile.json`. Rebuild it under a new name to inspect the recorded cuts and counts. Keep the shell variables for later commands.

```bash
store=lab20/releases
parent=$(python -c 'import json; print(json.load(open("lab20/profile.json"))["release"])')
robodatakit feedback-profile "$store" --version "$parent" \
  --stream lab18/train --samples 24 --bins 4 --output lab20/check-profile.json
cmp lab20/profile.json lab20/check-profile.json
```

By default the profiler reads up to 2,048 ordered decisions. For a continuous channel it takes the quartiles as three cut points. Tied cuts collapse. A constant channel gets a narrow interval around its observed value with a bin on either side. The stored profile binds these boundaries to the release, stream and execution backend. The monitor verifies its digest before accepting observations. Use `--backend tensorrt` for both profiling and inference when the release includes a verified TensorRT engine.

### Quantify a change in distribution

The **population stability index (PSI)** compares two histograms with the same bin boundaries. Let $r_i$ and $w_i$ count the reference and recent observations in bin $i$. Let $R$ and $W$ be their totals and $K$ the number of bins. Adding a half-count to every bin keeps the logarithm finite when a previously empty bin receives its first observation.

$$
p_i = \frac{r_i+0.5}{R+0.5K}, \qquad
q_i = \frac{w_i+0.5}{W+0.5K}, \qquad
\mathrm{PSI} = \sum_{i=1}^{K}(q_i-p_i)\log\frac{q_i}{p_i}.
$$

For the side camera, the reference counts are `[0, 24, 0]`. Six brighter frames produce `[0, 0, 6]`. The score is **5.6524**. The top camera stays in the center bin, giving `[0, 6, 0]` and **0.1249**. Why is the latter score above zero? The half-count contributes a larger fraction of a six-frame window than of a 24-frame reference. With equal totals and identical counts the score is zero.

[`Window.update`](robodatakit/feedback_drift.py) stores the bin index of each observation, increments its bin and decrements the bin of the oldest observation when it expires. The cuts stay fixed. Refitting them on each window could hide a lasting change. The monitor publishes scores only after the window fills.

The short experiment uses a six-decision window, a threshold of 1.5 and two consecutive exceedances on the **same channel**. The first complete window ends at prediction six. The next window confirms the change at prediction seven. The channel triggers once and rearms when the score falls below the threshold.

The live command defaults to 64 decisions, a threshold of 0.25 and three exceedances. To choose settings for another task, replay stable sessions through the same window and compare the resulting alert frequency with known changes. Overlapping windows share data. Consecutive exceedances measure persistence. Their overlap prevents treating them as independent statistical tests. [Yurdakul and Naranjo](https://files.wmich.edu/s3fs-public/attachments/u730/2022/PSIfinal.pdf) discuss the dependence of this statistic on sampling. A camera can also change while its mean brightness stays fixed. Inspect the recovered views before attributing a change to lighting.

## Watch a shift in real time

The [live example](examples/feedback_live.py) emits ten observations per second. It uses a 24-decision window, a threshold of 1.5 and three exceedances. The side camera brightens at 30 seconds and returns to its original exposure at 90 seconds. Running this example requires the earlier `lab20` directory. A robot and a ROS installation are optional for this part.

On an isolated development machine with Docker Compose, start the [monitoring stack](monitoring/compose.yaml). Prometheus and Grafana listen on the loopback interface. The example below binds the metrics endpoint to all interfaces so the Prometheus container can reach it through `host.docker.internal`. Use a private, firewalled interface when the host is shared. The endpoint exposes aggregate measurements without authentication.

```bash
export GRAFANA_ADMIN_PASSWORD="$(python -c 'import secrets; print(secrets.token_hex(24))')"
docker compose -f monitoring/compose.yaml up -d
python examples/feedback_live.py lab20 --host 0.0.0.0 --seconds 120
```

Open the [Grafana dashboard](http://127.0.0.1:3000/d/robodatakit-live) as `admin` using the generated password from the same shell. The [data source](monitoring/datasource.yml) and [dashboard provider](monitoring/provider.yml) use [Grafana provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/) to load the [eight panels](monitoring/dashboard.json). Compare **Distribution drift** with **Trajectories saved for review**. The side score rises to about 7.33 once all 24 frames are bright. It returns to zero after the bright frames expire. A persistent excursion produces one saved incident.

Prometheus [scrapes the monitor](monitoring/prometheus.yml) every five seconds. Inspect the source measurements at [`/metrics`](http://127.0.0.1:9108/metrics) while the process runs. [`Metrics`](robodatakit/feedback_metrics.py) maintains a private registry. Channel names come from the schema and reason labels use a fixed vocabulary. Keeping release identifiers, timestamps and session names out of labels [bounds the number of time series](https://prometheus.io/docs/practices/naming/).

A counter accumulates events. A gauge represents a current value. A histogram counts observations below each of several limits. These queries in the Prometheus query language (PromQL) answer different operational questions.

```promql
sum by (instance) (rate(robodatakit_predictions_total[1m]))
```

This estimates completed predictions per second over the last minute. If the rate falls, first check whether the exporter is reachable, then inspect `robodatakit_rejections_total` by reason. Missing images and slow inference require different interventions.

```promql
histogram_quantile(0.95,
  sum by (instance, le) (rate(robodatakit_prediction_seconds_bucket[1m]))
)
```

The second query estimates the 95th percentile of prediction time in seconds. The label `le` carries the upper bound of each cumulative bucket. Retaining it during aggregation lets Prometheus [interpolate between the limits](https://prometheus.io/docs/practices/histograms/). The timer covers the synchronous policy call and action validation. Camera delivery, history assembly and disk writes occur outside that interval.

The [five alert rules](monitoring/rules.yml) distinguish an unreachable exporter, an idle policy, repeated rejections, high latency and persistent drift. The latency rule requires at least 20 measured calls in a minute and a 95th percentile above 50 milliseconds. The drift rule ignores windows older than 60 seconds. Each condition must hold for 30 seconds before firing. The recorder reacts to decision windows locally so it can retain a short incident even when the [alert page](http://127.0.0.1:9090/alerts) stays quiet.

When the exercise ends, stop the local stack.

```bash
docker compose -f monitoring/compose.yaml down
unset GRAFANA_ADMIN_PASSWORD
```

## Connect live ROS 2 topics

Use a host with ROS 2 Jazzy and its Python client `rclpy`. The [integration example](examples/ros_feedback_lab.py) creates a temporary node and private topics. It sends padded images in two color orders, reverses the joint order and compares the received prediction with direct ONNX inference. Use the Python interpreter that belongs to ROS 2. On Ubuntu 24.04 a separate environment can inherit the system message packages.

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m venv --system-site-packages lab20/ros-env
source lab20/ros-env/bin/activate
python -m pip install ".[serve,feedback]" "numpy==1.26.4"
python examples/ros_feedback_lab.py --store lab20/releases --version "$parent" \
  --profile lab20/profile.json --inbox lab20/ros-inbox
```

For a live source, put the camera mapping in `lab20/topics.json`. The keys name the training views. The values identify the site's actual image topics. The demo expects 48 rows and 64 columns per view.

```json
{
  "observation.images.side": "/side/image_raw",
  "observation.images.top": "/top/image_raw"
}
```

Stop the simulated exporter before reusing port 9108. Choose a stable name for the physical session and reuse it if the process restarts during that recording. Start a new session when a new recording begins.

```bash
robodatakit feedback-ros lab20/releases --version "$parent" \
  --profile lab20/profile.json --inbox lab20/ros-inbox --session bench-001 \
  --joint-topic /joint_states --camera-topics lab20/topics.json \
  --prediction-topic /robodatakit/predictions --metrics-host 127.0.0.1 \
  --max-age-ms 80 --max-gap-ms 250 --queue-size 10 \
  --window 64 --threshold 0.25 --persistence 3 --before 8 --after 8
```

The [sensor subscriptions](robodatakit/feedback_ros.py) use best-effort delivery with a bounded queue. A publisher and subscriber need compatible [quality-of-service settings](https://github.com/ros2/rclpy/blob/jazzy/rclpy/rclpy/qos.py). In another ROS shell, use `ros2 topic echo /robodatakit/predictions` to see the JSON carried in each `std_msgs/String` message. The fields are `stamp_ns`, `camera_stamps`, `version` and `action`. Bind the metrics server to a container-reachable address if you also use the Docker dashboard.

Press Ctrl+C to finish the current incident and drain the writer. Use `deactivate` to return to the training environment. The ROS process loads the policy locally. It needs the verified release and its profile, while the training service can remain offline.

## Recover the motion around an anomaly

A single frame rarely explains a command jump. [`Recorder`](robodatakit/feedback_capture.py) retains a fixed number of recent decisions. On a trigger it moves those decisions and the triggering one into a clip, then appends the configured number of subsequent decisions. With six earlier decisions and five later ones, the seventh prediction sits at index 6 of a 12-decision clip.

Three signals can start a clip. Persistent drift has priority. The optional `--jump` compares the largest absolute change between successive first commands with a limit in action units. The optional `--latency-ms` compares one prediction time with a limit in milliseconds. Configure a jump limit only when the action channels have a meaningful common scale. A change between adjacent commands has different units from velocity or acceleration.

Further triggers during the same clip become annotations. They do not extend its end indefinitely. A gap, release change or shutdown closes an incomplete clip with an explicit end reason. The writer compresses arrays on a background thread and publishes a complete directory in one rename. It can queue two pending writes. If the queue fills, prediction continues, `capture_error` increments and shutdown reports the failed capture. Monitor available disk space and archive reviewed incidents according to the site's retention policy.

Inspect the first incident from the reproducible experiment.

```bash
capture=$(python -c 'import json; print(json.load(open("lab20/results.json"))["incidents"][0]["capture"])')
robodatakit feedback-inspect lab20/inbox "$capture"
```

| File in the incident directory | Evidence |
|---|---|
| `event.json` | Session, release, reference digest, schema, trigger index, scores, thresholds and file fingerprint |
| `trajectory.npz` | Decision and camera clocks, raw state histories, current views, predictions, execution times and any diffusion noise |
| `review.json` | A separate reviewer decision bound to this incident and, for approvals, aligned expert commands |

For example, the following code retrieves the side image at the trigger and its corresponding joint history. The reader verifies both the event identifier and the array file digest before returning the evidence.

```python
import json
from pathlib import Path
from PIL import Image
from robodatakit.feedback_capture import read_capture

root = Path("lab20")
incident = json.loads((root / "results.json").read_text())["incidents"][0]
event, data = read_capture(root / "inbox", incident["capture"])
i = event["trigger"]
side = event["schema"]["cameras"].index("observation.images.side")
Image.fromarray(data["rgb"][i, side].transpose(1, 2, 0)).save(root / "trigger.png")
print(data["stamps"][i], data["state"][i], data["prediction"][i, 0])
```

Keep the inbox private. The camera frames stay there even though the metrics endpoint contains only aggregates. The example's `metrics.prom` records the scrape after 72 predictions. The three later pilot predictions bring the final total to 75.

### Admit expert actions through an explicit review

A model can repeat its own mistake consistently. If we trained directly on its proposals, we would reward that behavior. The training reader therefore accepts only an approved review with one expert command per decision, the original timestamps and an explicit split. Reviewers can use a synchronized demonstration or a corrected command trace. For the synthetic example, the known reference adds 0.05 radians to the shoulder reading and subtracts 0.01 radians from the elbow reading.

The original lab already sealed its reviews. The following exercise copies an incident without its receipt and reconstructs the synthetic approval in an independent inbox. Real deployments supply expert commands in place of the synthetic generator.

```bash
python - <<'PY'
import json
from pathlib import Path
import shutil
from robodatakit.feedback_capture import read_capture

root = Path("lab20")
key = json.loads((root / "results.json").read_text())["incidents"][0]["capture"]
event, data = read_capture(root / "inbox", key)
folder = root / "exercise" / key
folder.mkdir(parents=True)
for name in ("event.json", "trajectory.npz"):
    shutil.copyfile(root / "inbox" / key / name, folder / name)
targets = data["state"][:, -1] + [0.05, -0.01]
review = dict(capture=key, reviewer="synthetic-reference", decision="approve",
              split="train", stamps=data["stamps"].tolist(), action=targets.tolist())
(root / "decision.json").write_text(json.dumps(review))
PY
robodatakit feedback-review lab20/exercise lab20/decision.json
```

For a rejection, submit only `capture`, `reviewer` and `decision` with the value `reject`. Pending and rejected incidents stay outside the learning set. The first completed review wins if two writers race. A receipt records the supplied reviewer name. Control write access to the inbox separately. Any later change to the evidence or receipt breaks its digest check.

## Update the policy and measure the effect

A training restart continues an unchanged stream. A reviewed correction changes the stream. [`adapt`](robodatakit/feedback_train.py) starts with the deployed weights and a fresh AdamW optimizer. It retains the parent's normalization statistics, so an identical raw observation still maps to the same normalized input before the first update.

The update builds a new [WebDataset stream](STREAMING.md) with two sources. Three approved training clips contribute 36 decisions. Sampling without replacement adds 24 decisions from the parent stream. This **replay** keeps earlier behavior represented during training. Here the original stream contains exactly 24 decisions, so every original decision appears once per epoch. A larger parent stream contributes a seeded subset.

At step $t$ in a clip of length $N$, a policy with horizon $H$ has $L_t=\min(H,N-t)$ valid targets. The trainer copies the next $L_t$ expert commands and masks the remaining slots. At the end of a clip the last target sequence has just one valid step. It cannot borrow commands from the next recording.

A session belongs to one split across iterations. The trainer checks session identities, timestamp intervals, capture and review identifiers and fingerprints of complete observations against earlier feedback. The [regression tests](tests/test_feedback_train.py) change the validation commands and verify that the learned weights stay the same. The validation labels affect the release decision only.

### Compare both policies on the same held-out sessions

For each validation session, the evaluator sums the absolute differences between the prediction and the expert commands over every valid time, horizon step and action channel. It divides by that session's number of valid values. Averaging the resulting **mean absolute errors (MAE)** gives each session equal weight. A longer session cannot dominate the result. For diffusion policies both runners receive the same initial noise for each observation.

A 12-decision clip with four-step predictions has nine full sequences and three shorter sequences of lengths three, two and one. The two action channels give $2(9\times4+3+2+1)=84$ valid values per session.

| Validation session | Original MAE (rad) | Candidate MAE (rad) |
|---|---:|---:|
| 1 | 0.14031 | 0.05904 |
| 2 | 0.14259 | 0.06041 |
| Equal-weight mean | **0.14145** | **0.05972** |

The observed improvement is 0.08173 radians. The experiment requires at least 0.01 radians and a strictly positive improvement. These two sessions guide candidate selection. Reserve fresh sessions for a final estimate of generalization. The comparison tests the complete update. To isolate the benefit of replay, repeat it with matched training budgets and different replay counts.

Repeat the training step in a new output directory. Use the exact registered source for a release exported from MLflow.

```bash
export MLFLOW_DISABLE_TELEMETRY=true
robodatakit feedback-train lab20/releases --version "$parent" \
  --source models:/ReachPolicy/2 --mlflow lab18/mlflow --stream lab18/train \
  --inbox lab20/inbox --output lab20/repeat --replay 24 --epochs 5 \
  --batch-size 8 --lr 0.0005 --seed 17 --min-improvement 0.01
```

Inspect `adaptation.json` for the selected decisions, parent checkpoint, training settings, held-out sessions and paired scores. `iteration.json` records the resulting release decision. Exit code 1 means the candidate missed the margin. The training evidence remains available and the release identifier stays empty. An input or execution error uses exit code 2.

### Activate the candidate and verify rollback

[`iterate`](robodatakit/feedback.py) exports a passing candidate to ONNX, binds the resulting stream and weight identifiers to the evaluated candidate and repeats the [numerical checks](DEPLOYMENT.md) over all 60 training decisions. The 480 output coordinates cover the full prediction horizon, including steps without expert targets. This comparison checks whether ONNX reproduces PyTorch. Only the held-out evaluation compares the policy with an expert.

The activation step is explicit. The following example starts an independent monitor, switches to the accepted candidate and restores the parent. The [full pilot](examples/feedback_lab.py) sends identical observations at each stage and checks the restored prediction.

```python
from contextlib import closing
import json
from pathlib import Path
from robodatakit.feedback import load_monitor

root = Path("lab20")
decision = json.loads((root / "candidate/iteration.json").read_text())
if decision["accepted"]:
    first, second = decision["parent"], decision["candidate"]
    with closing(load_monitor(root / "releases", first, root / "profile.json",
                              root / "pilot", session="pilot-example")) as monitor:
        monitor.switch(second, root / "candidate/profile.json", expected_version=first)
        monitor.switch(first, root / "profile.json", expected_version=second)
```

The monitor loads and tests the candidate with its own profile outside the observation lock. It checks the schema and the original activation again before replacing both together. A successful switch closes any open incident, clears the state history and starts a fresh drift window. A failed switch leaves the running release in place.

For a standalone ROS process, launch the next pilot with the chosen identifier and matching profile. For a subsequent training round, use `lab20/candidate/run` as the source and `lab20/candidate/stream` as the parent stream. Keep the same release store, use a new output directory and collect new sessions under the candidate identifier.

The brighter camera gave us a reason to inspect a recording. An independent command trace told us how to correct it. Separate sessions showed whether the correction transferred. These three pieces of evidence answer different questions, and each remains traceable after the next policy starts running.

Two operators can agree on what the camera shows and still request different actions. The [next experiment](VLA.md) holds the observation fixed and changes the instruction to test whether the robot changes its decision.

[Guide](GUIDE.md) · [Policy deployment](DEPLOYMENT.md) · [Release history](CHANGELOG.md)
