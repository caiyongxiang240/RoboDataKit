# RoboDataKit v3.4 · Active perception and policy memory

A person enters the camera view from the right and walks behind a screen. The robot can turn right, toward the side where the person first appeared, or left, toward the position their last few steps predict. The choice changes what the camera sees when the screen clears.

In 72 simulated returns, a fixed timer brought the robot to the intended person **60 times** without approaching anyone else. Keeping the timer and choosing the turn direction from recent motion raised that count to **66**. Starting the turn earlier shortened the response to a departure by **1.125 seconds** on average. All six extra arrivals came from one of four sessions.

These two effects answer different questions. **Policy memory** preserves an estimate of motion while the person is out of sight. **Active perception** uses that estimate to move the camera and obtain a more useful view. We can separate the two by changing one decision at a time and letting the robot see the consequences.

![Two synchronized camera views, a plot of the measured heading and the policy's estimate of the person's motion.](docs/active.png)

## Follow one search from prediction to motion

Run the [study](examples/active.json) from the repository root. Choose a new output directory. Three workers can run independent pairs concurrently.

```bash
python -m pip install '.[benchmark]'
robodatakit active-study examples/active.json --output lab34 --workers 3
robodatakit active-verify lab34 --reference reference/active.json --workers 3
```

Open `lab34/report.html` in a browser. Choose **Right · alcove-a** and **Active**. Both episodes begin with the same person crossing the scene. At frame 30 the screen hides the person. In one episode the person continues behind it. In the other the person leaves. The robot has the same evidence in both episodes.

| Frame | Time | What happens |
| ---: | ---: | --- |
| 30 | 2.00 s | The last measurement is only 67 milliseconds old. The robot waits. |
| 45 | 3.00 s | The estimated lateral velocity is +0.501 m/s. The predicted bearing is 0.459 radians to the left. The robot requests a left turn in both episodes. |
| 54 | 3.60 s | The measured heading has changed by 0.054 radians. The turn now meets the physical search criterion. |
| 96 | 6.40 s | The screen clears. The two camera views first differ. |
| 105 | 7.00 s | A policy call receives the difference. In the return episode the robot begins to approach the person. |

Switch to **Timing only**. The robot starts searching at the same instant and turns right, the controller's default direction in this scene. The two futures become distinguishable at the same frames, yet the robot times out on the return. **Direction only** starts a second later, turns left and reaches the person. This example shows why the study measures both access to evidence and arrival.

## Choose a timer before adding memory

The [previous search](SEARCH.md) gave each method twelve attempts. A random search found a timer that later won validation. The grid had also tried it, but advanced a different timer. To investigate that decision, the [runner](robodatakit/active_runs.py) rebuilds the same twelve grid candidates on the same twelve development pairs. Each pair includes a return and a departure. Two ranking rules read the same results, so a second ranking costs no extra simulations.

A timer `(w, s, p)` waits for `w` calls, scans for `s` calls and pauses for `p` calls. The cycle begins when **History**, the learned baseline, first requests a search after losing an established track. A policy call occurs once per second. A new sighting at a call resets the cycle.

The [eligibility checks](robodatakit/search_policy.py) compare each candidate with History on matched cases and checkpoints. They reject a lost timely search, a new false stop or wrong-person stop, an additional missed deadline in either future, or more time approaching the wrong person within a motion family.

Among eligible timers both rules first maximize the mean clean arrival rate across source sessions, then minimize wrong-person exposure and mean search latency. The original rule next minimizes activity changes. The [revised rule](robodatakit/active_analysis.py) first rewards **informed pairs**, where a policy call actually receives different input histories in the two futures. Fewer activity changes break the remaining ties. The original grid order resolves an exact tie.

| Development finalist | Clean returns | Timely searches | Wrong-person exposure | Mean latency | Informed pairs | Activity changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy timer `(0, 3, 3)` | 6/12 | 12/12 | 0 s | 3.10 s | 9/12 | 111 |
| Selected timer `(0, 1, 3)` | 6/12 | 12/12 | 0 s | 3.10 s | 12/12 | 144 |

The shorter scan costs 33 additional activity changes and brings three more pairs to a distinguishable policy input. It recovers the previous random search winner using development evidence alone. The comparison tests a revision motivated by the published v3.3 results. Four new validation sessions provide the subsequent check.

## Estimate where the person is going

The [simulator](robodatakit/active_engine.py) delivers camera and depth measurements at 15 frames per second. Each policy call can read up to 31 observations, including the time and robot pose at each camera exposure. The tracker supplies a presence flag, a measurement flag, a range and a bearing. The policy receives no session identifier, future label, screen schedule or ground-truth target position.

### Remove the robot's own motion

A bearing can change because the person moves or because the camera turns. The [estimator](robodatakit/active_memory.py) converts the measured range $r_i$ and bearing $b_i$ to a common plane using the robot pose $(x_i,y_i,\theta_i)$ at **capture time**. A packet delivered 60 milliseconds later still belongs to that pose.

$$
p_i = (x_i,y_i) + r_i\big(\cos(\theta_i+b_i),\sin(\theta_i+b_i)\big).
$$

The estimator accepts a fresh exposure only when the tracker reports a measured person. It skips repeated exposures in overlapping windows and starts a new segment after reacquisition. It keeps up to nine points. With two or more points, the slope of a least-squares line gives the velocity along each axis.

$$
\hat v = \frac{\sum_i (t_i-\bar t)p_i}{\sum_i(t_i-\bar t)^2},
\qquad
\hat p(t) = p_{\mathrm{last}} + \hat v \min(a,3),
\qquad a=t-t_{\mathrm{last}}.
$$

A single point gives zero velocity. Each component is bounded to ±1.5 m/s. The three-second prediction horizon limits drift over long losses. Relative to the latest delivered camera pose, the displacement $(d_x,d_y)$ to the predicted point gives a signed bearing $\beta$ and an angular uncertainty scale $\sigma$.

$$
\beta=\operatorname{wrap}(\operatorname{atan2}(d_y,d_x)-\theta),
\qquad
\sigma=\operatorname{atan2}(0.03+0.12a,\sqrt{d_x^2+d_y^2}).
$$

The wrap keeps the bearing within half a revolution of the optical axis. The uncertainty scale starts with 3 centimetres of positional error and adds 12 centimetres per second. It continues to grow after extrapolation stops. These constants set a steering margin. Calibration below concerns the separate probability of a return.

### Learn a second velocity estimate

The **gated recurrent unit** (GRU) replaces only the lateral component of the slope. The other geometry and the control rule stay fixed. The first continuous visible segments in 24 History development trajectories yield 672 next-step velocity examples. The learner divides rates by 1.5 m/s, clips them to the unit interval in magnitude and pads short histories on the left with zeros. Reflecting each input and its target gives equal weight to both directions.

For each of eight rates $u_k$, an update gate $z_k$ controls how much of the previous estimate survives. A reset gate $r_k$ controls how much of that estimate enters the candidate. Both gates use a logistic function of the rate and the preceding hidden state.

$$
h_0=0,\qquad
h_k = z_k h_{k-1} + (1-z_k)\tanh(w_xu_k+w_hr_kh_{k-1}).
$$

The implementation in `_gru` and `_train` differentiates the mean squared prediction error through all eight steps. It takes 120 full-batch updates with initialization seed 34 and step size 0.5. The eight fitted parameters enter `frozen.json`. At inference the model maps the last eight rates to $1.5h_8$ metres per second. Each call starts the recurrent calculation from zero over the stored measurements. Resetting the episode also clears the measurements and the scan phase.

## Decide how long to wait

While the person is visible, History controls the robot. After a loss, the same empty image is consistent with two states. The person may still be behind the screen or may have left. Each additional second without a sighting changes their relative probabilities.

The [fit function](robodatakit/active_memory.py) records the first gap in each development trajectory. Of 24 gaps, 12 belong to return scenes. Adding one count to each outcome gives a prior return probability $\pi=0.5$. Among return scenes, let $n_j$ count gaps observed through second $j$ or recovered in that interval, and $e_j$ count those recoveries. A recording that ends during a gap contributes only completed intervals. This accounts for right censoring.

$$
S_0=1,\qquad S_j=S_{j-1}\left(1-\frac{e_j+0.5}{n_j+1}\right),
\qquad
q_j=\frac{\pi S_j}{(1-\pi)+\pi S_j}.
$$

Here $S_j$ estimates the chance that a returning person has yet to be measured again. A departure always remains missing in this model. Conditioning on the continued absence gives $q_j$, the estimated probability that this is a return scene. The evidence clock counts full seconds through the latest delivered exposure. The motion clock uses the current decision time. Keeping the two clocks separate prevents time spent waiting for a packet from becoming evidence of departure.

The [policy](robodatakit/active_policy.py) starts a scan when either of two conditions holds.

- The time since the last measurement reaches $\min(2.6,1+3q_j)$ seconds. A falling probability shortens the wait.
- At least one second has elapsed and $|\beta|+\sigma \ge 0.37$ radians. The person could soon move outside the central view.

At frame 45 in the opening example, $q_1=0.4902$ gives a wait limit of 2.47 seconds. The gap is only 1.07 seconds old, but the predicted bearing plus its margin reaches 0.518 radians. Geometry triggers the scan.

A positive bearing requests a left turn and a negative bearing requests a right turn. Inside a 0.04-radian deadband the controller retains its default direction. The selected timer governs subsequent scans and pauses. The simulator queues the direction with the search activity, rounds delivery up to the next control frame and holds the delivered command until another arrives. Under fixed steering the search speed is 0.09 radians per second. A request can change the pose only after delivery.

### Run the policy on the opening pair

The following code loads the frozen model and runs two fresh simulations. The case selects the environment. The policy constructor receives only the checkpoint, fitted parameters and selected timers. The simulator resets the same policy object at the start of each episode.

```python
import json
from pathlib import Path

from robodatakit import active_engine, active_plan, active_policy

root = Path("lab34")
plan = json.loads((root / "plan.json").read_text())
frozen = json.loads((root / "frozen.json").read_text())
_, validation = active_plan.panels(plan)
case, seed = next((c, k) for c, k in active_plan.diagnostic(validation)
                  if c["session"] == "alcove-a" and c["side"] == -1)
spec, policy = active_policy.build(
    "Active", plan["benchmark"]["policies"], seed,
    model=frozen["model"], timers=frozen["timers"],
)
arrival = active_engine.simulate(case, "return", spec, policy)
departure = active_engine.simulate(case, "departure", spec, policy)
events = active_engine.compare(arrival, departure)
assert events["decision_frame"] == 105
assert arrival["frames"][45]["decision"] == departure["frames"][45]["decision"]
assert active_engine.audit(departure)["swept_frame"] == 54
```

The [pair comparison](robodatakit/pair_observe.py) locates the first different public observation and the first call whose input windows differ. The active engine also checks the intermediate predictions and turn requests before that call. A model that secretly carries the preceding episode into the next one could otherwise turn before the observations diverge.

## Measure what each decision changes

The [panel builder](robodatakit/active_plan.py) assigns four new sessions to validation. Each uses a path on which the person briefly pauses. The robot sees both starting sides, three screen durations and three History checkpoints trained with seeds 28, 29 and 30. This yields $4\times2\times3\times3=72$ paired cases per policy. Within each case the return and departure share the same initial conditions.

The primary comparison holds steering fixed and assigns zero inference delay. Color and depth arrive together, with a transport delay of either 0 or 60 milliseconds depending on the session. The [analysis](robodatakit/active_analysis.py) records three separate events.

1. A **clean arrival** requires six distinct close measurements on one track during an approach. Each must correspond to the correct person at a true distance of $1.10\pm0.10$ metres. Any approach to the other person disqualifies the episode.
2. A **timely search** requires a heading change of at least 0.05 radians within a continuous untracked search by four seconds after departure. The clock starts when the person leaves. For a missing sweep, the latency calculation charges the remaining episode horizon.
3. An **early search** starts on the return before the first public difference between the two futures. **Hold** waits while the established track is missing. A clean Hold arrival in the same case flags an early search that the robot could have avoided on that return.

### Separate timing from direction

An ablation changes one part of the policy and reruns the scene. **Timing only** changes the start rule and leaves direction to the controller. **Direction only** keeps the selected timer's trigger and chooses the sign from the predicted bearing. **Active** changes both. **Masked** removes earlier geometry during a loss, retaining the loss clock and return probability. **GRU** runs Active with the learned lateral velocity.

| Policy | Clean returns | Timely departures | Mean time to sweep | Early searches | Early with clean Hold |
| --- | ---: | ---: | ---: | ---: | ---: |
| History | 51/72 | 72/72 | 3.100 s | 48 | 42 |
| Wait once | 57/72 | 36/72 | 4.100 s | 36 | 30 |
| Hold | 66/72 | 0/72 | No sweep | 0 | 0 |
| Legacy timer | 51/72 | 72/72 | 3.100 s | 48 | 42 |
| Selected timer | 60/72 | 72/72 | 3.100 s | 48 | 42 |
| Timing only | 60/72 | 72/72 | 1.975 s | 72 | 66 |
| Direction only | 66/72 | 72/72 | 3.100 s | 48 | 42 |
| Masked | 60/72 | 72/72 | 3.600 s | 48 | 42 |
| Active | 66/72 | 72/72 | 1.975 s | 72 | 66 |
| GRU | 66/72 | 72/72 | 2.100 s | 72 | 66 |

**Wait once** suppresses History's first search. It misses half the departure deadlines. Hold matches Active on arrivals and misses every deadline. These controls explain why selecting on returns alone would favor a policy that could leave the robot stationary after a departure.

With the selected timer, 36 of 72 departures produce a measurable sweep within three seconds. Active reaches 45 by two seconds and all 72 by three seconds. Direction only preserves the timer's sweep times. All three meet the four-second deadline.

Earlier motion has a cost. Among 72 returns, the fraction with an early scan and a clean Hold arrival rises from 42/72 (58.3%) for Direction only to 66/72 (91.7%) for Active. Across both futures, the mean absolute rotation during untracked searches rises from 0.162 to 0.177 radians per episode. A system that prioritizes fewer early turns can keep the original trigger and still obtain all six extra arrivals on this panel.

### Locate the gains

| Screen duration | Returns per policy | History | Legacy timer | Selected timer | Direction only | Active |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.0 s | 24 | 24 | 24 | 24 | 24 | 24 |
| 3.2 s | 24 | 18 | 18 | 21 | 24 | 24 |
| 4.4 s | 24 | 9 | 9 | 15 | 18 | 18 |

The revised selection adds nine clean arrivals, three in `alcove-b` and six in `alcove-c`. Predicting direction adds six more in `alcove-a`. All six start on the right, where the selected timer reaches 27/36 and Active reaches 33/36. Both reach 33/36 from the left. Across the four sessions the paired changes from the selected timer to Active are +6, 0, 0 and 0. Several checkpoints share the same path, so the four sessions are the units of replication. The evidence for an arrival benefit remains specific to one crossing geometry.

The following code recovers those changes directly from the matched rows. It also checks that Timing only and the selected timer agree on every clean arrival.

```python
import json
from collections import Counter
from pathlib import Path

root = Path("lab34")
pairs = json.loads((root / "pairs.json").read_text())["validation"]
primary = [r for r in pairs if r["controller"] == "fixed" and r["delay"] == "zero"]

def panel(name):
    return {(r["case"], r["seed"]): r for r in primary if r["arm"] == name}

timer, timing, active = map(panel, ("Selected timer", "Timing only", "Active"))
assert timer.keys() == timing.keys() == active.keys()
gains = Counter()
for key, before in timer.items():
    assert before["clean"] == timing[key]["clean"]
    after = active[key]
    gains[after["session"]] += int(after["clean"]) - int(before["clean"])
assert dict(gains) == {"alcove-a": 6, "alcove-b": 0, "alcove-c": 0, "alcove-d": 0}
```

### Check the forecast separately

At the first missing-track call at least one second after a sighting, the scorer compares the estimated lateral sign with the person's displacement over the following second. It skips zero velocities and zero displacements. The simulator supplies the true path only to the scorer. Both estimators predict the correct sign in all 72 scored returns. Mean absolute bearing error falls from 0.1282 radians with the slope to 0.1195 with the GRU. The two policies reach the same people. More accurate angles rarely change a decision that uses only the sign outside a small deadband.

For the probability estimate, each missing-track call during the first gap contributes one forecast $q$ and an eventual return label $y$. The **Brier score** is the mean of $(q-y)^2$. Active scores 0.1263 across 1,140 forecasts. The [report](robodatakit/active_report.py) groups the forecasts into five equal-width intervals and displays the three occupied intervals.

| Predicted probability | Calls | Mean forecast | Fraction from return scenes |
| --- | ---: | ---: | ---: |
| 0–20% | 576 | 12.2% | 0.0% |
| 20–40% | 216 | 30.9% | 33.3% |
| 40–60% | 348 | 48.9% | 48.3% |

The model overestimates the chance of a return in the longest gaps. Departures continue to produce predictions after successful returns have left the sample. Each call has equal weight, so long gaps contribute more observations to this table. The arrival comparison gives each case one vote per checkpoint.

## Change the controller and the inference delay

For a smaller diagnostic panel, keep the longest screen duration and seed 29 in each session and starting direction. The resulting eight pairs per policy allow two complementary experiments.

**Live steering.** Fixed steering and pursuit each run all ten policies. Pursuit adjusts its motion using current measurements. Every new image can change the next decision. Each controller runs with zero inference delay, with the measured delay of each policy and with a common 80-millisecond delay.

The [profiler](robodatakit/active_evidence.py) times each policy on the same 348 development calls, excluding model construction. It rounds the 95th percentile up to whole milliseconds with a minimum of one. All ten policies measured one millisecond after rounding on the reference machine. On the 15 Hz control clock, one millisecond shifts delivery by one frame and 80 milliseconds by two frames.

| Controller | Inference delay | History arrivals | Selected timer arrivals | Active arrivals | Active time to sweep |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed | Zero | 3/8 | 5/8 | 6/8 | 1.975 s |
| Fixed | Measured | 3/8 | 5/8 | 6/8 | 2.167 s |
| Fixed | 80 ms | 4/8 | 5/8 | 6/8 | 2.233 s |
| Pursuit | Zero | 7/8 | 6/8 | 6/8 | 2.725 s |
| Pursuit | Measured | 6/8 | 6/8 | 6/8 | 2.917 s |
| Pursuit | 80 ms | 6/8 | 6/8 | 6/8 | 2.983 s |

The one-arrival advantage over the selected timer under fixed steering disappears under pursuit. History with pursuit and zero delay reaches seven people. A conclusion about memory therefore depends on the controller that executes the requests.

**Fixed requests.** The [replay engine](robodatakit/active_engine.py) sends each recorded activity and turn from fixed steering to pursuit. It compares poses only through the final frame common to both runs. For Active, the 16 replays preserve 232 calls over that common horizon. The mean final separation is 0.057 metres and the mean absolute heading difference is 0.091 radians. This comparison isolates how the controllers execute a given sequence. Only the live experiments above evaluate the policy's response to a new view.

## Trace a result back to its inputs

The study fits the model and ranks the timers before scheduling any validation runs. The 156 development pairs comprise History and twelve timers on twelve cases each. Validation adds 720 primary pairs and 400 additional pairs across five controller and delay combinations. Reusing the eight matched cases from the primary comparison supplies the sixth combination. Together these runs produce **2,552 live episodes** and **160 fixed-request replays**.

| Evidence in `lab34/` | Question it answers |
| --- | --- |
| `plan.json`, `frozen.json` | Which sources, checkpoints, timers and model weights were fixed before validation? |
| `timings.json` | Which policy calls determined the measured delays? |
| `pairs.json`, `traces/` | Which two executions produced a paired outcome? |
| `report.json`, `report.html` | Which sessions, directions and controllers account for a difference? |
| `summary.json`, `receipt.json` | Which fixed-delay results reproduce across machines, and which files belong to this run? |

Use a pair index to inspect the underlying decision. This example continues from the Python block above.

```python
import gzip

row = next(r for r in active.values()
           if r["session"] == "alcove-a" and r["side"] == -1
           and r["clear_frame"] == 96 and r["seed"] == 29)
trace = root / "traces" / f"{row['index']:05d}-return.json.gz"
frames = json.loads(gzip.decompress(trace.read_bytes()))["frames"]
request = frames[45]["decision"]
assert request["memory"]["bearing_rad"] > 0 and request["turn"] == 1
assert frames[54]["pose"][2] - frames[45]["pose"][2] >= 0.05
assert (row["public_frame"], row["decision_frame"]) == (96, 105)
```

The [verifier](robodatakit/active_runs.py) checks the file inventory, refits the development model, recomputes the ranking and reconstructs every call from its recorded inputs. It checks that matched histories yield identical forecasts and commands, integrates the executed motion, rebuilds the controller replays and regenerates both reports. The [portable reference](reference/active.json) covers the fixed-delay results. The measured conditions use the local timing samples saved with each study.

To regenerate every live trajectory and compare its contents with the saved trace, run the following command in the same software environment.

```bash
robodatakit active-verify lab34 --reference reference/active.json --workers 3 --replay
```

A turn can reveal a person in the predicted position. If someone else crosses that path in a similar shirt, how can the robot tell whom it has found? [Identity uncertainty and target re-identification](REID.md) follows that decision from the first candidate match to the next camera view.

[Guide](GUIDE.md) · [Policy search](SEARCH.md) · [Command reference](docs/README.md)
