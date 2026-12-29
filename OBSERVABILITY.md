# RoboDataKit v3.2 · Paired scenes and observability

A person disappears behind a screen at two seconds. In one scene the person keeps walking. In the other the person leaves. The robot waits in both scenes. When does it have enough evidence to act differently?

At four seconds the screen clears. With immediate delivery, the policy sees the difference and changes its decision at four seconds. A **60 millisecond sensor delay** moves the first different observation one frame later. The policy has just made its decision. Its next opportunity comes at **five seconds**.

This chapter follows that second through the simulator. We call two scenes *distinguishable* when the robot receives a different image or tracking state. We then ask whether a policy call receives that difference, whether the policy changes its command and whether the robot moves differently. Each question has a separate measurement.

![Two synchronized robot views at frame 61. The return reveals a blue shirt and the departure leaves the room empty on that side. The difference image highlights 193 pixels.](docs/observability.png)

## Follow one pair

The [walkthrough](examples/README.md#compare-two-futures-behind-the-same-screen) includes the complete reference experiment. For a first replay, run the following commands from the repository root. They require only the included design, policy checkpoints and the benchmark dependencies.

```bash
python -m pip install '.[benchmark]'
robodatakit pair-plan examples/paired.json --output lab32-plan
robodatakit pair-run lab32-plan --benchmark examples/benchmark.json --output lab32-preview
```

Open `lab32-preview/report.html`. Choose **aisle**, **Left**, **Blue**, **Left**, **4.00 s** and **60 ms**. The two panels show the single camera carried by each robot. The third panel marks every pixel where at least one color channel differs. Select **Before the first difference** and advance one frame.

The robot samples its surroundings 15 times per second. Frame numbers start at zero. The policy, **History** trained with seed 29, selects an activity once per second. The controller uses the active activity and the latest tracking state on every frame.

| Frame | Time | Evidence from this pair |
| ---: | ---: | --- |
| 30 | 2.00 s | One target leaves. Both cameras see the same screen. |
| 60 | 4.00 s | The cameras capture the open room. The policy still receives the preceding exposure. Both calls choose `wait`. |
| 61 | 4.07 s | The selected images differ at 193 of 2,304 pixels. Tracking resumes in the return scene. A controller flag changes while both activities remain `wait`. |
| 75 | 5.00 s | The next policy call receives a different history. It chooses `approach` for the return and `wander` for the departure. Both commands take effect immediately. |
| 76 | 5.07 s | The two measured headings first differ. |

Change **Camera delay** to **0 ms**. Observations, calls and activities now diverge at frame 60. The first different pose follows at frame 61. In both configurations the hidden event occurs at frame 30. This distinction matters when assigning a failure to the camera, policy or controller.

## What the earlier audit tells us

The [v3.1 audit](INTEGRITY.md) found decision histories shared across development, validation and test. A repeated history can also be useful *within* an experiment. If two scenes share the entire history up to a choice, a deterministic policy with the same initial state must make the same choice. The experiment can identify the earliest evidence that breaks this symmetry.

The [pilot reader](robodatakit/pair_pilot.py) checks the 360 original exploration records, trace digests, source assignments and checkpoints. Each of 72 blocks fixes a starting distance, side, training seed and policy. Four of its five trials form two matched comparisons. The fifth is a departure with a shorter screen.

| Screen clears | Matched pairs | First different observation | First call with different inputs | Still indistinguishable at the end |
| --- | ---: | --- | --- | ---: |
| 4.40 s | 72 | Frame 66 in 72 pairs | Frame 75 in 72 pairs | 0 |
| 6.40 s | 72 | Frame 96 in 57 pairs | Frame 105 in 57 pairs | 15 |

The fifth trial supplies a **negative control**. Keep the departure fixed and compare the 2.80 and 4.40 second screens. A change in screen appearance alone reveals which trial is running at frame 42. The prefix check rejects all 72 comparisons at that frame, ahead of the declared boundary at frame 66. These comparisons reuse one departure in each block. All 360 trials retain their development role.

This control motivates the design of the new pairs. The screen must follow its own clock, independent of whether the target remains in the room.

## Separate motion from visibility

The [scene generator](robodatakit/pair_world.py) uses the same crossing path in both futures until the departure. Let $t$ denote time in seconds, $s$ the starting side ($+1$ for left and $-1$ for right) and $d$ the starting distance in metres. The normalized crossing time is

$$
u(t) = \min(1,\max(0,(t-0.55)/4.1)).
$$

A target that stays in the room follows $y=s(0.82-1.64p(u))$. The motion family determines progress $p$ and forward position $x$. The other person follows the same [distractor path](robodatakit/identity_scene.py) in every family.

| Motion family | Progress $p(u)$ | Forward position $x$ | Allocation |
| --- | --- | --- | --- |
| Linear | $u$ | $d$ | Development |
| Smooth | $u^2(3-2u)$ | $d$ | Development |
| Pause | $(\min(u,0.4)+\max(0,u-0.6))/0.8$ | $d$ | Validation |
| Arc | $u$ | $d+0.96u(1-u)$ | Reserved test |

The pause introduces a stationary interval in the middle of the crossing. The arc adds up to 0.24 m of forward displacement. Every family shares the same lateral endpoints. In the departure scene the target position becomes absent at $t=2$. In the return scene the target continues along the path throughout the occlusion.

The screen hides actors beyond $x=2.95$ m from frame 30 through the frame immediately before `clear_frame`. The nearer distractor can remain visible. The renderer projects the actors from the robot's current pose and produces a color image, depth and an identity mask. Only the evaluator uses the mask to check identity. The tracker enrolls the person on the requested physical side, so a shirt swap changes appearance without changing the assignment.

### Construct a matched pair

The [planner](robodatakit/pair_plan.py) assigns sessions to partitions before generating variations. It rejects repeated session names, repeated distances and the four historical pilot distances. The [design](examples/paired.json) crosses screen clearing time, sensor delay, physical side, shirt and search direction. A case identifier binds all of these choices. Each case yields two simulations.

The generator derives lighting from the session, exposure seed and capture index. It changes each channel by at most four levels within the tracker's color bins. Both futures receive the same lighting at a given capture, even if they consume different numbers of observations. The fixed controller turns at a signed 0.09 radians per second during search. The turn sign varies independently of the starting side.

Run this example after `pair-plan`. It constructs the pair shown above and checks the event times directly.

```python
from robodatakit.bench_plan import load_plan
from robodatakit.pair_analysis import measure
from robodatakit.pair_plan import load
from robodatakit.pair_world import simulate

cases = load("lab32-plan")["cases"]
case = next(c for c in cases if c["session"] == "aisle"
            and c["side"] == c["turn"] == 1 and c["shirt"] == "blue"
            and c["clear_frame"] == 60 and c["delay_ms"] == 60)
models = load_plan("examples/benchmark.json")["policies"]["baseline"]["models"]
policy = next(m for m in models if m["seed"] == 29)
left = simulate(case, "return", policy)
right = simulate(case, "departure", policy)
row = measure(case, left, right)
assert row["prefix_frames"] == 61 and row["prefix_calls"] == 5
assert row["changed_pixels"] == 193
assert (row["public_frame"], row["decision_frame"], row["pose_frame"]) == (61, 75, 76)
```

Each call to `simulate` creates a fresh camera, tracker, observation history and controller. The [execution loop](robodatakit/bench_engine.py) advances the robot before each exposure and renders the new view. If a different policy turns earlier, its later images change with its pose. The [scene tests](tests/test_pair_world.py) check this property by changing one search action.

## Establish the first observable difference

For each frame $i$, the public observation $O_i$ contains the 48 × 48 color image, the tracked and measured flags, range, bearing and sample time. The instruction stays constant. Target coordinates, true identity, the future label and the episode outcome stay in the evaluator. The **observation prefix** is the sequence shared by the two robots before the first unequal observation.

The [comparison](robodatakit/pair_observe.py) first checks the jobs and reconstructs both sensor schedules. A packet has a capture time and an arrival time. The robot can use it only after delivery and selection by the sensor buffer. With matched 15 Hz streams, no drops and delay $L$ in milliseconds, a frame captured at $c$ first becomes eligible at $c+\lceil 15L/1000\rceil$. The implementation reads the selected packets, so a held frame still refers to its original exposure.

The first possible difference and the first measured difference can be far apart. For a shared horizon of $n$ frames, the observed boundary is

$$
j = \min\{i < n \mid O_i^{\mathrm{return}} \ne O_i^{\mathrm{departure}}\}.
$$

The [index](robodatakit/bench_overlap.py) decodes the image bytes and verifies their digests. The comparison checks images and states separately, records the first changed state fields and counts changed pixels. It rejects a color change before an eligible color capture or a state change before any eligible capture. A [regression test](tests/test_pair_observe.py) changes one pixel at frame 60 while the frame is still in transit.

For a call at frame $k$, the [policy history](robodatakit/memory_replay.py) contains frames $\max(0,k-30)$ through $k$, inclusive. The comparison checks the ordered images, states and timestamps at **actual calls**. A busy worker can skip a call. A short cue can disappear from the window before the next call. An unequal input can still yield the same activity.

| Question | Evidence in `pairs.json` |
| --- | --- |
| When did the physical worlds diverge? | `private_frame` |
| Which open-screen capture was first available? | `eligible_capture_frame` and `eligible_frame` |
| What could the robot distinguish? | `image_frame`, `state_frame`, `public_frame`, `state_delta` and `changed_pixels` |
| How much evidence was identical? | `prefix_frames`, `prefix_calls` and the digest of the shared prefix |
| Which call received different inputs? | `decision_frame` and the two window digests |
| How did the response develop? | `proposal_frame`, `action_frame`, `control_frame` and `pose_frame` |

A different proposal requires a different policy input. A different active activity requires a different proposal. A controller can read a new state between policy calls, and the next pose can reflect the resulting control. The [execution audit](robodatakit/bench_events.py) reconstructs delivery, checks the control and integrates measured motion for each future.

The comparison ends at the shorter trace. If no observation differs by then, the pair is **right-censored**. Its boundary and lag remain `null`. An unexplained difference in termination time before any observable cue fails the check. This prevents an episode boundary from silently revealing the answer.

## Read the coverage matrix

The [reference experiment](reference/observability.json) fixes History and the training seed. The two development sessions start at 3.34 m and 3.62 m. Each session offers 5 clearing times × 2 delays × 2 starting sides × 2 shirts × 2 turns, or 80 possible combinations. The design deliberately omits frame 66 with 60 ms of delay. The eight omitted combinations in each session provide an explicit check on the coverage denominator.

| Screen clears at frame | Sensor delay | First different observation | First different call | Distinguishable pairs | Clean arrivals on return |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 59 | 0 ms | 59 | 60 | 16/16 | 16/16 |
| 59 | 60 ms | 60 | 60 | 16/16 | 16/16 |
| 60 | 0 ms | 60 | 60 | 16/16 | 16/16 |
| 60 | 60 ms | 61 | 75 | 16/16 | 16/16 |
| 61 | 0 ms | 61 | 75 | 16/16 | 12/16 |
| 61 | 60 ms | 62 | 75 | 16/16 | 16/16 |
| 66 | 0 ms | 66 | 75 | 16/16 | 12/16 |
| 66 | 60 ms | — | — | Omitted | — |
| 96 | 0 ms | 96 | 105 | 8/16 | 8/16 |
| 96 | 60 ms | 97 | 105 | 16/16 | 4/16 |

The two frame columns describe pairs with a measured event. A **clean arrival** requires six distinct close readings on the same track, the intended person within 0.10 m of the 1.10 m goal throughout those readings and no approach to the distractor. On departures the robot must turn through at least 0.05 radians in a continuous untracked search by six seconds. The [analysis](robodatakit/pair_analysis.py) computes each endpoint separately.

- **Design coverage** is 144 planned pairs out of 160 possible pairs, or 90%. The matrix counts eight omitted cells across two sessions.
- **Completion** is 144 out of 144 planned pairs. A missing pair has an assigned identifier and no result. An omitted cell has no assignment.
- **Observability** is 136 of 144 completed pairs. In those 136 pairs the policy receives different inputs and changes its proposal. The median interval from observation to call is nine frames, or 0.60 seconds.
- **Execution** yields 116 clean arrivals in the return scenes and 144 timely searches in the departures. A search can start while the target remains hidden.

### Why do eight pairs remain indistinguishable?

All eight occur at frame 96 with immediate sensor delivery and a search turn toward the target's starting side. By then the person has crossed to the other side. The following check uses the scoring mask to count visible target pixels at the first open exposure. It reads the saved return pose for each pair and projects the target independently of the tracker's decision.

```python
from pathlib import Path
from robodatakit.bench_engine import unpack
from robodatakit.pair_plan import read
from robodatakit.pair_world import rig

root = Path("lab32-preview")
by_id = {c["id"]: c for c in cases}
counts = {True: [], False: []}
for r in read(root / "pairs.json"):
    if (r["clear_frame"], r["delay_ms"]) != (96, 0):
        continue
    key = r["id"]
    trace = unpack((root / "traces" / f"{key}-return.json.gz").read_bytes())
    pose = trace["frames"][96]["pose"]
    packet = rig(by_id[key], "return").capture(96, pose)
    counts[r["censored"]].append(int((packet.mask == 1).sum()))

assert counts[True] == [0] * 8
assert len(counts[False]) == 8 and min(counts[False]) > 0
```

The returning person contributes zero visible pixels in all eight censored cases. Reversing the turn gives a visible target in the other eight. Across all clearing times, assigning the turn toward the end of the crossing yields **68/72** clean arrivals. Turning toward the starting side yields **48/72**. These groups describe assigned directions, including trials where the robot never needs to search.

At frame 96 the delayed camera produces more distinguishable pairs and fewer arrivals. Delay affects earlier actions and therefore the pose from which the robot sees the returning target. A useful distinction at the sensor can still leave too little time for a successful approach. The counts describe two development sessions with repeated conditions. They support comparisons within these paths. A claim about new paths needs additional independent sessions.

## Separate measurement error from timing

The optional `--depth` panel asks a related question about the original single-person approach. The [depth experiment](robodatakit/pair_depth.py) holds the path, policy and controller fixed and varies four factors independently. Each switch contributes a value to the row number, called the mask in `summary.json`. The 16 sums identify all combinations.

| Value | Factor | Reference | Intervention |
| ---: | --- | --- | --- |
| 1 | Range bias | 0 | +0.12 m |
| 2 | Depth sampling | 15 Hz | 5 Hz |
| 4 | Color delivery delay | 0 ms | 60 ms |
| 8 | Policy inference | 0 ms | 120 ms |

Rows 0 and 15 reproduce the original `walking-test` and `depth-test` trajectories. The reference reaches a minimum gap of 0.210 m and times out. The combined condition reports a false stop with a minimum gap of 0.671 m. All eight combinations with color delay produce false stops. Two of the other eight do as well.

Depth sampling alone leaves the observed history unchanged on this path. Range bias alone first changes an observation at frame 82. Inference time alone changes the active command at frame 0 and the measured pose at frame 1, even though the proposals agree throughout the shared interval. Each comparison uses the same reference and its own common horizon. The panel remains a development diagnostic on one previously examined path.

## Keep confirmation separate from development

The [v3.1 index](robodatakit/bench_overlap.py) compares observations across datasets. The new study uses it in two directions. **Within a pair**, equal early histories are an experimental control. **Across partitions**, a repeated history can compromise a comparison.

With `--audit lab31`, the [runner](robodatakit/pair_runs.py) verifies the earlier audit, reproduces the pilot comparisons and collects 8,545 window records. It checks 4,060 new development calls against the original training and validation examples, benchmark partitions and exploration trials. Exact matches retain absolute time. A second check subtracts each window's start time and compares relative offsets in nanoseconds. Each query counts at most once per source partition, with exact matches taking priority.

The reference records **zero exact and zero time-shifted matches**. Both checks require identical images and states. Small lighting changes can produce distinct image digests even when the underlying motion looks familiar. This is why source assignment precedes augmentation. The full [integrity study](INTEGRITY.md) also describes how to investigate approximate visual similarity.

### Reserve the test family before selecting a policy

For an independent evaluation, an evaluator runs the planner under a separate account with private storage. The public plan contains only development and validation cases. The evaluator samples two new arc sessions with distinct distances, independent random session identifiers and a private random value. A **commitment** is the digest of the complete private reservation, including the design and generated cases. The evaluator records that digest independently before the researcher selects a policy.

```bash
robodatakit pair-plan examples/paired.json --output lab32-public \
  --reserve "$HOME/lab32-vault"
```

Share only `lab32-public` with the researcher. Keep the vault outside the checkout and every shared artifact directory. The researcher evaluates the same selected checkpoint on development and the held-out pause session. The next commands assume the complete [three-seed audit](INTEGRITY.md#reproduce-the-study) exists at `lab31`.

```bash
robodatakit pair-run lab32-public --benchmark examples/benchmark.json \
  --arm baseline --seed 29 --audit lab31 --output lab32-development
robodatakit pair-run lab32-public --benchmark examples/benchmark.json \
  --arm baseline --seed 29 --split validation --output lab32-validation
```

The evaluator receives both reports and uses the same software environment. Set `PINNED_COMMITMENT` to the digest recorded before selection. The [confirmation command](robodatakit/pair_confirm.py) replays both reports and checks the exact design, policy weights, training seed, partition roles and commitment. For a learned policy, the evaluator supplies the original v3.1 audit and checks its training corpus. The same archive is required whenever either research report includes historical comparisons. The evaluator verifies every archived decision key against this trusted copy before opening the test reservation.

```bash
robodatakit pair-confirm "$HOME/lab32-vault" \
  --commitment "$PINNED_COMMITMENT" \
  --development lab32-development --validation lab32-validation --audit lab31
```

The evaluator records the selection with exclusive file creation before running the reserved cases. All traces, identifiers and detailed matches remain in the vault. The release check compares reserved calls with both research partitions and the archived history. Any exact or time-shifted repeat of an informative 31-frame window suppresses the performance summary. A window with one unchanging image and no track or measurement throughout contributes to the match count and carries too little information to block release.

A successful run returns aggregate counts only. The lock applies to that vault and persists after interruption. The evaluator controls access, keeps one authoritative copy and preserves the lock. A local rehearsal under one account exercises the protocol. Independent confirmation requires the separate access boundary. The public reference and continuous integration jobs use development data exclusively for this study.

## Verify and reuse the evidence

With the full `lab31` audit and `lab32-plan` available, reproduce the public scorecard in a fresh directory.

```bash
robodatakit pair-run lab32-plan --benchmark examples/benchmark.json \
  --audit lab31 --depth --output lab32
robodatakit pair-verify lab32 --reference reference/observability.json
```

| File in `lab32` | Use |
| --- | --- |
| `report.html` | Replay both views offline, jump between events and inspect the coverage and depth panels. |
| `config.json` and `traces/` | Identify the policy and reconstruct both closed loops for each planned case. |
| `pairs.json` | Inspect one row per pair, including the common horizon, prefix digest, first differences and both outcomes. |
| `coverage.json` | Find missing identifiers, per-session counts and all 80 condition cells. |
| `history.json.gz` | Recheck the historical window keys and pilot results when an audit was supplied. |
| `summary.json` and `receipt.json` | Compare the portable measures and check the archived file digests. |

The two checks answer different questions. In the historical `side-step` scene, rendering on Linux and macOS changed a single color channel by one level at one pixel of frame 91. That pixel occurs in six calls at frame 105 across the two policies and three seeds. The file receipt binds every historical key to its original archive. The portable scorecard binds the verified [v3.1 results](reference/integrity.json), population size and measured overlaps. Each run still compares its images exactly, including the single-pixel prefix test.

`pair-verify` checks the receipt, regenerates the planned cases, validates each assigned job and reconstructs the event times, outcomes and coverage from saved observations. Add `--audit lab31` to recheck the historical snapshot against its source. Add `--replay` in the original runtime to render every frame again and compare the entire execution. The [weekly benchmark](.github/workflows/benchmark.yml) runs this stronger check. The [regression tests](tests/test_pair_runs.py) also exercise rewritten receipts, mixed simulation revisions and repeated use of a reservation.

The robot must often decide whether to turn before the next image arrives. [Policy search under a fixed budget](SEARCH.md) varies the wait before that turn and measures the consequences in both futures.

[Evaluation integrity](INTEGRITY.md) · [Command reference](docs/README.md) · [Examples](examples/README.md) · [Guide](GUIDE.md)
