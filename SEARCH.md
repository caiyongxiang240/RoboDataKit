# RoboDataKit v3.3 · Policy search under a fixed budget

A person walks behind a screen. The robot can wait for another image or start turning to look for them. A long wait can help the robot find someone who returns. What does it cost when that person leaves?

One proposed timer reached the returning person cleanly in **9 of 12** trials. The original policy, History, managed **6 of 12**. In the matching departures, History began a measurable turn on time in **all 12** trials. The proposed timer missed **every** deadline.

The [paired scenes](OBSERVABILITY.md) let us ask both questions about each decision. This study gives a fixed grid, a random sampler and a language model the same number of opportunities to choose a timer. Each proposal must preserve the timely searches that History already makes. We then compare the surviving timers on paths held out from the search.

![The trial inspector shows the three timing parameters, clean arrivals and timely searches alongside the budget spent by each method.](docs/search.png)

## Replay the experiment

Run these commands from the repository root. The [recorded proposals](reference/search-agent.json) let the simulation run offline after installation. Each response belongs to a particular sequence of earlier results. The runner checks that sequence as it proceeds.

```bash
python -m pip install '.[benchmark]'
robodatakit search-plan examples/search.json --benchmark examples/benchmark.json --output lab33-plan
robodatakit search-run lab33-plan --recording reference/search-agent.json --output lab33 --max-slots 2
robodatakit search-run lab33-plan --recording reference/search-agent.json --output lab33
robodatakit search-validate lab33
robodatakit search-verify lab33 --reference reference/search.json
```

The first run stops after two proposals. The next command reads the same directory, verifies its evidence and resumes at the third proposal. Once all seven runs finish, validation compares their finalists in one batch.

Open `lab33/report.html`. Choose restart **97**, **Adaptive**, trial **12**. This is the timer from the opening example. Step back to an eligible trial and compare the two outcomes. Under **Coverage**, select the cell with zero initial waits, one scan and three pauses. This timer eventually won validation. Six searches tried it. Only one advanced it.

## Define what the researcher may change

[AutoResearch](https://github.com/karpathy/autoresearch) gives an agent a fixed time allowance for a training experiment and a written objective. Here the expensive operation is a closed-loop simulation. A robot that stops early uses less time than one that searches until the end. Counting episode opportunities gives both policies the same opportunity to improve.

The [research brief](examples/program.md) describes the goal. The [planner](robodatakit/search_plan.py) fixes the paired scenes, training checkpoints, proposal space and budget. The researcher may choose three integers. The robot still receives only its images, tracking states, timestamps and instruction.

| Parameter | Values | Effect after loss of an established track |
| --- | --- | --- |
| `wait_calls` | 0–4 | Wait before the first scan |
| `scan_calls` | 1–3 | Turn for this many consecutive calls |
| `pause_calls` | 1–3 | Wait between scans |

The [timer](robodatakit/search_policy.py) first asks History for an activity. As long as the person remains in view, History controls the robot. After a loss, History's first `wander` request starts the timer. A new sighting resets it. The timer advances only when a policy call takes place.

Let $k$ count accepted calls from zero at the first search request. For an initial wait $w$, scan length $s$ and pause length $p$, a scan occurs when

$$
k \geq w \quad\text{and}\quad (k-w)\bmod(s+p)<s.
$$

For example, `(1, 2, 1)` produces `wait, wander, wander, wait, wander, wander`. The call rate is one per second. The controller steers 15 times per second. An activity request, its delivery and the resulting turn can therefore occur at different times.

Three shared controls give the search a point of comparison. **History** is the incumbent learned policy. **Corrected** uses the checkpoint trained with reviewed examples. **Wait once** suppresses the first search after a loss, then returns control to History. The latter tests a single extra wait independently of the repeated cycle.

## Price each proposal before seeing the result

One **pair** contains a return and a departure. Both share a motion prefix, a screen schedule and an initial view. The [observation audit](robodatakit/pair_observe.py) checks that the public histories agree until a difference can reach the robot. Each robot then sees the scene from its own pose. A turn can change whether the next image contains useful evidence.

The [design](examples/search.json) supplies two linear and two smooth crossing sessions for development. Each session receives one of four settings. A sign identifies the direction used by the simulator.

| Session | Screen clears | Sensor delay | Starting side | Shirt | Search direction |
| --- | ---: | ---: | ---: | --- | ---: |
| aisle-east | 4.4 s | 0 ms | +1 | Blue | −1 |
| aisle-west | 6.4 s | 60 ms | −1 | Orange | −1 |
| gallery-east | 6.4 s | 0 ms | +1 | Orange | +1 |
| gallery-west | 4.4 s | 60 ms | −1 | Blue | +1 |

Every setting uses checkpoints trained with seeds 28, 29 and 30. Each proposal therefore receives $4 \times 3 \times 2 = 24$ episodes. This compact design compares policies on the same paths. Several scene factors vary together, so a difference between two rows cannot isolate the effect of delay alone.

A **slot** pays for one proposal. Twelve slots give each run 288 episode opportunities. The grid runs once. Random and adaptive search each start afresh three times. Together they receive $7 \times 288 = 2{,}016$ candidate episodes. The shared controls cost a separate 72 episodes.

The runner reserves the slot before obtaining a proposal. An invalid response, a duplicate within a restart or a failed simulation spends that slot. A timer repeated across runs receives its original evidence and consumes the full logical allowance. This rule separates the cost of trying an idea from the cost of recomputing its trajectory.

## Compare three ways to spend twelve slots

The [proposal module](robodatakit/search_proposals.py) defines $5 \times 3 \times 3 = 45$ timers. Every method submits the same JSON fields and passes through the same parser.

- **Grid search** visits the Cartesian product of waits `{0, 1, 2}`, scans `{1, 3}` and pauses `{1, 3}` in order. This design tests both endpoints of each cycle length.
- **Random search** draws a uniform permutation of all 45 timers with a local seeded generator and takes its first twelve entries. The same seed reproduces a prefix even after an interruption.
- **Adaptive search** asks a large language model for one hypothesis, a prediction and a timer. The next request contains aggregate control scores and the outcomes of earlier trials in this restart. The model can change which part of the space it explores after a rejection.

The following code recovers the best validation timer from the eighth random proposal for seed 97.

```python
from robodatakit.search_proposals import fixed, parse

choice = parse(fixed("random", seed=97, slot=8))
assert choice["candidate"] == {"wait_calls": 0, "scan_calls": 1, "pause_calls": 3}
```

### Follow an adaptive restart

The released study collected 36 responses from three fresh OpenAI Codex sessions through separate file exchanges. Each session received its own development feedback. We asked restart 7 to begin by comparing one and two waits with the same scan and pause lengths. Restarts 43 and 97 chose their own starting points. For these sessions the restart numbers identify the histories. The runtime exposed neither a deployment snapshot nor token counts. The [transcript](reference/search-agent.json) preserves the replies and the digest of each request.

| Restart 7 | Timer | Clean arrivals | Timely searches | Pairs with different observations |
| --- | --- | ---: | ---: | ---: |
| Trial 1 | (1, 2, 1) | 6/12 | 6/12 | 9/12 |
| Trial 2 | (2, 2, 1) | 6/12 | 0/12 | 12/12 |
| Trial 3 | (0, 2, 1) | 6/12 | 12/12 | 9/12 |

The second wait made the two futures distinguishable in three more pairs. It provided no additional clean arrivals. The next proposal kept the scan and pause lengths fixed and removed the initial wait. All twelve searches then met the deadline.

The runner uses an allowlist to build each request. It sends counts, rates, latency, transitions, eligibility and reasons. The proposer sees no raw frames, case identifiers, other restarts or validation results. The parser rejects extra keys, duplicate keys, booleans in integer fields and values outside the declared ranges. Hypotheses and predictions remain text throughout the pipeline.

## Measure behavior in the two futures

The [execution audit](robodatakit/bench_events.py) checks the observations, commands and poses before the [scorer](robodatakit/search_policy.py) compares each case and checkpoint with History.

On a return, a **clean arrival** requires a verified stop at the intended person with zero control ticks approaching the distractor. Let $C_{gi}$ indicate this outcome on return $i$ in source session $g$. For $G$ sessions with $n_g$ returns each, the primary score and paired improvement are

$$
R(\theta)=\frac{1}{G}\sum_{g=1}^G\frac{1}{n_g}\sum_{i=1}^{n_g} C_{gi}(\theta),
\qquad \Delta(\theta)=R(\theta)-R(\mathrm{History}).
$$

Each session receives equal weight. Repeated training seeds measure variation on the same source. The public panels have equal session sizes, so the displayed counts also reproduce the score directly.

On a departure, a **timely search** requires an applied `wander` while the track is absent. Within one uninterrupted scan, the absolute change in heading from the start must reach 0.05 radians within four seconds of departure. The departure occurs at frame 30. The deadline is frame 90, inclusive. A stationary robot and an expired request earn no credit. An unresolved search contributes the remaining episode horizon to mean latency.

The scorer rejects any loss of a previously timely search, any new wrong-person or false stop, and any increase in expired commands on a matched future. It checks total time approaching the distractor separately within each motion family. An increase in one family causes rejection even if the total across all families falls.

Among eligible timers, the runner maximizes $R$, then minimizes wrong-person exposure, mean search latency and the number of activity changes, in that order. Each run registers its best eligible timer. A run without one registers History. The progress curve includes the incumbent from the beginning. Validation ranks every finalist and control in the declared order, with History first on an exact tie.

## Explain the selection

The [public scorecard](reference/search.json) records each restart separately. In the table, the three numbers in a timer are wait, scan and pause lengths. The first eligible trial measures how quickly a run finds a timer that passes the constraints.

| Run | Eligible trials | First eligible trial | Computed episodes | Cache hits | Finalist | Clean validation arrivals |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Grid | 4/12 | 1 | 288 | 0 | (0, 3, 3) | 12/24 |
| Random 7 | 3/12 | 5 | 216 | 72 | (0, 3, 1) | 12/24 |
| Random 43 | 3/12 | 1 | 96 | 192 | (0, 3, 1) | 12/24 |
| Random 97 | 3/12 | 4 | 120 | 168 | (0, 1, 3) | **18/24** |
| Adaptive 7 | 9/12 | 3 | 72 | 216 | (0, 3, 3) | 12/24 |
| Adaptive 43 | 9/12 | 1 | 0 | 288 | (0, 3, 3) | 12/24 |
| Adaptive 97 | 9/12 | 1 | 24 | 264 | (0, 3, 3) | 12/24 |

The language model found eligible timers in 27 of 36 attempts. Random search did so in 9 of 36. All seven finalists reached exactly 6 of 12 clean arrivals and 12 of 12 timely searches on development. The difference emerged when the runner broke ties.

The grid and all three adaptive restarts tried both `(0, 1, 3)` and `(0, 3, 3)`. The shorter scan made the futures distinguishable in 12 pairs. The longer scan did so in nine. Both had zero wrong-person exposure and a mean search delay of 3.1 seconds. The longer scan produced **111** changes in activity against **144** for the shorter scan, so all four runs advanced the longer scan.

Random restart 97 retained the shorter scan. Validation introduced two new sessions in which the person paused during the crossing. Each session used all four settings and all three checkpoints, giving 24 pairs. History reached 12 clean arrivals and the shorter scan reached 18. Both met all 24 search deadlines. Corrected and Wait once each reached 15 clean arrivals, but they met only 8 and 12 deadlines respectively.

The following comparison uses the saved measurements to locate the extra arrivals. A missing frame means the robot never received a distinguishing observation during the shared portion of the two trajectories.

```python
import json
from pathlib import Path

batch = json.loads(Path("lab33/validation.json").read_text())
rows = {
    entry["name"]: records
    for entry, records in zip(batch["results"]["results"], batch["records"])
}
gains = []
for old, new in zip(rows["History"], rows["random/97"]):
    assert (old["case"], old["seed"]) == (new["case"], new["seed"])
    if new["clean"] and not old["clean"]:
        gains.append((new["session"], old["public_frame"], new["public_frame"]))

assert gains == [("landing-east", 97, 97)] * 3 + [("landing-west", None, 96)] * 3
```

On the east path, both policies received a different observation at frame 97. Only the shorter scan led to a clean arrival. On the west path, the shorter scan brought the person into view at frame 96 while History never received a distinguishing observation. The same improvement in the score thus reflects two different failures. The [v3.2 frame comparison](OBSERVABILITY.md#follow-one-pair) explains how to separate them.

A method can find many feasible proposals and still discard a useful one during selection. This experiment compares three restarts on the same four development sessions. It supports a follow-up test of the tie-breaking rule on fresh sessions. Counting the 84 proposals as independent evidence of a method advantage would overstate the sample size.

### Account for reuse

The runs covered 34 distinct timers and produced **816** new candidate simulations. The remaining **1,200** episode evaluations reused verified traces. All proposals were valid and complete. The runner evaluated the grid first, followed by the random and adaptive runs in seed order. Cached work therefore depends on execution order. In particular, the second adaptive restart reused all its simulations while still spending twelve slots.

Validation charged ten entries for 48 episodes each. The three controls and three distinct finalist timers required 288 simulations. The remaining 192 evaluations reused them. The report separates these costs from development.

For a separately priced diagnostic, run `python examples/search_domain.py lab33 --output lab33-domain` after selection. The [enumerator](examples/search_domain.py) checks the study, reuses scored development timers and simulates the remaining configurations in a new directory. It cannot submit additional finalists. The diagnostic runs after the decision and has its own budget.

In the released study, the diagnostic reused 816 simulations and added 264, for 1,080 episode evaluations in total. All nine scan and pause combinations produced the same arrival and deadline counts at a given initial wait.

| Initial wait | Timers | Clean arrivals per timer | Timely searches per timer | Eligible timers |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 9 | 6/12 | 12/12 | 9 |
| 1 | 9 | 6/12 | 6/12 | 0 |
| 2 | 9 | 6/12 | 0/12 | 0 |
| 3 | 9 | 9/12 | 0/12 | 0 |
| 4 | 9 | 9/12 | 0/12 | 0 |

Each adaptive restart found all nine eligible timers. The search space itself explains the flat progress curve. Within this domain, the deadline rules out every timer that improves clean arrivals on development.

## Run a new adaptive study

Choose a fresh output directory for each study. Make a copy of the [design](examples/search.json) to change the number of slots or restart seeds. A single restart and twelve slots cost 864 candidate opportunities plus the shared controls. The planner returns a digest that identifies the protocol. A new design needs its own proposals.

### Connect a local model

Start a local chat server that accepts `POST /v1/chat/completions`. Set `MODEL_ID` to the installed model identifier and keep the model weights fixed. This example uses the existing public plan and a separate output directory.

```bash
robodatakit search-run lab33-plan --local-port 8000 --model "$MODEL_ID" \
  --timeout 60 --output lab33-local
```

The [client](robodatakit/search_proposals.py) connects to `127.0.0.1`. It sends the task as a system message and the feedback as JSON, requests up to 256 tokens at temperature 0.7 and supplies the restart number plus the slot number as a seed. The server determines how it uses that seed. A failed request spends the slot. The runner records reported token usage and leaves missing values unknown. Use an operator-controlled local model for this path.

### Isolate an external proposer

A separate process can receive one request at a time through a fresh directory. Give it access only to its own restart directory. Keep the study, checkpoints, raw observations, validation data and test reservation on the evaluator's side.

```bash
robodatakit search-run lab33-plan --exchange search-mailbox \
  --model "$MODEL_ID" --output lab33-agent
```

The command pauses at the first unanswered request. The model reads `search-mailbox/<seed>/<slot>-<digest>.request.json` and publishes a complete reply with the same name ending in `.response.json`. Write the reply to a temporary file and rename it into place. Rerun the command to continue, or use `--wait-seconds 300` with a running worker. The mailbox binds to the study when the shared controls finish.

The report counts active trial time and the recorded proposal duration. An exchange resumed after a pause counts the final polling interval. The published transcript records elapsed time from request publication to reply publication, including coordination overhead. The study used no separately billed inference endpoint. The elapsed-time view describes this particular execution. Use the allocated-episode view for the matched comparison.

## Recover a study and verify its evidence

The [runner](robodatakit/search_runs.py) holds an exclusive local lock. The [journal](robodatakit/search_ledger.py) publishes each event atomically and includes the previous event's digest. The chain begins with the plan, software revision and proposer. A slot has a stable owner such as `adaptive/97/12`. The timer itself has a separate digest, so two runs can share work while retaining separate budgets.

| Last durable event | What happens on restart |
| --- | --- |
| Slot reservation | Continue the same slot with its original charge. |
| Request without a reply | Wait for the same file response. A local request with unknown delivery status becomes a failed proposal to avoid sending it twice. |
| Recorded reply | Parse the recorded bytes and resume the original proposal without contacting the model. |
| Published episode | Verify the job, trace digest and owner. Run the missing future and keep the original charge. |
| Completed result | Reconstruct the measurements, costs and decision before reserving another slot. |
| Frozen finalists | Evaluate the complete list on validation. A committed validation decision closes development. |

The [trace store](robodatakit/search_traces.py) publishes a compressed trajectory and its receipt together by renaming a staging directory. Each job binds the scene, future, checkpoint, timer, sensor timing and simulation revision. A worker that stops between the two futures leaves one usable receipt. A failed candidate retains the cost of any completed work and receives no score.

| File in `lab33` | Purpose |
| --- | --- |
| `study.json` and `transcript.json` | Reconstruct the protocol and replay adaptive responses in a fresh study. |
| `ledger/` and `traces/` | Follow a request through its reply, paired measurements, clock readings and evidence. |
| `finalists.json` and `validation.json` | Check the ordered comparison and the digest of the resulting selection. |
| `report.html` and `report.json` | Inspect every proposal, constraint, budget curve and validation outcome offline. |
| `summary.json` | Compare portable results across fresh runs, excluding machine timings and the private reservation. |

`search-verify` rebuilds the ledger from stored evidence without contacting a model. It checks proposal histories, score rows, cache ownership and saved reports. Add `--replay` to execute the simulations again and compare the full trajectories. Use the original software revision and matching Python, NumPy and Pillow versions when opening a saved study. For a new environment, run the public recipe and compare its output with the portable reference.

## Confirm a frozen selection once

Validation has already influenced the choice of timer. An independent test needs new scenes and an evaluator who can keep them private. The [reservation protocol](OBSERVABILITY.md#keep-confirmation-separate-from-development) assigns two new arc sessions to that evaluator. The public plan includes the commitment to those sessions. The proposer receives only development feedback.

**Before search**, the evaluator runs the following command under a separate account. The evaluator records the printed `commitment` outside the study and shares only `lab33-public`. The private directory stays outside the checkout and all artifact uploads.

```bash
robodatakit search-plan examples/search.json --benchmark examples/benchmark.json \
  --output lab33-public --reserve "$HOME/search-vault"
```

**After search**, the researcher registers every finalist and control together. In this reproducible rehearsal the researcher uses the published transcript. A new experiment can use either live proposal path.

```bash
robodatakit search-run lab33-public --recording reference/search-agent.json --output lab33-study
robodatakit search-validate lab33-study
robodatakit search-verify lab33-study --reference reference/search.json
```

The evaluator records the resulting `selection` digest separately, receives the entire study and supplies the original [v3.1 audit](INTEGRITY.md#reproduce-the-study). Set `PINNED_COMMITMENT` and `PINNED_SELECTION` to the two independently recorded values.

```bash
robodatakit search-confirm lab33-study --vault "$HOME/search-vault" \
  --commitment "$PINNED_COMMITMENT" --selection "$PINNED_SELECTION" --audit lab31
```

The [confirmation runner](robodatakit/search_confirm.py) replays the public trajectories, reconstructs the ordered comparison, verifies both digests and checks the historical training corpus. It then opens the reservation, writes an exclusive selection record and evaluates all entries together. An interruption after that record consumes the reservation. The evaluator keeps one authoritative copy under separate access control.

Before releasing any scores, the evaluator compares the reserved decision histories with all development and validation calls and the historical audit. A repeated informative 31-frame window at the same time or shifted in time suppresses the entire performance table. The evaluator returns aggregate results only. The validation choice stays fixed even if another entry scores higher. A subsequent experiment requires a fresh reservation.

### What the local rehearsal established

We reserved two arc sessions before collecting the proposals and exercised the full procedure under a single local account. The evaluator replayed 1,176 distinct public trajectories and compared 4,212 reserved policy calls with 17,014 public calls and 8,545 historical records. The check found 144 exact matches against each public partition. No match qualified as an informative full window. The same query can match both partitions, so the two counts cannot be added.

| Registered entry | Clean arrivals | Timely searches | Pairs with different observations |
| --- | ---: | ---: | ---: |
| History | 12/24 | 24/24 | 18/24 |
| Corrected | 14/24 | 9/24 | 20/24 |
| Wait once | 12/24 | 12/24 | 24/24 |
| Grid and all three adaptive finalists | 12/24 | 24/24 | 18/24 |
| Random 7 and 43 | 12/24 | 24/24 | 18/24 |
| Random 97, selected before confirmation | 18/24 | 24/24 | 24/24 |

The selected timer reached six more people than History and preserved every timely search in this rehearsal. Both the session count and the access boundary matter. The two arc sessions establish how the protocol behaves locally. An independently administered study requires a separate evaluator and a fresh reservation. The released policy checkpoints remain unchanged.

Two timers can reach the same number of people and still give the robot different opportunities to see a return. [Active perception and policy memory](ACTIVE.md) revisits the choice between those timers. It then tests whether the person’s motion before the interruption can guide the next turn.

[Guide](GUIDE.md) · [Command reference](docs/README.md) · [Research brief](examples/program.md) · [Regression tests](tests/test_search_runs.py)
