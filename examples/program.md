# When should the robot begin searching?

A mobile robot follows a person behind a screen. The person may return or leave. Find a recovery timer that helps the robot reach the returning person without delaying its search for someone who has left.

## What you can change

At each accepted policy call, the robot can wait or turn to search. After the robot loses a track, the first search request starts your timer. The robot waits once for the initial interval, then repeats a scan and a pause. A new sighting resets the timer. Calls are one second apart in this study.

| Key | Allowed integers | Meaning |
| --- | --- | --- |
| `wait_calls` | 0–4 | Calls to wait before the first scan |
| `scan_calls` | 1–3 | Calls to turn during each scan |
| `pause_calls` | 1–3 | Calls to wait between scans |

Return one plain JSON object per request. A hypothesis describes the mechanism. A prediction identifies the expected change in a measured outcome.

```json
{
  "wait_calls": 1,
  "scan_calls": 2,
  "pause_calls": 1,
  "hypothesis": "A brief wait can preserve the last bearing during an interruption.",
  "prediction": "Clean arrivals may increase at the cost of a later first scan."
}
```

## How to spend a restart

Use the shared controls and the results of your own earlier proposals. Each slot costs 24 episodes. Invalid proposals, repeated timers and failed trials consume the same allowance. Each restart begins with an empty history.

Maximize the mean clean arrival rate across development sessions. A clean arrival requires a verified stop at the intended person without approaching the other person. Preserve timely physical searches after departure. Avoid new false stops, wrong-person stops, increased exposure to the wrong person and additional expired commands. Among eligible ties, prefer lower exposure, earlier search and fewer changes in activity, in that order.

Write one reply and wait for the next request. The runner freezes the finalists when all slots are spent. The [study guide](../SEARCH.md) explains how a separate evaluator checks the result.
