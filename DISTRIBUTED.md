# RoboDataKit v1.6 · Can another machine finish the same dataset?

A worker finishes two recordings and leaves the cluster. Its disk goes with it. The next worker has never seen either camera stream. What evidence would let it reuse those conversions and still deliver the exact dataset a training run expects?

The [local batch example](INFRASTRUCTURE.md) answered that question on one disk. Each converted recording has a **receipt** linking its inputs and conversion settings to a verified output. Here we move the evidence to shared storage. The worker can change, the grouping of recordings can change and even the process coordinating the run can change. We test the result by comparing the full dataset version with an independent local conversion.

## 1. Replace a worker and compare the two versions

[Ray](https://docs.ray.io/en/latest/core/starting-ray.html) runs Python functions on available machines. Amazon Simple Storage Service (S3) provides named objects that each machine can read. The [lab](examples/ray_lab.py) runs Ray locally and uses Moto to emulate S3 on the loopback interface. It needs no cloud account. Use a fresh Python 3.12 environment on macOS or Linux and run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install ".[convert,distributed,emulator]"
python examples/ray_lab.py lab16
robodatakit batch-verify lab16/restored
```

The lab generates eight recordings in Hierarchical Data Format version 5 (HDF5). Each has 24 commands and two camera views. It starts one Ray head node to coordinate work and a second node to execute it. The first run handles two recordings and stops before publishing. The lab removes that compute node, adds two replacements and starts a new driver process. The driver is the program that submits tasks to Ray.

The second run schedules one recording at a time. It verifies two receipts and converts six recordings. It then restores the collection from S3 to `lab16/restored` and repeats the entire conversion locally in `lab16/local`. The temporary cluster and S3 server shut down when the lab exits. Both local stores remain available.

```python
from robodatakit.batch_store import load_version

local = load_version("lab16/local", verify=True)
restored = load_version("lab16/restored", verify=True)
assert local == restored
assert sum(r["frames"] for r in restored["recordings"]) == 192
assert sum(r["images"] for r in restored["recordings"]) == 384
print(restored["version"])
```

A new worker can reproduce the two views for each decision only if it knows which recordings and which alignment rule the driver selected. That evidence begins with the input snapshot.

## 2. Freeze the inputs before assigning work

A path such as `arm-000000.h5` has meaning on the original machine. A **snapshot** gives the file a content identity and preserves its role in the plan. [`stage_plan`](robodatakit/distributed.py) reads the same sorted [batch plan](INFRASTRUCTURE.md) as the local converter. It fingerprints the files, uploads each distinct payload and verifies the stored copy. It rechecks the plan and all input fingerprints before committing the snapshot.

The first entry in the generated plan connects a recording to the JSON file that maps its fields.

```json
{
  "id": "arm-000000",
  "source": "arm-000000.h5",
  "mapping": "arm-000000.json"
}
```

A fingerprint records the total byte count and a SHA-256 content digest. For a directory, the digest also binds each relative file name. [`S3Store`](robodatakit/s3_store.py) packs a file or directory as an uncompressed ZIP archive. It streams file data in blocks and uses multipart uploads from 8 MiB. On download it checks the member names, types and sizes, reconstructs the files in private scratch space and recomputes the original fingerprint. Each worker needs disk space for archives, extracted inputs and conversion outputs.

The bucket prefix is the shared root. Only the first two rows are needed to start a fresh conversion.

| Object under the prefix | Question it answers |
|---|---|
| `inputs/<snapshot>.json` | Which plan and source fingerprints did the driver freeze? |
| `blobs/<digest>` | Where can a worker retrieve this input or output? |
| `cache/<key>.json` | Has this exact conversion already produced a verified result? |
| `versions/<version>.json` | Which verified results belong to the complete, ordered collection? |
| `CURRENT` | Which complete version should an unpinned reader open? |
| `runs/<run>.json` | Which nodes handled the recordings, and what did they retry? |

A snapshot can outlive its source directory. The [integration test](tests/test_distributed_integration.py) moves that directory away before scheduling the first task. S3 supplies every input the workers need.

## 3. Move the same experiment to a cluster

Use a trusted private Ray cluster and a dedicated prefix in an existing S3 bucket. Install the same project revision, Python patch version, architecture, operating system and conversion dependencies on each node. The worker compares its conversion recipe with the driver's before opening a recording. For a cluster, install `".[convert,distributed]"` and any readers required by the plan. The [interoperability chapter](INTEROP.md) covers the optional ROS 2 and reinforcement learning dataset readers.

Ray 2.61 uses [token authentication](https://docs.ray.io/en/latest/core/internals/token-authentication.html). Provision the same private token file on the head, workers and driver through your deployment system. Point `RAY_AUTH_TOKEN_PATH` at that file on each host. Keep tokens and cloud credentials outside the repository, the plan and Ray task arguments. Each process obtains its own S3 client through the standard AWS credential chain.

If the cluster is already running, use its head address. To start a new private cluster, run the first command on the head. Set `RAY_HEAD` to the head's private address including port 6379 on each compute host and on the driver. Run the second command once per compute host.

```bash
ray start --head --port=6379 --num-cpus=0 --include-dashboard=false
```

```bash
ray start --address="$RAY_HEAD" --num-cpus=4
```

The service must support [S3 conditional writes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html). Scope reads and writes to the chosen prefix. Workers need object reads and writes, plus permission to abort failed multipart uploads. Allow bucket listing for the relevant keys so [missing objects return a distinct response](https://docs.aws.amazon.com/AmazonS3/latest/API/API_GetObject.html). A permission error stops the operation. For a compatible service, configure `AWS_ENDPOINT_URL_S3` with a reachable endpoint on all hosts before starting Ray.

Set `STORE` to a dedicated URI of the form `s3://bucket/prefix`. On the machine holding the original plan, stage it once and retain the printed ID. In this example the driver has the input directory from the lab.

```bash
SNAPSHOT=$(robodatakit s3-stage lab16/input/plan.json --store "$STORE")
printf '%s\n' "$SNAPSHOT" > lab16/snapshot.txt
robodatakit ray-batch "$SNAPSHOT" --store "$STORE" --address "$RAY_HEAD" \
  --max-in-flight 4 --shard-size 2 --max-shards 1 > lab16/partial.json
```

With eight recordings, the first task finishes two and reports `paused`. A new driver can now use the saved ID and the same prefix. Dropping `--max-shards` submits the whole snapshot. Keeping that limit would process the same leading group again.

```bash
SNAPSHOT=$(cat lab16/snapshot.txt)
robodatakit ray-batch "$SNAPSHOT" --store "$STORE" --address "$RAY_HEAD" \
  --max-in-flight 4 --shard-size 1 --task-retries 2 --retries 2 \
  --backoff 0.25 --progress-timeout 600 > lab16/complete.json
```

### How Ray chooses the next task

A **shard** groups recordings for one remote call. For $N$ recordings and shard size $B$, the driver submits $\lceil N/B \rceil$ tasks per full pass. The first pass converts or reuses outputs. The second verifies the results before publication. Inside each task the worker processes recordings in order. Each recording has its own checkpoint.

The following excerpt illustrates [`_schedule`](robodatakit/distributed.py). A reference represents a pending result. Whenever one becomes ready, the driver accepts that shard and refills the queue.

```python
def completed_shards(ray, task, shards, limit):
    pending = []
    for shard in shards:
        if len(pending) == limit:
            ready, pending = ray.wait(pending, num_returns=1)
            yield ray.get(ready[0])
        pending.append(task.remote(shard))
    while pending:
        ready, pending = ray.wait(pending, num_returns=1)
        yield ray.get(ready[0])
```

The implementation passes compact input descriptors to Ray. Image bytes move between S3 and worker scratch space. [`ray.wait`](https://docs.ray.io/en/latest/core/patterns/limit-pending-tasks.html) bounds outstanding task references. The plan, completed job summaries and manifest still grow with the number of recordings.

Each task requests one logical CPU. Ray's [`SPREAD` strategy](https://docs.ray.io/en/latest/core/scheduling/index.html) favors different available nodes. Four outstanding tasks can run concurrently only when sufficient capacity exists. Smaller shards help when recording durations vary. Larger shards reduce scheduling overhead. Sorting results by recording ID removes completion order from the dataset identity.

## 4. Recover one recording at a time

Suppose the worker dies halfway through a shard. Ray can replay that shard on another node. The first question for the replacement is whether a specific conversion has already succeeded.

[`_key`](robodatakit/distributed.py) combines the plan entry, its input fingerprints and the conversion recipe. The recipe includes the alignment policy, conversion code and relevant runtime versions. You can reconstruct a key from the restored collection without contacting the cluster.

```python
from robodatakit.batch_store import digest, load_version

version = load_version("lab16/restored", verify=True)
record = version["recordings"][0]
entry = {k: record[k] for k in ("id", "source", "mapping") if k in record}
request = dict(recording=entry, inputs=record["inputs"], recipe=version["recipe"])
assert digest(request) == record["key"]
```

[`_cached`](robodatakit/distributed.py) validates the receipt, checks its relationship to the requested recording and reads back the output to verify its fingerprint. A successful check avoids downloading the raw inputs and repeating the conversion. A changed source or mapping gives the affected entry a new key after staging. Changing the alignment policy changes the recipe for every entry. Worker count, node identity and shard size stay outside the key.

On a miss the worker downloads the pinned sources and calls the [local conversion path](robodatakit/batch.py). That path reopens the export and compares timestamps, boundaries, numeric values and selected camera pixels. The worker uploads the output, verifies its stored bytes and conditionally writes a receipt. An interruption between upload and receipt creation can cost another conversion. A retry after receipt creation can reuse the output even if the driver never received the return value.

### Two retry budgets

| Event | Unit of recovery | Outcome |
|---|---|---|
| A transfer times out or S3 requests a slower rate | One recording | Retry after increasing delays. Keep earlier successful receipts. |
| A required field is absent | One recording | Record the data error immediately. Let other recordings finish. Stage the corrected plan. |
| A worker exits during a task | One shard | Ray reschedules the task within its system retry budget. The replacement checks every receipt. |
| No shard completes within the optional progress timeout | Driver | Request cancellation of outstanding tasks. Restore capacity and resubmit the same snapshot. |
| The driver itself stops | New driver | Use the same snapshot and prefix. Rebuild the queue from the plan. |

[`_attempt`](robodatakit/distributed.py) retries transient errors after $d_i = \min(30, b\,2^i)$ seconds. With `--backoff 0.25 --retries 2` the worker waits 0.25 and 0.50 seconds before the two extra attempts. The same policy applies to each final verification. Workers use one S3 client attempt per request to keep the application budget explicit. Driver operations use the SDK's standard policy with up to three attempts.

Ray handles [worker loss](https://docs.ray.io/en/latest/core/fault-tolerance/tasks.html) under `--task-retries`. Application exceptions do not trigger automatic whole-shard retries. The run report counts recording retries observed in returned tasks. A worker that dies cannot return its private attempt history. Inspect Ray task events for system retries.

The [worker-loss test](tests/test_distributed_integration.py) exits a disposable process immediately after its first receipt in a four-recording shard. With one Ray retry, the replacement reports `[true, false, false, false]` for cache hits and reproduces the local version. This test exercises a failure inside a task. The opening lab replaces a node between driver invocations. Both rely on the same receipt.

## 5. Publish one complete version

The driver checks the returned IDs, fingerprints and conversion keys against the plan. It then schedules a second pass over the stored outputs. This catches an early result damaged while later shards were still running. When every check succeeds, the driver hashes the ordered manifest and creates `versions/<version>.json`. The manifest uses the [local collection format](robodatakit/batch_store.py), so transport details cannot change its identity.

Two drivers might have read the same earlier version. At the start of the run each reads `CURRENT` and its entity tag (ETag) in a single request. The ETag is the storage service's condition for a later write. The SHA-256 fingerprint independently verifies the recording bytes.

| State when the driver started | Condition for updating `CURRENT` |
|---|---|
| No version existed | `If-None-Match: *` requires the pointer still to be absent. |
| A version existed | `If-Match` requires the observed ETag still to match. |
| Another writer won the race | Accept an identical selected version. Report a conflict if the selected version differs. |

[`compare_and_set`](robodatakit/s3_store.py) also protects receipt creation and repair. Two workers may compute the same recording. If their results disagree, a stale writer cannot silently replace the other receipt. This allows repeated execution while preserving a single selected result.

The command returns `0` for a completed request, including a deliberate pause, `1` for recording failures and `2` for an incomplete driver operation. A failed recording leaves the previous selection intact. If report upload fails after publication, the command returns the version with a warning. After an ambiguous network failure, read the selected version before deciding whether to resubmit.

Pin the ID from the successful run so that a subsequent publication cannot redirect a training job. The following commands restore a new local store. They require access to the stored outputs and manifest. The original cameras, plan and cache receipts can be offline.

```bash
VERSION=$(python -c 'import json; r=json.load(open("lab16/complete.json")); assert r["status"]=="published"; print(r["version"])')
robodatakit s3-verify "$STORE" --version "$VERSION"
robodatakit s3-fetch "$STORE" --version "$VERSION" --output lab16/pinned
robodatakit batch-verify lab16/pinned
```

[`fetch_version`](robodatakit/distributed.py) reconstructs a local store in a temporary sibling directory. It verifies the stored objects and checks the newly computed version before moving that directory into place. Each recording remains an independent export. The collection manifest provides its identity and location.

## 6. Measure useful work and recovery cost

A fast run can mean that several nodes converted recordings in parallel or that most conversions had already finished. The [benchmark](examples/benchmark_distributed.py) separates those cases. To reproduce the reference experiment, choose a fresh directory and run the lab with the following options.

```bash
python examples/ray_lab.py lab16/measure --recordings 64 --frames 48 --benchmark
```

The [reference results](reference/distributed-benchmark.json) cover 64 synthetic two-camera episodes, 3,072 commands and 6,144 selected 64 × 48 images. The source HDF5 files occupy 108.42 MiB. One macOS machine hosted a Ray head with zero task CPUs, two compute nodes with two logical CPUs each and Moto on loopback. Both compute nodes processed recordings in every parallel trial. The serial condition also allowed either node to work, with only one outstanding task at a time.

Each repetition uses fresh prefixes for serial conversion, parallel conversion and recovery. After a warm-up, the runner alternates the order of the first two conditions. The recovery trial processes 32 single-recording shards, resumes with two recordings per shard and then reuses the complete cache. All twelve complete runs across three repetitions produced the same independently verified version.

| Condition | Outstanding task limit | Reused | Newly converted | Median wall time | New recordings per second |
|---|---:|---:|---:|---:|---:|
| Fresh serial run | 1 | 0 | 64 | 5.630 s | 11.37 |
| Fresh parallel run | 4 | 0 | 64 | 1.781 s | 35.94 |
| First half only | 4 | 0 | 32 | 0.817 s | 39.17 |
| Resume the full plan | 4 | 32 | 32 | 1.065 s | 30.05 |
| Reuse all outputs | 4 | 64 | 0 | 0.465 s | 0.00 |

The ratio of median fresh times is $5.630 / 1.781 = 3.16$. Four outstanding tasks improved throughput on this host. The median of the per-run 95th percentiles of recording service time rose from 106 to 126 milliseconds. More recordings finished per second even though some individual recordings took longer.

Wall time covers the distributed call, including verification, publication where applicable and the run report. It excludes cluster startup, input staging and a separate independent verification. Staging itself took a median of 2.084 seconds across nine measured uploads. The resume row starts when the new call begins. The prefix and resume rows together describe the work on both sides of the interruption.

For $E$ completed episodes, $N$ completed recordings, $H$ verified hits and elapsed time $T$, the report distinguishes $E/T$ from $(N-H)/T$. The first measures how many episodes the run accounts for. The second measures fresh conversions. Revalidating all 64 cached recordings took 0.465 seconds and produced zero new conversions.

To measure the effect of a real network, repeat the comparison against a dedicated prefix from a driver on the target cluster. Set `BENCH_STORE` to a disposable S3 prefix. The runner retains its objects under a unique child prefix. Budget for the warm-up and three fresh stores per repetition.

```bash
python examples/benchmark_distributed.py lab16/measure/input/plan.json \
  --store "$BENCH_STORE" --address "$RAY_HEAD" --storage-label "Amazon S3" \
  --max-in-flight 4 --shard-size 2 --repeats 3 --output lab16/cluster.json
```

Keep the input snapshot, recipe and shard size fixed when varying concurrency. Compare measured node participation, new conversions per second, tail latency and transfer costs. The local experiment isolates scheduling and verification on one host. A deployment measurement must include its actual network, storage service and camera resolutions.

The two recordings from the opening example survive the loss of their worker because each has independently verifiable evidence. The complete version carries that evidence into a training run, where the observations behind a result can be identified and checked again.

What happens when a training process reaches the end of its share of the data before its peers? [Streaming and distributed training](STREAMING.md) follows one command across a shard boundary and into a synchronized update.

[Guide](GUIDE.md) · [Local batch processing](INFRASTRUCTURE.md) · [Roadmap](ROADMAP.md)
