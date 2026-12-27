# RoboDataKit v1.5 · Which recordings can a restarted job reuse?

A batch of 256 two-camera recordings stops after seven conversions. The first worker was assigned 16 recordings. Should the next run repeat all 16, skip the entire group or resume at recording eight?

The answer depends on what survived. A recording is reusable when its inputs and conversion settings still match and the stored result passes verification. A directory name or a completed frame counter alone cannot establish that. In a local interruption test, we stopped the process after seven verified results, changed the worker count and group size, and restarted. The new run reused all seven and published the same dataset version as an uninterrupted run.

The [paired grasp study](STUDY.md) showed why this distinction matters. An image that precedes a command by two extra frames can change what a policy learns. Recovery must preserve the relationship between the command and the original image, even when a job moves to another worker.

## 1. Follow one recording through a restart

Run the following commands from the repository root with Python 3.12 on macOS or Linux. The example uses a local filesystem, CPU workers and synthetic recordings. Choose a new `lab15` directory. Subsequent commands deliberately reuse its store.

```bash
python -m pip install ".[convert,performance]"
python examples/make_batch_demo.py lab15/input
robodatakit batch lab15/input/plan.json --store lab15/store \
  --workers 2 --shard-size 2 --max-shards 2
```

The [generator](examples/make_batch_demo.py) creates eight recordings in Hierarchical Data Format version 5 (HDF5). Each contains one 24-step episode. Both cameras supply a frame 30 milliseconds before each command and another 20 milliseconds after it. The default **causal alignment** picks the latest observation already available at the decision time.

A **shard** is a group of recordings assigned to a worker in one operation. The first command processes two shards of two recordings each. The report should show `paused`, four completed recordings and no version. A new store has no `CURRENT` file yet. If it already contained a complete version, readers would still see that version.

Now remove the limit and change the shard size. The scheduler can regroup the work because a **checkpoint** records the verified result of one recording.

```bash
robodatakit batch lab15/input/plan.json --store lab15/store \
  --workers 2 --shard-size 3 > lab15/first.json
robodatakit batch-verify lab15/store
```

The completed run reports four cache hits, eight episodes and 192 decision frames. Each episode contains two selected views per step. The complete collection therefore contains 384 aligned images. The first four recordings already had valid checkpoints. The next four required conversion.

`--max-shards` limits the leading part of a sorted plan for a controlled recovery exercise. Running the same limited command again checks the same prefix. For a normal restart, run the complete plan.

## 2. Split work at a recording boundary

A **recording** is one source accepted by [the conversion layer](CONVERSION.md). It can be a mapped HDF5 file, a native multi-episode HDF5 file, a LeRobot directory or a supported [ROS 2 or RLDS recording](INTEROP.md). Install the corresponding reader dependencies for those last two formats. Batch targets are LeRobot v3 directories or native HDF5 files. Choose a destination different from each source format.

The plan is a JSON file. The following excerpt describes one member of the eight-recording example.

```json
{
  "to": "lerobot",
  "alignment": "causal",
  "recordings": [
    {
      "id": "arm-000000",
      "source": "arm-000000.h5",
      "mapping": "arm-000000.json"
    }
  ]
}
```

Each ID is unique within the collection. Paths are relative to the plan directory. Keep the output store in a separate directory. The loader rejects absolute paths, parent traversal and symbolic links. Native datasets that describe their own schema can omit `mapping`. An optional `max_skew_ms` sets the largest permitted timing difference. Its default is half a control period.

A recording can contain several episodes sharing a task vocabulary, video files or a split definition. Keeping those episodes together lets the existing converter check their boundaries and rebuild valid local indices. Each output stands on its own. The collection manifest links these outputs by stable recording ID. Use the pair of recording ID and local episode number when combining records from several outputs.

### How many shards should a worker receive?

[`read_plan` and `run_batch`](robodatakit/batch.py) sort recordings by ID before grouping them. For $N$ recordings and at most $B$ recordings per shard, the scheduler creates $\lceil N/B \rceil$ shards. The final one may be smaller.

```python
from pathlib import Path
from robodatakit.batch import read_plan

options, rows = read_plan(Path("lab15/input/plan.json"))
size = 3
shards = [rows[i:i + size] for i in range(0, len(rows), size)]
assert [len(group) for group in shards] == [3, 3, 2]
assert [row["id"] for group in shards for row in group] == sorted(r["id"] for r in rows)
```

[`_schedule`](robodatakit/batch.py) sends paths and settings to worker processes. Each worker opens its own files, converts the recordings in one shard sequentially and returns small result records. Video pixels stay in the worker. A slow shard can finish last without changing the order of the manifest.

For $W$ workers the coordinator keeps at most $2W$ submitted shards outstanding. As soon as a worker finishes, the coordinator collects its results and submits more work. This bounds the queue. The plan, compact job summaries and final manifest still grow with the recording count. A large individual recording still needs enough memory for its tables and decoder. If one recording dominates the workload, split it at valid episode boundaries before scheduling.

Small shards reduce idle time when recording lengths vary. Larger shards amortize the cost of submitting work. The next section explains why this performance choice can change between attempts.

## 3. What survives an interruption?

The **store** is the local directory shared by the workers and readers. It separates temporary files, reusable output bytes, conversion receipts and complete collection versions.

```text
store/
├── staging/                   Temporary exports and quarantined damaged objects
├── objects/<digest>/data/     One verified LeRobot output
├── cache/<key>.json           Input identity and output digest for one recording
├── versions/<version>.json    Immutable, ordered collection manifest
├── runs/<run>.json            Attempts, elapsed time and per-recording outcomes
└── CURRENT                    ID of the selected complete version
```

HDF5 exports use `data.h5` in place of the `data` directory. A **digest** is a fixed-length fingerprint of content. [`fingerprint`](robodatakit/batch_store.py) reads files in one-mebibyte blocks and computes a SHA-256 digest for each. It hashes an ordered sequence of relative names, byte lengths and file digests. Renaming a camera file inside a dataset or changing a single image therefore changes the recording fingerprint. Modifying only the file timestamp leaves it intact.

Each job passes through four steps.

1. [`_convert`](robodatakit/batch.py) fingerprints the source and its mapping, then looks for a matching receipt. It verifies the receipt and rehashes the stored output before reusing it.
2. On a miss, [`convert`](robodatakit/conversion.py) writes a temporary export, reopens it and compares the selected source observations with the stored records. The comparison checks numeric values, clocks, episode boundaries and every selected image. The worker checks the input fingerprints again.
3. [`commit_object`](robodatakit/batch_store.py) fingerprints the verified export and moves it into the object directory. It then writes a receipt to a temporary sibling, flushes the file and replaces the final receipt atomically. Only now can another run reuse that recording.
4. After all planned jobs succeed, the coordinator rereads the plan and checks every source and output again. It writes the immutable manifest before replacing `CURRENT`. A partial or failed conversion leaves the previous selection intact.

| Where execution stops | What the next run can trust |
|---|---|
| While writing or reading back a temporary export | The last complete receipt, if its inputs and artifact still match |
| After an object appears but before its receipt is written | The worker repeats the conversion and can reuse identical verified bytes |
| After seven receipts in a 16-recording shard | The seven verified recordings, even when the next run uses four-recording shards |
| After the manifest is written but before `CURRENT` changes | The previous selection remains readable. A rerun can finish publication. |

A local advisory lock admits one coordinator per store. The workers use separate staging directories. Keep source recordings stable during the run. The fingerprint checks detect changes between reads. For actively written recordings, first take a consistent source snapshot. The publication protocol assumes local filesystem locking and atomic rename. Network object stores require their own publication protocol.

## 4. Which failures merit another attempt?

A temporarily busy device can become available again. A missing camera field needs a corrected mapping. Retrying both cases in the same way delays useful diagnostics.

[`_transient` and `_attempt`](robodatakit/batch.py) retry timeouts, interrupted operations, connection errors and selected temporary operating-system errors. The first attempt is always made. With `--retries 2 --backoff 0.25`, a persistent transient error leads to at most three attempts, separated by 0.25 and 0.50 seconds. For retry index $i$ starting at zero, the delay in seconds is

$$
d_i = \min(30, b\,2^i).
$$

Here $b$ is the initial delay. A schema error, a missing file or a failed consistency check is recorded immediately. Other recordings can still finish. Each job records its attempt count, individual errors and delays in `runs/<run>.json`. A successful retry retains its earlier error history.

| Exit code | Meaning | Next action |
|---|---|---|
| `0` | A complete version was published or a requested prefix finished | Check `status` and `version` before training |
| `1` | One or more recording jobs failed | Inspect the failed IDs, repair their inputs and rerun the plan |
| `2` | The coordinator could not complete the operation | Check the plan, store lock, input stability and verification error |

The [regression tests](tests/test_batch.py) inject two temporary failures and check the exact delay sequence. They also exercise retry exhaustion, a missing recording, stale receipts, damaged artifacts and a mapping change while a later recording is being processed.

## 5. Change one mapping and inspect the new version

The **cache key** identifies the work requested for a recording. The **artifact digest** identifies the bytes that actually reached storage. The **version ID** identifies an ordered collection of those results and their provenance. Keeping these identities separate makes it possible to ask why a conversion ran again and whether the resulting data changed.

[`recipe`](robodatakit/batch_store.py) records alignment options, a fingerprint of conversion and batch code, the platform and relevant library versions. The worker combines this information with the recording entry and its input fingerprints.

```python
from pathlib import Path
from robodatakit.batch_store import digest, load_version

store = Path("lab15/store")
snapshot = load_version(store, verify=True)
first = snapshot["recordings"][0]
entry = {k: first[k] for k in ("id", "source", "mapping") if k in first}
key = digest(dict(recipe=snapshot["recipe"], recording=entry, inputs=first["inputs"]))
assert key == first["key"]
```

The worker count, shard size and retry policy affect scheduling. They stay outside the key. A different mapping, a new source path or changed source bytes invalidate the affected recording. A different alignment rule or implementation changes the recipe for every recording. A damaged cached artifact forces a rebuild even if the requested key is unchanged.

Now correct the task description in one **generated** mapping. The original HDF5 recording remains untouched.

```bash
python - <<'PY'
import json
from pathlib import Path
path = Path("lab15/input/arm-000003.json")
mapping = json.loads(path.read_text())
mapping["task"] = "Move the arm to the marked target"
path.write_text(json.dumps(mapping, indent=2) + "\n")
PY
robodatakit batch lab15/input/plan.json --store lab15/store --workers 2 --shard-size 2 > lab15/second.json
first=$(python -c 'import json; print(json.load(open("lab15/first.json"))["version"])')
second=$(python -c 'import json; print(json.load(open("lab15/second.json"))["version"])')
robodatakit batch-diff lab15/store "$first" "$second"
robodatakit batch-verify lab15/store --version "$first"
```

Expect seven hits and one newly converted recording. The comparison lists `arm-000003` under `changed` and reports seven unchanged entries. A manifest comparison checks provenance and content metadata. Use `batch-verify` to read the actual stored bytes.

### Pin the exact input used for training

Resolve the desired version once and record its full ID with the experiment. The following code opens the first version even though a second version now exists. The standard dataset check works on each individual LeRobot output.

```python
import json
from pathlib import Path
from robodatakit import check
from robodatakit.batch_store import load_version, payload

store = Path("lab15/store")
version = json.loads(Path("lab15/first.json").read_text())["version"]
snapshot = load_version(store, version, verify=True)
recording = snapshot["recordings"][3]
path = payload(store, recording["artifact"]["sha256"], snapshot["recipe"]["options"]["to"])
assert recording["id"] == "arm-000003"
assert check(path)["rows_read"] == 24
```

To change the default for future readers, verify and activate a previous version. Both manifests remain available. The last command below restores the corrected version.

```bash
robodatakit batch-select lab15/store "$first"
robodatakit batch-verify lab15/store
robodatakit batch-select lab15/store "$second"
```

## 6. Measure the cost of recovery

A faster conversion is useful only if it produces the same collection. [The benchmark](examples/benchmark_batch.py) runs each condition in a fresh process. It checks the complete version ID across serial, parallel, restarted and cached runs and across repetitions. It independently verifies the stored objects after timing. Different results stop the benchmark before it reports performance.

```bash
python examples/make_batch_demo.py lab15/large --recordings 256 --frames 48
python examples/benchmark_batch.py lab15/large/plan.json \
  --workers 4 --shard-size 4 --repeats 3 --output lab15/measure
```

The [reference measurements](reference/batch-benchmark.json) cover 256 synthetic episodes with 12,288 action rows and 24,576 selected images. The HDF5 inputs occupy 433.69 MiB. Each view is 64 × 48 pixels. The host used an Arm processor with ten logical CPUs, 16 GiB of memory, macOS and Python 3.12. The runner alternated the serial and parallel order. Fresh stores start with no reusable artifacts. The operating system can still cache file reads.

| Condition | Workers | Reused episodes | Median wall time | Episodes accounted for per second | Sampled peak memory |
|---|---:|---:|---:|---:|---:|
| Fresh serial conversion | 1 | 0 | 10.147 s | 25.23 | 149 MiB |
| Fresh parallel conversion | 4 | 0 | 4.260 s | 60.10 | 659 MiB |
| First 32 of 64 shards | 4 | 0 | 2.049 s | 62.47 | 658 MiB |
| Resume after 128 episodes | 4 | 128 | 2.628 s | 97.41 | 659 MiB |
| Verify and reuse all episodes | 4 | 256 | 0.958 s | 267.21 | 310 MiB |

Each cell summarizes three measurements. Wall time includes interpreter startup, worker initialization, input hashing, conversion, validation and publication where applicable. Throughput divides the number of completed episodes, including verified hits, by elapsed time. The prefix row covers 128 episodes. Each other row covers 256. Recovery time starts when the new process launches and excludes the work completed before interruption.

Four workers reduced the median fresh conversion time by a factor of **2.38**. The resume run performed 128 new conversions in 2.628 seconds, about 48.7 new episodes per second including verification of the other 128. The fully cached run performed zero new conversions. Its rate describes how quickly the store can revalidate existing data.

The monitor samples the resident memory of the command and its descendants approximately every 25 milliseconds and retains the largest sum. Shared pages can be counted more than once and short spikes can fall between samples. The table gives the median of these sampled peaks. The four-worker conversion used about 4.4 times the sampled memory of a single worker. On a memory-constrained machine, the smaller worker pool may be preferable.

To choose a configuration for another collection, repeat the comparison on representative episode lengths and camera resolutions. Hold the source snapshot and recipe fixed. Vary worker count first, then shard size. Check version equality before comparing wall time, memory and the 95th percentile of per-recording duration in the run reports.

The seven early recordings in the opening example were useful because each had an independently verifiable result. The version manifest extends that guarantee to the complete collection. A training run can now identify the exact observations it used, and another reader can verify them without repeating every conversion.

The local store survives a process restart. What if the next worker has a different disk? [Distributed processing](DISTRIBUTED.md) follows the same conversion onto replacement nodes.

[Guide](GUIDE.md) · [Paired grasp experiments](STUDY.md) · [Distributed processing](DISTRIBUTED.md)
