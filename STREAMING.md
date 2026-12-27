# RoboDataKit v1.7 · Which training process sees the last command?

A robot issues six commands while two cameras watch its arm. At the fifth command, a policy that predicts four actions has only two recorded targets left. The sixth command belongs to the same motion, even if it lands in another file. The first command of the next recording belongs to a different motion, even if it lands in the same file.

The [previous chapter](DISTRIBUTED.md) establishes which recordings belong to a dataset version. Training adds a second question. **Can several processes read that version in parallel, visit each decision once and give the last decision its intended weight?** We can answer it with four recordings, five files and two processes. We then use the same reader to measure the cost of fetching images from shared storage.

## 1. Follow 24 decisions through one epoch

An **epoch** is one complete pass over the training decisions. A **shard** is an archive of consecutive decisions. A **rank** identifies one training process in a group. In the first experiment each rank trains a copy of the same policy on the central processing unit (CPU). A separate loader process prepares its next batch.

Run the example from the repository root with Python 3.12 on macOS or Linux. Moto provides an isolated server on the local machine that implements the Amazon Simple Storage Service (S3) requests used in the example. The script supplies temporary test credentials and stops the server on exit. Use a fresh output directory for each experiment.

```bash
python -m pip install ".[convert,streaming,emulator]"
python examples/stream_lab.py lab17 --recordings 4 --frames 6 --shard-size 5
```

The [experiment](examples/stream_lab.py) converts the recordings, packs their training decisions, publishes the shards, then starts two PyTorch processes. It disables shuffling so that we can predict which decisions they receive. Decision numbers start at zero and the ranges below include both endpoints.

| Shard | Decisions | Rank | Episode boundary |
|---|---|---:|---|
| 0 | 0–4 | 0 | Recording 0 continues in shard 1 |
| 1 | 5–9 | 1 | Recording 1 starts at 6 |
| 2 | 10–14 | 0 | Recording 2 starts at 12 |
| 3 | 15–19 | 1 | Recording 3 starts at 18 |
| 4 | 20–23 | 0 | Recording 3 ends at 23 |

Open `lab17/two-ranks/report.json`. The first entry in `history` records `samples_per_rank` of `[14, 10]`. At four decisions per process per batch, rank 0 takes four steps and rank 1 supplies data for three. Both processes perform all four parameter updates. To see why the final update is valid, first inspect what each process reads.

## 2. Put the episode boundary inside each sample

The example leaves a local collection in `lab17/local`. The following command builds a second copy of its stream with an explicit history and prediction horizon. The **history** counts measured states through the current decision. The **horizon** counts commands starting at that decision.

```bash
robodatakit stream-pack lab17/local --images --history 2 --horizon 4 \
  --shard-size 5 --output lab17/repacked
```

[The packer](robodatakit/stream_pack.py) resolves the collection version once, verifies each recording and reads its `train` episode range. Use `--version` with a full collection identifier to select an earlier version. Packing visits one recording at a time. Its working set includes the recording's numeric tables, active camera frames, the current sample and the growing shard index. Reserve local output space for the entire packed stream. Uncompressed images can be considerably larger than the source video.

For decision `t` in an episode of length `L`, the packer takes states at `max(0, t−1)` and `t`. It copies `min(4, L−t)` real actions and fills the remaining positions with zeros. A Boolean mask distinguishes a measured zero from an absent target. The packer finishes this operation before writing the sample, so decision 4 already contains the command at decision 5.

| Decision | History indices | Target indices | Valid mask |
|---:|---|---|---|
| 4 | 3, 4 | 4, 5, pad, pad | 1 1 0 0 |
| 5 | 4, 5 | 5, pad, pad, pad | 1 0 0 0 |
| 6 | 6, 6 | 6, 7, 8, 9 | 1 1 1 1 |

With `--images`, the packer reads the current red, green and blue (RGB) frame from every camera in sorted name order. The example has one earlier frame at −30 milliseconds and a closer, later frame at +20 milliseconds. [Causal alignment](CONVERSION.md) selects the earlier frame. The packer checks state and image acquisition times against the decision time and checks integer nanoseconds when [robot message headers](INTEROP.md) survive conversion. It also checks channel names, units, image sizes and the control schema across training recordings. Omit `--images` for a state-only stream.

[WebDataset](https://github.com/webdataset/webdataset) groups files with a common key inside a sequential tape archive (TAR). Each decision has a 12-digit key. In shard 0, `000000000004.json` records the recording, original episode and frame, task and clocks. The adjacent `.state.npy`, `.action.npy`, `.valid.npy` and optional `.rgb.npy` members contain NumPy arrays. Grouping these members lets the reader reconstruct a decision in one sequential pass.

The packer computes each channel's population mean and standard deviation over **distinct training rows**. An action can occur in four overlapping targets but contributes only once to the statistics. A scale below `1e-7` becomes one. The reader subtracts the mean, divides by the scale and resets masked actions to zero. This keeps the statistics independent of window overlap, padding and held-out episodes.

## 3. Inspect a batch before starting a model

The local `manifest.json` binds the source version, schema, statistics, ordered sample ranges and archive digests to a stream identifier. Changing the horizon can preserve the source version while changing the stream identifier. This distinction lets a checkpoint specify exactly which windows it used.

```python
from robodatakit.streaming import make_loader

loader = make_loader("lab17/repacked", batch_size=8, shuffle=0)
batch = next(iter(loader))
print(batch["index"].tolist())
print(batch["valid"][4:7].int().tolist())
print(batch["metadata"][5]["source_frame"])
print(tuple(batch["rgb"].shape))
```

The indices run from 0 to 7, the three masks match the preceding table and the source frame is 5. This batch crosses a shard boundary. The two images for each decision have 48 rows and 64 columns.

| Batch field | Shape in this example | Meaning |
|---|---|---|
| `index` | `[8]` | Unique decision number within this stream |
| `state` | `[8, 2, 2]` | Two normalized observations of two joints |
| `action` | `[8, 4, 2]` | Four normalized commands for two joints |
| `valid` | `[8, 4]` | Target positions that enter the loss |
| `rgb` | `[8, 2, 3, 48, 64]` | Current side and top views, stored as unsigned bytes |
| `metadata` | List of eight records | Provenance and clocks kept on the host |

[The reader](robodatakit/streaming.py) checks the manifest identity and consecutive ranges, verifies each archive and groups its members by key. It rejects missing decisions, nonfinite values, unexpected tensor shapes and masks that return to a valid target after padding. NumPy loads the arrays with object deserialization disabled.

## 4. Divide the work before opening a shard

PyTorch gives each worker a copy of an [iterable dataset](https://docs.pytorch.org/docs/2.8/data.html). If every copy starts at shard 0, two workers can train on the same observations. `assigned_shards` first makes the same permutation on every process using the seed and epoch. It takes every R-th shard for one of R ranks, then every W-th shard of that rank for one of W workers.

```python
from robodatakit.streaming import assigned_shards

for rank in range(2):
    for worker in range(2):
        print(rank, worker, assigned_shards(
            range(5), rank=rank, world_size=2, worker=worker,
            workers=2, seed=0, epoch=0, shuffle=0,
        ))
```

Rank 0 gives its workers `[0, 4]` and `[2]`. Rank 1 gives them `[1]` and `[3]`. Each position in the shared permutation has exactly one owner. Additional workers can receive empty lists. The reader preserves the last partial batch from each worker. Changing the worker count can therefore change batch boundaries even when the set of decisions stays fixed.

The `--shuffle` setting controls two sources of randomness. Zero disables randomization. Parallel workers can still interleave batches. Use one rank with `--workers 0 --shuffle 0` for strict global order. One permutes shards alone. A larger value also sets a per-worker buffer of decoded decisions. Each new decision replaces a randomly selected entry, which the worker emits. At the end it shuffles and drains the buffer. This gives nearby samples a chance to separate while bounding memory. Rebuild the loader for each zero-based epoch with the same seed to reproduce the sequence for a fixed process layout.

## 5. Overlap reads with training

A loader with `--workers 0` reads on the training process. With `--workers 2 --prefetch 2`, [PyTorch DataLoader](https://docs.pytorch.org/docs/2.8/data.html) can queue up to four batches per rank. Workers open archives, validate samples and assemble batches while the trainer works on the preceding batch. CUDA, NVIDIA's platform for computing on graphics processing units (GPUs), also lets the trainer request pinned host memory and nonblocking device copies. The actual overlap depends on the hardware and the training workload.

For W workers, prefetch depth P, batch size B and shuffle buffer K, budget roughly W × (P × B + K) decoded samples per rank, plus active batches, process memory and transfer buffers. With two workers, depth two, batches of 16 and a buffer of 16, the estimate is 96 samples. Two 48 × 64 RGB views consume 18,432 bytes per sample, or about 1.69 MiB of image data across those 96 samples. Two 720 × 1,280 views raise the same estimate to about 506 MiB. Multiply by local rank count before choosing a queue depth.

Use a guarded entry point such as `if __name__ == "__main__":` in scripts that start workers. The loader uses fresh Python processes so each worker opens its own files and storage clients.

## 6. Read a pinned version from S3

A remote collection and a training stream have different access patterns. Conversion retrieves a whole recording. Training repeatedly reads consecutive decisions. Pack a published collection once, then let every rank fetch its assigned archives directly from the stream prefix. The [storage adapter](robodatakit/stream_store.py) also accepts a stream packed from a local collection.

Set `COLLECTION` and `STREAM` to separate prefixes in an existing bucket. Set `VERSION` to the full collection identifier from [distributed conversion](DISTRIBUTED.md). Use the standard Amazon Web Services (AWS) credential provider on each host. The publisher needs permission to read and write stream objects. Trainers need read access. This example publishes data to the selected bucket.

```bash
robodatakit stream-pack "$COLLECTION" --version "$VERSION" --images \
  --shard-size 256 --history 2 --horizon 4 --output lab17/cloud
STREAM_ID=$(robodatakit stream-publish lab17/cloud --store "$STREAM")
printf '%s\n' "$STREAM_ID"
```

The publisher checks each local archive and stores it under `shards/<sha256>.tar`, where SHA-256 is the content digest. It checks existing bytes before reuse, uses multipart uploads from 8 MiB and verifies the remote bytes before publishing `manifests/<stream-id>.json`. Share the printed identifier with all ranks. Remote readers require it, so a later publication cannot silently redirect a running experiment.

Each worker stages **one complete archive** before yielding its first decision from that archive. It reads in 1 MiB blocks and checks the byte count and digest. A larger shard spreads request overhead across more decisions but increases first-sample latency, temporary disk space and the work lost on a failed transfer. Choose enough shards to keep all ranks and workers busy. [Amazon S3 performance guidance](https://docs.aws.amazon.com/AmazonS3/latest/userguide/optimizing-performance-guidelines.html) describes how concurrent requests interact with the network path.

| Access event | What the reader does |
|---|---|
| `local` | Verify the local archive and rewind it. |
| `bypass` | Stage in a temporary file when caching is disabled or the archive exceeds the budget. |
| `miss` | Download into a partial file, verify it, then atomically rename it into the cache. |
| `hit` | Recheck cached bytes and update the modification time used for eviction. A corrupt entry triggers a new download. |

Give processes on one host the same local directory and byte budget. The cache uses file locks on Linux and macOS. A digest prefix selects a writer lock. A separate index lock protects renames and least-recently-used eviction. The reader releases both before decoding. An open file remains readable even if another worker evicts its name. The budget covers committed archives. Allow additional disk space for concurrent transfers, open evicted files and interrupted writes. The next writer on the same lock discards a stale partial file.

## 7. Give each decision equal weight within an update

[The training module](robodatakit/stream_train.py) uses the same batch for four [policy heads](robodatakit/bc_models.py). Start with a multilayer perceptron (`mlp`) or a sequence encoder (`transformer`). The Action Chunking Transformer (`act`) learns a distribution over action sequences. The diffusion policy (`diffusion`) learns to remove noise from a sequence conditioned on the observations. With images, a shared convolutional encoder produces 16 features per view. The trainer appends these features to the current state and fills earlier visual slots with zeros. The model receives no future images.

Run the two-process example directly on the local stream. The launcher chooses an available port on the loopback interface. Gloo is the communication library used by the two CPU processes.

```bash
python -m torch.distributed.run --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 \
  --local-addr=127.0.0.1 --nproc-per-node=2 --module robodatakit \
  stream-train lab17/repacked --device cpu --workers 1 --shuffle 0 \
  --batch-size 4 --epochs 1 --output lab17/cpu
```

PyTorch [DistributedDataParallel](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html) (DDP) synchronizes model gradients across ranks. The loader supplies the disjoint inputs. Two different averages matter here.

1. **Within a decision**, the policy averages reconstruction or denoising error over valid action coordinates. A final decision has just one real action. `StreamPolicy.forward` groups decisions with the same valid length, multiplies each group's mean loss by its size and sums those contributions. This gives every decision one vote, including a short final window.
2. **Across ranks**, each rank sums its decision losses into a local value Sᵣ. All ranks add their actual batch sizes to obtain N, the global decision count for this update. DDP averages gradients over R ranks. Each rank therefore differentiates R × Sᵣ / N.

$$
\frac{1}{R}\sum_{r=0}^{R-1}\nabla\left(\frac{R}{N} S_r\right)
= \frac{1}{N}\sum_{r=0}^{R-1}\nabla S_r.
$$

In the opening example, the batch counts are `(4,4)`, `(4,4)`, `(4,2)` and `(2,0)`. On the third step a decision should contribute one sixth of the update. Averaging two local means would give each decision on rank 1 twice the weight of a decision on rank 0. On the fourth step, rank 1 returns a differentiable zero involving every parameter. Both ranks still call the same gradient reductions and optimizer step. The loop stops when the global count reaches zero.

The [distributed tests](tests/test_stream_train.py) compare a deterministic model against the same global batches on one process, including a case where an entire rank owns no shard. An epoch's reported loss divides the sum of decision losses by the total number of decisions. Throughput divides that total by the slowest rank's epoch time.

## 8. Move the same job to several GPUs

On a Linux host with two visible NVIDIA GPUs, install a CUDA-enabled PyTorch build compatible with the host. [The PyTorch launcher](https://docs.pytorch.org/docs/2.8/elastic/run.html) supplies a global rank for shard assignment and a local rank for choosing a device on the host. The trainer binds each process to its local device and uses the NVIDIA Collective Communications Library (NCCL) for gradient exchange.

Use the stream prefix and identifier from section 6. Here the local cache holds up to 8 GiB of committed archives. Each process requests batches of 32 decisions, so a full global batch contains 64 decisions.

```bash
torchrun --standalone --nproc-per-node=2 --module robodatakit \
  stream-train "$STREAM" --stream-id "$STREAM_ID" --model act --device cuda \
  --cache lab17/cache-gpu --cache-bytes 8589934592 --workers 2 --prefetch 2 \
  --batch-size 32 --shuffle 64 --seed 17 --epochs 3 --output lab17/gpu
```

For multiple hosts, run the launcher on each machine with the same `--nnodes`, `--nproc-per-node`, `--rdzv-id`, `--rdzv-backend=c10d` and reachable `--rdzv-endpoint` in place of the single-host rendezvous. Provide the same stream identifier, model and sampling settings to all ranks. Keep the cache on local disk. A shared output path lets every host read the same checkpoint on restart.

Rank 0 writes `report.json` and atomically replaces `latest.pt` after each complete epoch. The checkpoint contains policy and optimizer state, history, source and stream identifiers, channel statistics, model and sampling settings, and world size. A restart repeats any unfinished epoch. The ranks compare their configuration and checkpoint digests before training. Set `--epochs` to the desired **total** and write to a fresh directory.

```bash
torchrun --standalone --nproc-per-node=2 --module robodatakit \
  stream-train "$STREAM" --stream-id "$STREAM_ID" --model act --device cuda \
  --cache lab17/cache-gpu --cache-bytes 8589934592 --workers 2 --prefetch 2 \
  --batch-size 32 --shuffle 64 --seed 17 --epochs 5 \
  --resume lab17/gpu/latest.pt --output lab17/continued
```

This resumes at epoch 4. The [recovery tests](tests/test_stream_train.py) compare model and optimizer state after uninterrupted and resumed CPU training. The GPU commands describe the deployment configuration. The measurements below use one CPU host.

## 9. Measure the time between decisions

If a trainer waits for input, is the cost in opening a shard, fetching its bytes or preparing the next batch? The [benchmark](robodatakit/stream_benchmark.py) separates time to the first batch from later waits. It compares synchronous loading with two worker processes at two queue depths. To reproduce the [recorded experiment](reference/stream-benchmark.json), generate 16 recordings of 48 decisions each.

```bash
python examples/stream_lab.py lab17/measure --benchmark
```

The experiment uses 16 archives totaling 18,186,240 bytes, with two 48 × 64 cameras, batches of 16 and a shuffle buffer of 16. It runs on one Apple Silicon host with Python 3.12.16, PyTorch 2.8.0, WebDataset 1.0.2 and Moto 5.2.7 on loopback. Each setting starts with an empty application cache and immediately repeats the pass with the same directory. The budget fits all archives. Each cold pass records 16 misses and each repeat records 16 verified hits. The operating system and storage server can retain their own caches.

After one warm-up round, the experiment rotates the order of the three settings across three measured rounds. A bit per decision detects duplicates and omissions. Each of the 18 measured epochs visits all 768 decisions exactly once and supplies 2,976 valid action positions. The latter count follows from 16 episodes with 45 full windows and tails of lengths 3, 2 and 1.

| Workers | Batches ahead per worker | Cache | First batch (ms) | Later wait, 95th percentile (ms) | Decisions/s |
|---:|---:|---|---:|---:|---:|
| 0 | 0 | Cold | 19.1 | 12.37 | 2,912 |
| 0 | 0 | Repeat | 9.6 | 3.03 | 6,160 |
| 2 | 1 | Cold | 586.4 | 14.25 | 853 |
| 2 | 1 | Repeat | 487.0 | 3.61 | 1,135 |
| 2 | 2 | Cold | 601.2 | 15.29 | 855 |
| 2 | 2 | Repeat | 471.3 | 3.06 | 1,185 |

Each column reports the median of three per-epoch measurements. The first batch includes manifest loading, worker startup and initial buffer filling. Later waits measure the time spent requesting the next batch, excluding the first and the final exhaustion check. Throughput includes verification, coverage checks and worker shutdown. It measures data delivery alone.

On this small stream, a complete synchronous cold pass takes about 264 ms. Even the fastest median first batch with workers takes 471 ms. Process startup and initial filling consume more time than the entire synchronous pass. Cache reuse raises synchronous throughput by about 2.12 times. Doubling prefetch depth changes cold throughput very little. **Start with zero workers for short local experiments.** Measure again with representative shard sizes, images, network latency and model computation before selecting a production setting.

Use the same comparison on the actual storage path. The benchmark creates temporary subdirectories under `--cache` and removes them after each pair of passes. A repeat can still miss if the working set exceeds the budget. Check `shard_access` in the raw results.

```bash
robodatakit stream-benchmark "$STREAM" --stream-id "$STREAM_ID" \
  --storage-label "Amazon S3" --cache lab17/measure-cache --cache-bytes 8589934592 \
  --workers 2 --prefetch 2 --shuffle 64 --batch-size 32 \
  --warmup 1 --repeats 3 --output lab17/storage.json
```

To measure training scalability, compare `history[].samples_per_second` from `stream-train` on one and two devices. Hold the stream, model, seed, cache starting state and global batch size fixed. Use 64 decisions on one device and 32 per device on two. Repeat each configuration and divide median two-device throughput by median single-device throughput for speedup. Divide that speedup by two for efficiency. Record per-rank counts and steps because uneven tails change the effective batch size. Use [matched evaluation trials](STUDY.md) to measure policy quality separately.

The final command from the first recording now has a continuous history, one valid target, one owner and a defined weight in the optimizer update. Those four facts remain checkable when the next training run reads the recording from a different machine.

An identical stream can still produce two different policies. [Experiments and model versions](EXPERIMENTS.md) changes one learning rate and follows each resulting model back to its data and training decisions.

[Guide](GUIDE.md) · [Distributed conversion](DISTRIBUTED.md) · [Roadmap](ROADMAP.md)
