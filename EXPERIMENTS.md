# RoboDataKit v1.8 · Can we train the same policy twice?

The [streaming experiment](STREAMING.md) follows 24 decisions from four recordings into a training loop. Now imagine opening a model registry and finding two versions of the same reaching policy. Version 2 ends training with a lower loss. Did it see different images? Did it take more steps? Can we recover the exact weights by running the experiment again?

We can answer all three questions by following one change. We increase the learning rate from 0.001 to 0.005, keep the training decisions and their order fixed, then repeat the second run from its initial seed. The two original runs produce two registered policies. The independent replay gives us a way to check the second one.

![Loss over five epochs for two learning rates. Replay matches all five losses and the final weights at 0.005.](reference/experiment-loss.svg)

## 1. Run the complete experiment locally

A **run** is one execution of training. An **experiment** groups runs that address a common question. MLflow stores their measurements and maintains a registry of named, numbered models. Weights & Biases (W&B) records the same measurements and associates each run with its input and output files. We will first use both on one machine.

From the repository root, use a fresh Python 3.12 environment on macOS or Linux. The example creates all input recordings, uses one central processing unit (CPU) thread for training and keeps W&B offline. It requires no service account. Choose an unused directory each time.

```bash
python -m pip install ".[convert,streaming,experiments]"
python examples/experiment_lab.py lab18
```

Open `lab18/comparison/index.html`. The first two curves show what changes when the optimizer takes a different step size. A third curve lies directly on top of the second. The table identifies both runs even where the lines overlap.

| Run | Learning rate | Updates | Final training loss | Registered version |
|---|---:|---:|---:|---|
| Baseline | 0.001 | 30 | 0.821522 | `ReachPolicy/1` |
| Candidate | 0.005 | 30 | 0.053712 | `ReachPolicy/2` |
| Independent replay | 0.005 | 30 | 0.053712 | Local verification only |

The [recorded results](reference/experiment-lab.json) come from one Apple Silicon host with PyTorch 2.8.0, MLflow 3.19.0 and W&B 0.32.0. The [lab](examples/experiment_lab.py) checks both registered models against the native PyTorch policy on four decisions. In this run the maximum absolute prediction difference was zero for each version. The lab also checks that the replay matches the candidate. It never requires a particular learning rate to win.

## 2. Specify what changes and what stays fixed

A **hyperparameter** is a setting chosen before training. The learning rate controls the scale of each optimizer update. The batch size determines how many decisions contribute to it. Model **weights** are the values the optimizer learns during those updates. Keeping these concepts separate lets us describe an experiment before we know its outcome.

Each of the four synthetic demonstrations contains six decisions, with a state history of length two, synchronized side and top views, and at most four target actions per decision. The lab uses a multilayer perceptron (`mlp`) with the shared camera encoder from [v1.7](STREAMING.md). It fixes the AdamW optimizer, a gradient norm limit of 1, batch size 4, seed 17 and a five-epoch budget. One epoch visits 24 decisions in six batches, so both runs make 30 updates.

To repeat the comparison manually, use the stream that the lab leaves in `lab18/train`. The following commands write to a separate registry and new run folders. Keep the shell open for subsequent examples.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MLFLOW_DISABLE_TELEMETRY=true WANDB_MODE=offline
train_reach_experiment() {
  robodatakit stream-train lab18/train --experiment reach-study \
    --run-name "$1" --model mlp --device cpu --seed 17 --epochs 5 \
    --batch-size 4 --workers 0 --shuffle 128 --lr "$2" \
    --mlflow lab18/manual/store --wandb offline --model-name ReachPolicy \
    --output "lab18/manual/$1"
}
train_reach_experiment baseline 0.001
train_reach_experiment candidate 0.005
```

The labels help a reader navigate the report. The trainer records the **resolved** settings, including defaults. Changing a label leaves the training recipe unchanged. Changing the learning rate changes the recipe. The [command parser](robodatakit/experiment_cli.py) also lets you choose where the evidence goes.

| Options added to `stream-train` | Result |
|---|---|
| No tracking options | The existing training report and checkpoint |
| `--experiment reach-study` | A local experiment record and tracking status |
| Add `--mlflow DIR` | A local MLflow run, dataset input, metrics and artifacts |
| Add `--model-name ReachPolicy` with MLflow | A numbered model that accepts raw observations |
| Add `--wandb offline` | A local W&B event log and artifact records |
| Add `--wandb online` in a separately configured online run | A hosted run and versioned artifacts in the selected workspace |

The two tracking services are independent. A local record and its comparison work with the streaming dependencies alone. The `experiments` extra supplies the two service libraries.

## 3. Trace a prediction back to its inputs

The collection identifier from [batch conversion](INFRASTRUCTURE.md) tells us which recordings entered the collection. The stream identifier adds the training split, observation history, action horizon, channel statistics and ordered shard contents. A change to the horizon can therefore change the stream while leaving the collection untouched.

[The experiment record](robodatakit/experiment_record.py) adds a training recipe. It uses SHA-256, a function that maps a sequence of bytes to a fixed-length digest. The recipe digest covers the two data identifiers, resolved parameters, parent checkpoint digest if present, runtime information and a digest of the training sources. The source digest covers the policy heads, trainer, loader and shard reader. It works in a package installation as well as in a repository checkout.

| Identity | Question it answers | What happens on an exact replay? |
|---|---|---|
| `run_id` | Which execution wrote this evidence? | A new identifier |
| `version` and `stream_id` | Which recordings and training windows did it read? | Both match |
| `recipe` | Did it use the same recorded settings, code and environment? | Matches |
| `checkpoint_sha256` | Are these the exact bytes of the saved training checkpoint? | Can differ because the checkpoint includes elapsed times |
| `weights_sha256` | Do all named tensors in the model state have the same values? | Matches |
| MLflow model version | Which registered inference package should a client load? | Replay creates no additional version |

The model digest is independent of how PyTorch serializes a checkpoint. `weights_sha256` visits tensor names in sorted order, writes each name, shape, data type and byte length, then hashes the contiguous values on the CPU. This includes persistent model buffers. The recorded candidate and replay have different checkpoint digests and the same weights digest, beginning with `6f20ac153e6a`.

Each successful tracked run leaves a small set of files. `report.json` holds the model schema, normalization statistics and complete epoch history. `latest.pt` holds the policy and optimizer state needed to continue training. `experiment.json` binds both to the recipe and records their digests. `tracking.json` records the delivery status and the identifiers returned by each service. Keeping delivery information separate allows the same experiment record to travel with both model artifacts.

```python
from pathlib import Path
from robodatakit.experiment_record import load_experiment

candidate = load_experiment(Path("lab18/candidate"))
print(candidate["stream_id"], candidate["params"]["lr"])
print(candidate["recipe"], candidate["weights_sha256"])
```

`load_experiment` checks the record, report and checkpoint before comparison. These checks detect accidental changes. Keep the original records and executable model packages in a trusted location.

## 4. Record the training signal once per epoch

The model predicts normalized action sequences. Near an episode boundary, a decision can have fewer valid targets. The [masked objective](robodatakit/bc_models.py) averages squared error over the valid action coordinates of each decision for the model in this experiment. The trainer averages these decision losses over the epoch. If rank r processes nᵣ decisions and accumulates loss Sᵣ, the epoch loss is

$$
L = \frac{\sum_r S_r}{\sum_r n_r}.
$$

For a distributed run with 14 and 10 decisions, the two local means therefore have weights 14/24 and 10/24. This preserves the contribution of the last partial batch. The [trainer](robodatakit/stream_train.py) also hashes the ordered list of indices in each batch. Brackets retain batch boundaries. Each rank contributes one digest per tracked epoch. Two runs that visit the same number of decisions in different orders can now be distinguished.

Only rank 0, the first training process, opens tracking sessions. Once the ranks agree on the epoch totals, it saves the checkpoint and report, then sends the same five measurements to each service through [the experiment coordinator](robodatakit/experiment.py).

| Metric | Unit and interpretation |
|---|---|
| `loss` | Mean decision loss during the epoch |
| `steps` | Synchronized parameter updates in the epoch |
| `samples` | Decisions processed across all ranks |
| `seconds` | Elapsed training time on the slowest rank |
| `samples_per_second` | Global decisions divided by that elapsed time |

The epoch number is the logging step, starting at 1. Service calls happen after timing the epoch. A resumed run retains its earlier local history and sends only newly completed epochs to its new tracking sessions. A tracking failure marks the local receipt as failed and closes open sessions. A checkpoint already written remains available. Inspect the receipt and each service before retrying because a completed registration can survive a later delivery failure.

## 5. Inspect an MLflow run and load its model version

[The MLflow adapter](robodatakit/experiment_mlflow.py) opens an explicit local client. SQLite stores searchable parameters, tags, dataset inputs and metric histories in `lab18/mlflow/mlflow.db`. The adjacent `artifacts` directory stores files. Keep the directory in its original location because MLflow records absolute artifact locations.

The adapter calls `log_batch` for parameters and metrics and `log_inputs` for the training stream. The dataset digest field holds a shortened identifier. The dataset source and `robodatakit.stream_id` tag retain the full value. [MLflow tracking](https://mlflow.org/docs/latest/ml/tracking/tracking-api/) distinguishes the fixed parameters of a run from the metrics recorded at successive steps.

Use the registry as the starting point. The following snippet resolves version 2, follows its originating run and reads the training curve. It also retrieves the input stream identifier, which is useful when several experiments share the same model name.

```python
from pathlib import Path
from mlflow import MlflowClient

uri = f"sqlite:///{Path('lab18/mlflow/mlflow.db').resolve()}"
client = MlflowClient(tracking_uri=uri, registry_uri=uri)
entry = client.get_model_version("ReachPolicy", "2")
run = client.get_run(entry.run_id)
print(run.data.params["lr"], run.data.tags["robodatakit.stream_id"])
curve = client.get_metric_history(entry.run_id, "loss")
print(sorted((point.step, point.value) for point in curve))
```

A registered name groups successive policies. A numbered version selects one particular package. With `--model-name`, the adapter verifies the checkpoint, saves the inference weights, training statistics, schema and model code, then calls `create_model_version` with the originating run identifier. [MLflow Model Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow/) also supports movable aliases. Record the numeric version whenever an evaluation needs to remain reproducible after an alias changes.

The [inference adapter](robodatakit/mlflow_policy.py) accepts raw joint values and optional camera images. It normalizes the state, runs the frozen policy in evaluation mode and maps the predictions back to command units. The lab's [MLflow Python model](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html) expects two joint observations and two cameras per decision. Use a real batch to check that contract.

```python
from pathlib import Path
import mlflow
import numpy as np
from robodatakit.streaming import make_loader

uri = f"sqlite:///{Path('lab18/mlflow/mlflow.db').resolve()}"
mlflow.set_tracking_uri(uri)
mlflow.set_registry_uri(uri)
policy = mlflow.pyfunc.load_model("models:/ReachPolicy/2")
loader = make_loader("lab18/train", batch_size=4, shuffle=0)
batch = next(iter(loader))
stats = loader.dataset.manifest["stats"]
state = batch["state"].numpy() * np.asarray(stats["q_std"]) + np.asarray(stats["q_mean"])
inputs = {"state": state.astype("float32"), "rgb": batch["rgb"].numpy()}
actions = policy.predict(inputs)
assert actions.shape == (4, 4, 2)
```

Here the axes are decision, future command and joint. Each image batch has shape `[4, 2, 3, 48, 64]` in side and top camera order. A state-only package accepts just `state`. The [registry tests](tests/test_experiment_mlflow.py) remove the trainer's checkpoint before loading the saved policy to check that serving can use the registered copy independently.

## 6. Follow the same run in Weights & Biases

[W&B experiment tracking](https://docs.coreweave.com/products/wandb/track) organizes runs within a project. [The adapter](robodatakit/experiment_wandb.py) uses the experiment name as the project, the local run identifier as the W&B run identifier and the resolved settings as the run configuration. It calls `run.log` once per completed epoch with the same global metrics as MLflow.

An **artifact** is a set of files with a name, a type and metadata. The input artifact holds `wandb-input.json`, which records the collection and stream identifiers. This makes it possible to trace a training run without copying the camera archives into the experiment tracker. The output artifact holds `experiment.json`, `report.json` and `latest.pt`. Its metadata includes the recipe and both model digests.

Inspect what the offline example actually produced.

```python
from pathlib import Path
import json

folder = Path("lab18/candidate")
receipt = json.loads((folder / "tracking.json").read_text())
tracking = receipt["backends"]["wandb"]
print(tracking["mode"], tracking["dataset"], tracking["artifact"])
print(tracking["alias"], tracking["digest"])
print(list((folder / "wandb").glob("offline-run-*/run-*.wandb")))
```

Offline mode writes a native event log and queues both artifacts. The receipt records a local artifact digest and a run-specific alias. Keep the run directory and its files intact if you later choose to synchronize them. A hosted registry version exists only after the service creates it.

For an online experiment, use a separate shell with an authenticated W&B account. Set `WANDB_TEAM` to your team and `REGISTRY` to the short name of an existing registry that accepts model artifacts. The following command **uploads the run, its configuration, input identifiers, training report and checkpoint** to that workspace. The local lab and automated tests never run it.

```bash
robodatakit stream-train lab18/train --experiment reach-study --run-name hosted \
  --device cpu --model mlp --epochs 5 --seed 17 --batch-size 4 --lr 0.005 \
  --wandb online --wandb-entity "$WANDB_TEAM" --wandb-registry "$REGISTRY" \
  --model-name ReachPolicy --output lab18/hosted
```

Online, `run.use_artifact` establishes the input relationship. The adapter logs the output artifact, waits for the service to commit it, then uses [`run.link_artifact`](https://docs.coreweave.com/products/registry/link_version) to link that exact version into `wandb-registry-<registry>/ReachPolicy`. The project's artifact version and the registry collection's version can differ. `tracking.json` retains both. The [tests](tests/test_experiment_wandb.py) inspect the real offline event log and use a test double for hosted calls.

## 7. Compare runs that answer the same question

Return to the manual runs from section 2. The comparison accepts local folders in the order you want to inspect them. It verifies each record and writes a self-contained HTML page and a machine-readable JSON file.

```bash
robodatakit experiment-compare lab18/manual/baseline lab18/manual/candidate \
  --output lab18/manual/comparison
```

[The comparison module](robodatakit/experiment_compare.py) groups runs by collection, stream, model architecture, number of epochs, training source and parent checkpoint. Each group has its own plot and baseline. For instance, a diffusion policy learns to predict a denoising target. Its loss has a different interpretation from the squared command error of the reaching policy. The report gives these models separate groups.

Within each group the first run sets the reference. The signed difference equals the final loss of each subsequent run minus the reference loss. The candidate's difference here is approximately −0.76781. Throughput equals the total number of decisions divided by the sum of epoch durations. This accounts for epochs of different lengths. Resumed histories include the work performed before the restart.

Open **Which settings changed?** and check that the only varying parameter is `lr`. Expand **Runtime environment** and **Data and model lineage** to verify the environment and the stream. A common group makes the measurements interpretable. Attributing a change to one factor still requires keeping the other factors fixed.

This experiment measures fitting on one small training stream at one seed. To estimate the effect on grasp success, use the [paired evaluation design](STUDY.md) with independent seeds, held-out scenes and repeated trials.

## 8. Reproduce the result from its starting point

A model reload tests whether a particular package can predict. A training replay tests whether the recorded procedure can produce the same parameters again. Run the candidate's training from the original seed in a fresh directory.

```bash
robodatakit experiment-reproduce lab18/manual/candidate --stream lab18/train \
  --output lab18/manual/replay
```

[The replay implementation](robodatakit/experiment_record.py) verifies the original evidence, checks the source digest and process count, and passes the pinned stream identifier to the loader. It reconstructs the training arguments from the record. A fresh local run captures the result without contacting either experiment service. When the stream lives on [Amazon S3](STREAMING.md), supply its prefix as `--stream` and provide read access to the original objects.

Open `lab18/manual/replay/reproduction.json`. The four checks isolate different reasons for disagreement.

| Check | Evidence compared | First place to investigate a mismatch |
|---|---|---|
| `recipe` | Data, parameters, runtime, code and parent | Python and library versions, device and thread settings |
| `sampling` | Per-rank batch order digests, counts and update counts | Shard assignment, shuffling and worker layout |
| `losses` | Every recorded epoch loss, with exact equality | Numerical kernels and stochastic operations |
| `weights` | Names, shapes, types and values of the final model tensors | The parameter updates and saved state |

The command exits with code 0 for an exact match and 1 for a completed replay with differences. A rejected input such as a changed stream or a missing parent stops the run with code 2. The report includes the maximum absolute loss difference. A changed runtime can affect numerical results even with the same seed, as described in [PyTorch's reproducibility guidance](https://docs.pytorch.org/docs/2.8/notes/randomness.html).

### Continue from an earlier checkpoint

To study a restart, extend the candidate to seven total epochs using the same sampler and optimizer settings. Then repeat the extension using the **same starting checkpoint**.

```bash
robodatakit stream-train lab18/train --device cpu --seed 17 --model mlp \
  --batch-size 4 --lr 0.005 --epochs 7 --experiment reach-study \
  --resume lab18/manual/candidate/latest.pt --output lab18/manual/extended
robodatakit experiment-reproduce lab18/manual/extended --stream lab18/train \
  --resume lab18/manual/candidate/latest.pt --output lab18/manual/extended-replay
```

The child run stores the digest of the file it reads at the start of epoch 6. The replay checks that digest before loading any optimizer state. Both runs inherit the first five epochs and train through epochs 6 and 7. For a distributed run, use the [same launcher and process count](STREAMING.md) for training and replay. The [two-process test](tests/test_experiment.py) verifies that rank 0 records one global history and that the repeated run reproduces both ranks' input order.

We can now read version 2 in either direction. Starting at the registry, we can recover its run, data and learning curve. Starting at the recorded stream, we can train the policy again and check the resulting tensors against the registered version's fingerprint.

A client sees the policy through its predictions. Can we still recover those predictions after converting the model and sending images over a network? [Policy deployment](DEPLOYMENT.md) tests both versions on the same observations and measures the cost of each request.

[Guide](GUIDE.md) · [Streaming and distributed training](STREAMING.md) · [Roadmap](ROADMAP.md)
