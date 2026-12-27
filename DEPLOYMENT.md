# RoboDataKit v1.9 · Does a deployed policy still predict the same actions?

A client sends two joint readings and a synchronized pair of camera images. The policy returns four commands for the shoulder and elbow. If the client sends the top view first and the side view second, should the commands change?

In the [training experiment](EXPERIMENTS.md), the side view always occupies the first image slot. The client knows the cameras by name. To preserve the policy's behavior, the service has to reconstruct the training order before it runs the model. A successful model conversion alone cannot establish that the client receives the right commands.

We can test the entire path with the two registered versions of `ReachPolicy`. Hold the observations fixed, change the execution engine and compare every predicted joint command. Then change the active policy and switch back. The first comparison measures conversion error. The second tests whether requests reach the intended version. Once both checks pass, we can ask where the client spends its time.

## Run the two-camera experiment

Use Python 3.12 from the repository root. The first example generates the observations, trains two policies at different learning rates and registers them in a local MLflow database. If you already have `lab18` from the preceding chapter, keep it in its original location and run only the installation and deployment commands.

```bash
python -m pip install ".[convert,experiments,deploy]"
python examples/experiment_lab.py lab18
python examples/deployment_lab.py lab18 lab19
```

The [deployment example](examples/deployment_lab.py) creates a fresh `lab19` directory. It exports each policy in **Open Neural Network Exchange (ONNX)** format, a graph of operations and learned constants. ONNX Runtime executes that graph on the central processing unit (CPU). The example starts a FastAPI service on a temporary local port, sends real requests and stops the service when the checks finish.

Open `lab19/results.json` or follow the [recorded run](reference/deployment-lab.json). Its `releases` array connects the [two original run identifiers](reference/experiment-lab.json) to the exported files. The `service` section records the transition from version 1 to version 2 and back. The `benchmark` section contains the individual prediction times.

| Check on the same 24 decisions | Version 1 | Version 2 |
|---|---:|---:|
| Action values compared | 192 | 192 |
| Largest absolute error against PyTorch, in radians | 5.96 × 10⁻⁸ | 3.58 × 10⁻⁷ |
| Index of the decision with the largest error, starting at zero | 23 | 0 |

Each decision produces four steps with two joint values each. The comparison covers all eight numbers, including later steps that a controller might replace after the next observation.

## Identify the policy before exporting it

A **registry version** names the trained policy. A **release** identifies a particular executable representation, its input contract and its verification evidence. The same policy can have a CPU release and another release compiled for a particular graphics processing unit (GPU). A client needs the full release identifier to distinguish them.

The following commands repeat the export in a separate directory. Keep the shell variables for the verification and timing commands below.

```bash
export MLFLOW_DISABLE_TELEMETRY=true
store=lab19/manual
one=$(robodatakit deploy-export models:/ReachPolicy/1 \
  --mlflow lab18/mlflow --stream lab18/train --store "$store")
two=$(robodatakit deploy-export models:/ReachPolicy/2 \
  --mlflow lab18/mlflow --stream lab18/train --store "$store")
cat "$store/$two/manifest.json"
```

[`read_source`](robodatakit/deploy_export.py) resolves an explicit number against the local registry. It follows the version to a finished run and checks the source location, dataset identifiers, training recipe, checkpoint and learned weights against the experiment record. It also compares the raw parameters, schema and normalization statistics in the registered policy with the training checkpoint. This catches a registry entry that points to a different policy even if the tensor shapes agree.

A local [stream training](STREAMING.md) folder also works as a source. Pass `lab18/candidate` in place of `models:/ReachPolicy/2` and omit `--mlflow`. A tracked folder carries its experiment record. Earlier stream runs supply `latest.pt` and `report.json`. Verification uses the same source form as export so that a claim about a registered version retains its registry evidence.

## Preserve the computation at the graph boundary

Training uses normalized values. A client measures joint positions and sends pixels. Moving the transformations into the graph gives both execution engines exactly the same interface. The leading dimension represents one request. It stays fixed during export, verification and serving.

| Graph tensor | Type and shape in this experiment | Meaning |
|---|---|---|
| `state` | 32-bit float `[1, 2, 2]` | Two joint vectors, oldest first, in the recorded units |
| `rgb` | Unsigned byte `[1, 2, 3, 48, 64]` | Two views, red/green/blue channels, height and width |
| `noise` | 32-bit float `[1, 4, 2]` | Initial sample for a diffusion policy only |
| `action` | 32-bit float `[1, 4, 2]` | Four future commands in the original action units |

A state-only policy omits `rgb`. Each visual policy uses one current frame per camera. [`StreamPolicy`](robodatakit/stream_train.py) encodes each view into 16 numbers, concatenates the views and attaches those features to the newest state. The older states receive zero image features. Repeating the current frame at every history step would change the input seen by the action predictor.

[`TorchRunner`](robodatakit/deploy_onnx.py) restores the model in evaluation mode. Its reference path runs the original PyTorch policy. Its export path copies the model and expresses the same transformations as graph operations. The following excerpt shows the arithmetic for a raw state `q` and a normalized action prediction `z`. The means and standard deviations come from the pinned training stream.

```python
normalized_state = (q - q_mean) / q_std
normalized_pixels = rgb.float() / 255
action = z * u_std + u_mean
```

The visual encoder normally reduces its final feature map to a two-by-two grid by averaging regions. For an odd height of nine, the top region covers rows 0 through 4 and the bottom region covers rows 4 through 8. Splitting at the middle without the shared row changes both averages. The export wrapper expresses the four regions as fixed slices and means so the graph preserves this overlap.

The action predictor determines which operations follow.

- A multilayer perceptron (`mlp`) or a `transformer` directly predicts the sequence from the fused history.
- The Action Chunking Transformer (`act`) predicts the sequence using a zero latent vector at inference. The training encoder that reads target actions stays outside the graph.
- A diffusion policy (`diffusion`) starts with Gaussian noise. Supplying the same initial noise to both engines separates conversion error from variation between samples.

For diffusion, let `x` be the current noisy action sequence and `v` the velocity predicted by the network at step `t`. The [training model](robodatakit/bc_models.py) stores the signal and noise coefficients `alpha` and `sigma`. The exporter expands the eight denoising steps into the graph. Each step estimates a clean action and a noise component, then combines them at the next noise level.

```python
clean = alpha[t] * x - sigma[t] * v
eps = sigma[t] * x + alpha[t] * v
x = alpha[t - 1] * clean + sigma[t - 1] * eps
```

The [export tests](tests/test_deploy_onnx.py) draw the initial noise and reset the PyTorch generator before calling the original stochastic predictor. This checks the explicit-noise implementation against the training code. The tests exercise all four predictors with and without cameras.

[PyTorch 2.8](https://docs.pytorch.org/docs/2.8/onnx.html) traces the fixed shapes using `dynamo=False` and ONNX operator set 17. A single `policy.onnx` contains the parameters and graph. The exporter restores the attention settings after tracing, runs the [ONNX checker](https://onnx.ai/onnx/api/checker.html) with shape inference and rejects unexpected random operators. A structurally valid graph is now ready for a numerical comparison.

## Decide whether the release can be published

[`observations`](robodatakit/deploy_export.py) opens the exact stream recorded in the checkpoint with shuffling disabled. The loader returns normalized state histories. Multiplying by the training standard deviations and adding the means reconstructs the raw inputs to floating-point precision. Images retain their original bytes. For diffusion, the decision index seeds a separate noise generator. Both runners receive the same arrays.

For each reference action value $a$ and candidate value $b$, the check requires

$$
|b-a| \leq \epsilon_{\mathrm{abs}} + \epsilon_{\mathrm{rel}} |a|.
$$

The absolute term handles commands close to zero. The relative term scales with the reference magnitude. In the 32-bit check, a reference of 0.5 radians allows an error of 0.00006 radians. The [comparison code](robodatakit/deployment.py) computes errors in 64-bit arithmetic and rejects invalid shapes, types or nonfinite values before applying the bound.

| Computation | Absolute tolerance in action units | Relative tolerance |
|---|---:|---:|
| 32-bit floating point (FP32) | 0.00001 | 0.0001 |
| TensorRT with 16-bit floating point (FP16) enabled | 0.002 | 0.01 |

One violation stops publication and identifies the decision, step and joint. The mean absolute error and root mean square error summarize the rest of the distribution. Averages alone could hide a single bad command. These are numerical conversion criteria. The [grasp evaluation](VISION.md) measures physical task outcomes separately.

The exporter writes into a temporary directory. It stores the results, file fingerprints and a synthetic input's PyTorch output in `manifest.json`. A SHA-256 digest of the canonical manifest fields gives the release its identifier. Only after every requested engine passes does the exporter rename the directory into the store. A failed GPU build leaves the previously published releases available.

At startup, [`load_release`](robodatakit/deployment.py) checks the manifest identifier and the selected file's digest. It passes the verified bytes to the runtime, checks the tensor signature and repeats the synthetic prediction. This small check requires no access to the training videos. Use a trusted, read-only store on the inference host and obtain the intended identifier through your deployment process. A digest establishes file identity, while the publisher determines which executable files to trust.

To repeat the full comparison independently, use the original source and stream.

```bash
robodatakit deploy-verify "$store" --version "$two" \
  --source models:/ReachPolicy/2 --mlflow lab18/mlflow \
  --stream lab18/train --samples 24
```

`--samples` limits the prefix of the ordered stream. The report records how many decisions were available. The default of 24 covers this entire example. For a larger stream, increase the limit to cover the intended observations. Verification consumes one decision at a time.

## Choose an execution engine

The same graph can run on different hardware. For a CPU deployment, [`OnnxRunner`](robodatakit/deployment.py) requests the CPU execution provider, sequential scheduling and one thread both within and between operations. [Graph optimization](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html) can precompute constant expressions and fuse compatible operations. We will measure the effect by disabling those optimizations for a second session with the same input graph and [thread settings](https://onnxruntime.ai/docs/performance/tune-performance/threading.html).

On an NVIDIA GPU, TensorRT can compile the graph into a device-specific **engine**. Its builder selects implementations for the operators given the input shapes, precision and available workspace. A larger workspace permits more candidate implementations. The workspace limit applies to temporary execution storage and does not bound the entire process.

### Compile and check an engine on the target GPU

Use a separate environment with a CUDA-enabled PyTorch 2.8 build and TensorRT 10.x matching the host's NVIDIA driver and CUDA software. For example, the package family for CUDA 12 is `tensorrt-cu12`. Follow NVIDIA's [Python API guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/python-api-docs.html) for the installed runtime. Run the two examples on the target host so the local registry points to its own files.

```bash
python -m pip install ".[convert,experiments,deploy]" "tensorrt-cu12>=10,<11"
ROBODATAKIT_TEST_TENSORRT=1 python -m unittest discover -s tests -p test_deploy_tensorrt.py
gpu=$(robodatakit deploy-export models:/ReachPolicy/2 \
  --mlflow lab18/mlflow --stream lab18/train --store lab19/gpu \
  --tensorrt fp32 --workspace-mib 1024)
robodatakit deploy-verify lab19/gpu --version "$gpu" --backend tensorrt \
  --source models:/ReachPolicy/2 --mlflow lab18/mlflow --stream lab18/train
robodatakit deploy-benchmark lab19/gpu --version "$gpu" --backend tensorrt \
  --source models:/ReachPolicy/2 --mlflow lab18/mlflow --stream lab18/train \
  --warmup 10 --iterations 120 > lab19/gpu-times.json
```

[`build_engine`](robodatakit/deploy_tensorrt.py) parses `policy.onnx`, sets the workspace in mebibytes and disables TensorFloat-32 arithmetic for the comparison. Start with `fp32`. Repeat the export with `--tensorrt fp16` to permit lower precision where the GPU supports it. Inputs and returned actions keep the types in the interface table. Each engine must pass its own PyTorch comparison before `policy.plan` is published.

The runner checks the GPU model, compute capability, platform and software versions before deserializing the engine. It validates the names, dimensions, types and memory layout of the tensors, then binds reusable GPU buffers and allocates page-locked host memory for transfers. One request follows this order.

1. Copy the observation into the host buffers and enqueue the transfers to the GPU.
2. Submit inference with `execute_async_v3` on the same CUDA stream, an ordered queue of GPU operations.
3. Enqueue the action transfer back to the host and synchronize that stream.
4. Return an independent copy so the next request can reuse the buffers.

A lock protects the execution context and its buffers. This design measures a complete serial prediction. Timing only the enqueue operation would omit work that continues on the device. The [hardware test](tests/test_deploy_tensorrt.py) exercises a small graph with state, pixels and noise. The export command then checks the actual trained policy. Requesting `tensorrt` requires a compatible engine. Rebuild on the deployment host when the environment changes.

## Send a request and switch the active version

The model interface uses ordered tensors. The service accepts camera names so a client can assemble its message in any key order. [`create_app`](robodatakit/deploy_service.py) loads and tests the initial release before serving requests. A machine that only serves an existing ONNX release can install `.[serve]` and copy the release directory with its manifest.

The next example starts the CPU service in the background from the same shell that holds `one` and `two`. The token exists only for this local exercise. Without `ROBODATAKIT_ADMIN_TOKEN` the service disables switching. Keep the service on the loopback interface for the exercise. The prediction and health routes are open to clients that can reach them.

```bash
export ROBODATAKIT_ADMIN_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export FIRST="$one" SECOND="$two"
robodatakit deploy-serve "$store" --version "$FIRST" --port 8000 &
server_pid=$!
```

Wait for the startup message. Open [the interactive interface](http://127.0.0.1:8000/docs) or run the following client in that shell. To use the verified GPU release instead, start `robodatakit deploy-serve lab19/gpu --version "$gpu" --backend tensorrt` with a free port. A service keeps its chosen backend across version changes.

```bash
python - <<'PY'
import os
import httpx
from robodatakit.deploy_export import observations, read_source

first, second = os.environ["FIRST"], os.environ["SECOND"]
headers = {"Authorization": "Bearer " + os.environ["ROBODATAKIT_ADMIN_TOKEN"]}
saved, _ = read_source("lab18/baseline")
_, inputs = next(observations(saved, "lab18/train", 1))
frames = inputs["rgb"][0].transpose(0, 2, 3, 1)
names = saved["schema"]["cameras"]
views = {name: frame.tolist() for name, frame in zip(names, frames)}
body = {"state": inputs["state"][0].tolist(), "rgb": views}

with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False) as client:
    def predict(version):
        return client.post("/predict", json=dict(body, expected_version=version))

    def switch(current, target):
        change = {"expected_version": current, "version": target}
        return client.post("/switch", json=change, headers=headers).raise_for_status().json()

    health = client.get("/health").raise_for_status().json()
    assert health["version"] == first and health["schema"] == saved["schema"]
    original = predict(first).raise_for_status().json()
    print(switch(first, second))
    assert predict(first).status_code == 409
    print(predict(second).raise_for_status().json()["action"])
    print(switch(second, first))
    assert predict(first).raise_for_status().json() == original
PY
kill "$server_pid"
unset ROBODATAKIT_ADMIN_TOKEN
```

The client changes each image from channel-first storage to rows of pixels. The server validates the set of camera names, looks up the images in training order, restores the channel axis and adds the batch dimension. For a diffusion policy, include `noise` as a matrix with one row per step and one column per action channel. Reuse that matrix to compare two executions. The response contains `version`, `backend` and the action matrix in command units.

### What happens to a prediction during a switch?

A prediction captures a reference to the active policy under a short lock. It releases the lock before inference. An administrator can now request a switch while that prediction completes. The response still names the policy that produced it.

The switch checks the bearer token and expected version, loads the candidate outside the lock and runs its startup checks. The candidate must preserve the complete schema, including camera order, joint names, units, history and horizon. It must also preserve the requirement for explicit noise. The service reacquires the lock and swaps the reference only if the original activation is still current.

Why check the activation object as well as the version string? A slow request might start on version 1 while a second administrator switches to version 2 and back. The string again says version 1. The new activation is a different object, so the slow request receives a conflict. The [concurrency tests](tests/test_deploy_service.py) reproduce this sequence and check in-flight predictions.

| Response | Client action |
|---|---|
| 401 or 403 | Check the administrator token or whether switching is enabled. |
| 404 | Confirm that the requested release exists in this store. |
| 409 | Read `/health` again and check the version and input contract. |
| 422 | Check the observation fields or verify the candidate release offline. |
| 503 | Discard the failed prediction and inspect the running engine. |

Run a single service process per active version pointer. [FastAPI workers](https://fastapi.tiangolo.com/deployment/server-workers/) have separate memory. Multiple replicas need an external rollout procedure that checks each replica's `/health`. A restart selects the identifier passed to `deploy-serve`, so update the launch configuration when a switch should persist.

## Measure what the client waits for

Return to the candidate policy and hold its weights fixed. [`benchmark`](robodatakit/deploy_benchmark.py) preloads the selected decisions, checks each engine's predictions against PyTorch and runs warmup calls before starting the timer.

```bash
robodatakit deploy-benchmark "$store" --version "$two" \
  --source models:/ReachPolicy/2 --mlflow lab18/mlflow --stream lab18/train \
  --samples 24 --warmup 10 --iterations 120 > lab19/cpu-times.json
```

Each iteration feeds the same observation to every runner and rotates which runner goes first. A monotonic clock measures nanoseconds from the start of `predict` through a completed action array on the host. Model loading, disk reads and network requests fall outside this interval. The report retains all trial times. The median (p50) describes the middle request. The 95th and 99th percentiles (p95 and p99) show how long slower requests take.

The [reference run](reference/deployment-lab.json) used a 64-bit Arm Mac, Python 3.12, PyTorch 2.8 and ONNX Runtime 1.32. Each runner processed one request at a time with one CPU thread for model operations. The policy used two 48 × 64 images and a multilayer perceptron. Each of the 24 decisions appeared five times after ten warmup calls.

| Measurement | p50 (ms) | p95 (ms) | p99 (ms) | Serial predictions/s |
|---|---:|---:|---:|---:|
| PyTorch | 0.212 | 0.224 | 0.252 | 4,672 |
| ONNX Runtime, optimizations disabled | 0.125 | 0.130 | 0.141 | 7,927 |
| ONNX Runtime, optimizations enabled | 0.116 | 0.119 | 0.125 | 8,567 |

Serial throughput divides completed predictions by their total measured seconds. Median speedup divides the PyTorch median by the candidate median. Using the unrounded values gives **1.82×** for optimized ONNX Runtime against PyTorch. To isolate graph optimization within ONNX Runtime, divide 0.125 by 0.116. That smaller comparison gives about **1.08×**. GPU measurements require a separate run on the target hardware using the [TensorRT timing guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html).

The client sees a different interval. Over one persistent local connection, 120 sequential requests to version 2 took **3.268 ms at p50**, **3.425 ms at p95** and **3.542 ms at p99**. This measurement starts with encoding the prepared message and ends with a decoded action array. It includes transport, server validation, camera layout conversion, inference and the response. It excludes frame acquisition and actuator execution.

The model's median prediction took 0.116 ms inside a much longer request path. For this client, measuring image serialization and validation separately would help locate the next improvement. The paired observations still serve as the acceptance test. An optimization earns its place when the client receives the same commands and the measured request time improves.

So far the camera images have stayed fixed. [Online monitoring and policy updates](FEEDBACK.md) changes one camera’s lighting and asks how a running policy can reveal which observations deserve another review.

[Guide](GUIDE.md) · [Experiments and model versions](EXPERIMENTS.md) · [Roadmap](ROADMAP.md)
