"""Compare verified policy runtimes on identical, preloaded stream observations."""

import os
import platform
from threading import Lock
from time import perf_counter_ns

import numpy as np

from .deploy_onnx import TorchRunner
from .deployment import load_release

_BENCHMARK_LOCK = Lock()


def _measure(runners, cases, warmup, iterations):
    order = list(runners)
    trials = []
    for i in range(-warmup, iterations):
        decision, inputs = cases[i % len(cases)]
        first = i % len(order)
        for name in order[first:] + order[:first]:
            predict = runners[name].predict
            if i < 0:
                predict(inputs)
                continue
            start = perf_counter_ns()
            predict(inputs)
            elapsed = perf_counter_ns() - start
            if elapsed <= 0:
                raise RuntimeError("The timer could not resolve a prediction")
            trials.append(dict(iteration=i + 1, decision=decision, backend=name, elapsed_ns=elapsed))
    return trials


def _summarize(runners, trials):
    summary = {}
    for name, runner in runners.items():
        times = [row["elapsed_ns"] for row in trials if row["backend"] == name]
        p50, p95, p99 = (np.percentile(times, [50, 95, 99]) / 1e6).tolist()
        summary[name] = dict(
            precision="fp32" if name == "pytorch" else runner.precision,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            requests_per_second=1e9 * len(times) / sum(times),
        )
    for row in summary.values():
        row["speedup_vs_pytorch"] = summary["pytorch"]["p50_ms"] / row["p50_ms"]
    return summary


def benchmark(
    store, version, *, source, stream, mlflow=None, backend="onnx", samples=24, warmup=10, iterations=100
) -> dict:
    """Check parity first, then time one complete synchronous prediction per runtime per iteration."""
    if backend not in ("onnx", "tensorrt"):
        raise ValueError("choose onnx or tensorrt")
    for name, value, minimum in (
        ("samples", samples, 1),
        ("warmup", warmup, 0),
        ("iterations", iterations, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")

    import onnxruntime as ort
    import torch

    from .deploy_export import compare, observations, read_source

    saved, identity = read_source(source, mlflow)
    optimized = load_release(store, version, backend="onnx")
    manifest = optimized.manifest
    if any(key not in manifest or manifest[key] != value for key, value in identity.items()):
        raise ValueError("the source checkpoint does not match the release")
    cases = list(observations(saved, stream, samples))
    if not cases:
        raise ValueError("the benchmark requires at least one observation")
    releases = {
        "onnx_unoptimized": load_release(store, version, backend="onnx", optimize=False),
        "onnx": optimized,
    }
    if backend == "tensorrt":
        releases["tensorrt"] = load_release(store, version, backend="tensorrt")

    # PyTorch's intra-op thread setting is shared by benchmarks in this process.
    with _BENCHMARK_LOCK:
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            native = TorchRunner(saved)
            parity = {name: compare(native, release, cases) for name, release in releases.items()}
            runners = {"pytorch": native, **releases}
            trials = _measure(runners, cases, warmup, iterations)
        finally:
            torch.set_num_threads(previous)

    environment = dict(
        system=platform.system(),
        machine=platform.machine(),
        processor=platform.processor(),
        logical_cpus=os.cpu_count(),
        python=platform.python_version(),
        packages=dict(torch=str(torch.__version__), onnxruntime=ort.__version__, numpy=np.__version__),
    )
    if backend == "tensorrt":
        build = manifest["backends"]["tensorrt"]["build"]
        fields = ("tensorrt", "cuda", "gpu", "capability", "precision", "workspace_mib")
        environment["tensorrt_build"] = {key: build[key] for key in fields}
    return dict(
        format="robodatakit.deploy-benchmark/1",
        version=version,
        model=manifest["model"],
        stream_id=saved["stream_id"],
        decisions=[index for index, _ in cases],
        config=dict(
            backend=backend,
            samples=samples,
            warmup=warmup,
            iterations=iterations,
            batch_size=1,
            torch_intra_op_threads=1,
            ort_intra_op_threads=1,
            ort_inter_op_threads=1,
        ),
        environment=environment,
        methodology=(
            "The CPU runs eager PyTorch and ONNX Runtime with graph optimizations disabled and enabled. "
            "Each iteration rotates the runtime order and reuses one observation across all runtimes. "
            "Wall time covers input validation, inference, device transfers and the CPU action chunk. "
            "Loading, parity checks, warmup and HTTP transport are excluded. "
            "Latency percentiles use linear interpolation of perf_counter_ns measurements. "
            "Throughput divides completed requests by total prediction time. "
            "Speedup divides PyTorch median latency by the runtime median."
        ),
        parity=parity,
        summary=_summarize(runners, trials),
        trials=trials,
    )
