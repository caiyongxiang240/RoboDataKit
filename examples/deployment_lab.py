"""Serve both registered reach policies, switch and roll back on the same camera inputs."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import socket
from threading import Thread
import time

import httpx
import numpy as np
import uvicorn

from robodatakit.deploy_benchmark import benchmark
from robodatakit.deploy_export import export_release, observations, read_source, verify_release
from robodatakit.deploy_onnx import TorchRunner
from robodatakit.deploy_service import create_app
from robodatakit.deployment import difference


@contextmanager
def loopback(app):
    """Keep the chosen port reserved from bind through shutdown."""
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, ws="none"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 15
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("the local service did not start")
                time.sleep(0.01)
            with httpx.Client(
                base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10
            ) as client:
                yield client
        finally:
            server.should_exit = True
            thread.join(15)
            if thread.is_alive():
                raise RuntimeError("the local service did not stop")


def request_body(inputs, schema, version):
    """Reverse the key order to check that camera names determine the channel order."""
    views = inputs["rgb"][0].transpose(0, 2, 3, 1)
    rgb = {camera: views[i].tolist() for i, camera in reversed(list(enumerate(schema["cameras"])))}
    return dict(state=inputs["state"][0].tolist(), rgb=rgb, expected_version=version)


def exercise(store, models, stream, registry, warmup, iterations):
    first, second = (m["id"] for m in models)
    token = secrets.token_urlsafe(32)
    app = create_app(store, first, admin_token=token)
    headers = {"Authorization": f"Bearer {token}"}
    saved, _ = read_source(models[0]["registry"]["uri"], registry)
    cases = list(observations(saved, stream, 24))
    bodies = [request_body(x, saved["schema"], first) for _, x in cases]
    if len(cases) != 24 or models[0]["stream_id"] != models[1]["stream_id"]:
        raise ValueError("expected the two policies from the same 24-decision stream")

    with loopback(app) as client:

        def predict(body):
            response = client.post("/predict", json=body).raise_for_status().json()
            if response["version"] != body["expected_version"] or response["backend"] != "onnx":
                raise RuntimeError("prediction came from an unexpected release")
            return np.array([response["action"]], dtype=np.float32)

        def switch(old, new):
            res = client.post("/switch", headers=headers, json=dict(expected_version=old, version=new))
            status = res.raise_for_status().json()
            if (status["previous_version"], status["version"]) != (old, new):
                raise RuntimeError("unexpected transition")

        def replay(model):
            active = client.get("/health").raise_for_status().json()
            if (
                any(active[k] != model[k] for k in ("schema", "stream_id", "weights_sha256"))
                or active["version"] != model["id"]
            ):
                raise RuntimeError("health information does not match the release")
            checkpoint, _ = read_source(model["registry"]["uri"], registry)
            runner = TorchRunner(checkpoint)
            outputs = []
            errors = []
            for (index, inputs), body in zip(cases, bodies):
                action = predict(dict(body, expected_version=model["id"]))
                errors.append(
                    difference(runner.predict(inputs), action, runner.output, "fp32", index).max()
                )
                outputs.append(action)
            return np.stack(outputs), float(max(errors))

        original, error1 = replay(models[0])
        switch(first, second)
        stale = client.post("/predict", json=bodies[0])
        if stale.status_code != 409:
            raise RuntimeError("the service accepted a stale request")
        candidate, error2 = replay(models[1])
        if np.array_equal(original, candidate):
            raise RuntimeError("both versions produced identical predictions")
        elapsed = []
        for i in range(-warmup, iterations):
            body = dict(bodies[i % len(cases)], expected_version=second)
            start = time.perf_counter_ns()
            action = predict(body)
            duration = time.perf_counter_ns() - start
            np.testing.assert_array_equal(action, candidate[i % len(cases)])
            if i >= 0:
                elapsed.append(duration)
        switch(second, first)
        restored, _ = replay(models[0])
        np.testing.assert_array_equal(restored, original)
    p50, p95, p99 = (np.percentile(elapsed, [50, 95, 99]) / 1e6).tolist()
    return dict(
        versions=[first, second, first],
        decisions_per_version=len(cases),
        max_abs=[error1, error2],
        stale_status=stale.status_code,
        rollback_exact=True,
        loopback=dict(
            version=second,
            warmup=warmup,
            iterations=iterations,
            p50_ms=p50,
            p95_ms=p95,
            p99_ms=p99,
            elapsed_ns=elapsed,
            methodology="Serial HTTP requests on one connection, from JSON encoding to the decoded action array.",
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Output from experiment_lab.py")
    parser.add_argument("output", type=Path, help="New directory for releases and measurements")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=120)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    registry = args.experiment / "mlflow"
    stream = args.experiment / "train"
    store = args.output / "releases"
    models = []
    for i in (1, 2):
        source = f"models:/ReachPolicy/{i}"
        model = export_release(source, stream=stream, store=store, mlflow=registry)
        verified = verify_release(store, model["id"], source=source, stream=stream, mlflow=registry)
        if verified["verification"]["decisions"] != 24:
            raise RuntimeError("incomplete verification")
        print(source, model["id"], verified["verification"]["max_abs"])
        models.append(model)
    timing = benchmark(
        store,
        models[1]["id"],
        source=models[1]["registry"]["uri"],
        stream=stream,
        mlflow=registry,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    service = exercise(store, models, stream, registry, args.warmup, args.iterations)
    results = dict(
        format="robodatakit.deployment-lab/1", releases=models, benchmark=timing, service=service
    )
    (args.output / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Verified both releases, a stale request and an exact rollback.")
    print(args.output / "results.json")


if __name__ == "__main__":
    main()
