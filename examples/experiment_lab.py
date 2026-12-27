"""Change one learning rate, retrieve both registered policies and reproduce the second run."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from make_batch_demo import make_batch_demo


def cli(*args):
    subprocess.run(
        [sys.executable, "-m", "robodatakit", *args],
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=300,
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_registered(folder, stream, client, number):
    """Compare a registry prediction to the native policy on the same unnormalized input."""
    import mlflow
    import numpy as np
    import torch
    from robodatakit.stream_train import StreamPolicy
    from robodatakit.streaming import make_loader
    from robodatakit.experiment_record import load_experiment

    record = load_experiment(folder)
    receipt = read(folder / "tracking.json")
    registered = receipt["backends"]["mlflow"]
    wandb = receipt["backends"]["wandb"]
    if (
        receipt["status"] != "finished"
        or registered["version"] != str(number)
        or wandb["mode"] != "offline"
        or wandb["run_id"] != record["run_id"]
        or not list((folder / "wandb").glob("offline-run-*/run-*.wandb"))
    ):
        raise RuntimeError("missing tracking evidence")
    name = registered["registered_model"]
    row = client.get_model_version(name, str(number))
    if (
        row.run_id != registered["run_id"]
        or client.get_run(row.run_id).info.status != "FINISHED"
        or any(
            row.tags["robodatakit." + k] != record[k]
            for k in ("stream_id", "run_id", "version", "checkpoint_sha256", "weights_sha256")
        )
    ):
        raise RuntimeError("registered version points to a different training run")
    logged = sorted((v.step, v.value) for v in client.get_metric_history(row.run_id, "loss"))
    if logged != [(v["epoch"], v["loss"]) for v in record["history"]]:
        raise RuntimeError("MLflow and local loss histories differ")
    uri = f"models:/{name}/{number}"
    model = mlflow.pyfunc.load_model(uri)
    saved = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    policy = StreamPolicy(saved["schema"], saved["config"]["model"]).eval()
    policy.load_state_dict(saved["model"])
    batch = next(iter(make_loader(stream, stream_id=record["stream_id"], batch_size=4, shuffle=0)))
    stats = {k: torch.tensor(x) for k, x in saved["stats"].items()}
    state = batch["state"] * stats["q_std"] + stats["q_mean"]
    with torch.inference_mode():
        reference = policy.predict(batch["state"], batch["rgb"]) * stats["u_std"] + stats["u_mean"]
    predicted = model.predict({"state": state.numpy(), "rgb": batch["rgb"].numpy()})
    np.testing.assert_allclose(predicted, reference.numpy(), atol=1e-6, rtol=1e-6)
    return dict(
        model=uri,
        run_id=record["run_id"],
        mlflow_run_id=row.run_id,
        wandb_mode=wandb["mode"],
        wandb_artifact=wandb["artifact"],
        prediction_max_abs_error=float(np.abs(predicted - reference.numpy()).max()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New local experiment directory")
    root = parser.parse_args().root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    # Run the lab without reading a user's project, credentials or tracking server settings.
    for key in list(os.environ):
        if key.startswith(("WANDB_", "MLFLOW_")):
            del os.environ[key]
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MLFLOW_DISABLE_TELEMETRY="true",
        MLFLOW_DISABLE_AGENT_HINT="1",
        WANDB_MODE="offline",
        WANDB_CONFIG_DIR=str(root / "config"),
        WANDB_CACHE_DIR=str(root / "cache"),
        WANDB_DATA_DIR=str(root / "data"),
    )
    plan = make_batch_demo(root / "input", count=4, frames=6)
    stream = root / "train"
    cli("batch", plan, "--store", root / "local")
    cli("stream-pack", root / "local", "--shard-size", "5", "--images", "--output", stream)
    variants = (("baseline", "0.001"), ("candidate", "0.005"))
    for label, lr in variants:
        cli(
            "stream-train",
            stream,
            "--experiment",
            "two-camera-reach",
            "--run-name",
            label,
            "--mlflow",
            root / "mlflow",
            "--wandb",
            "offline",
            "--model-name",
            "ReachPolicy",
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--seed",
            "17",
            "--epochs",
            "5",
            "--lr",
            lr,
            "--output",
            root / label,
        )
    cli("experiment-reproduce", root / "candidate", "--stream", stream, "--output", root / "replay")
    cli(
        "experiment-compare",
        root / "baseline",
        root / "candidate",
        root / "replay",
        "--output",
        root / "comparison",
    )

    import mlflow

    uri = f"sqlite:///{root / 'mlflow' / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
    models = [
        verify_registered(root / label, stream, client, i) for i, (label, _) in enumerate(variants, 1)
    ]
    comparison = read(root / "comparison" / "comparison.json")
    replay = read(root / "replay" / "reproduction.json")
    if comparison["varying_parameters"] != ["lr"] or not replay["matched"]:
        raise RuntimeError("expected only the learning rate to change and an exact replay")
    summary = dict(
        format="robodatakit.experiment-lab/1",
        tracking={k: version(k) for k in ("mlflow", "wandb")},
        registered=models,
        reproduction=replay,
        comparison=comparison,
    )
    (root / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for row in comparison["runs"]:
        print(f"{row['name']}  loss={row['final_loss']:.8f}  weights={row['weights_sha256'][:12]}")
    print("Verified both registered versions and the exact replay.")
    print(root / "comparison" / "index.html")


if __name__ == "__main__":
    main()
