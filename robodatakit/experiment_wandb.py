"""Track a training run and its immutable input and output identities in Weights & Biases."""

from pathlib import Path
import re

from .batch_store import atomic_json


def _attach(artifact, path, name):
    """Keep offline files in the run directory until the user explicitly synchronizes it."""
    source = path / name
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"expected a regular run artifact: {name}")
    artifact.add_file(str(source), name=name, policy="immutable", skip_cache=True)


class WandbTracker:
    """Use an independent SDK run so an existing notebook run cannot receive training records."""

    def __init__(self, mode, *, entity=None, registry=None):
        if mode not in ("offline", "online"):
            raise ValueError("choose offline or online tracking for Weights & Biases")
        if registry is not None:
            if mode != "online":
                raise ValueError("linking a W&B Registry collection requires online tracking")
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", registry) or registry.startswith("wandb-registry-"):
                raise ValueError("supply a short W&B registry name without a prefix or path")
        self.mode = mode
        self.entity = entity
        self.registry = registry
        self.run = None

    def start(self, meta):
        import wandb

        root = Path(meta["run_dir"]).resolve()
        source = {key: meta[key] for key in ("version", "stream_id")}
        config = {**meta["params"], **source, "recipe": meta["recipe"], "parent": meta["parent"]}
        self.root = root
        self.run = wandb.init(
            project=meta["experiment"],
            entity=self.entity,
            name=meta["name"],
            id=meta["run_id"],
            dir=str(root),
            mode=self.mode,
            config=config,
            reinit="create_new",
            settings=wandb.Settings(
                silent=True,
                console="off",
                disable_git=True,
                disable_code=True,
                save_code=False,
                x_disable_meta=True,
                x_disable_stats=True,
                x_disable_machine_info=True,
                x_save_requirements=False,
                symlink=False,
            ),
        )
        if (
            self.run is None
            or self.run.id != meta["run_id"]
            or self.run.offline != (self.mode == "offline")
        ):
            raise RuntimeError("W&B selected an unexpected run ID or tracking mode")
        dataset_name = f"stream-{source['stream_id']}"
        atomic_json(root / "wandb-input.json", source)
        dataset = wandb.Artifact(name=dataset_name, type="dataset", metadata=source)
        _attach(dataset, root, "wandb-input.json")
        result = dict(run_id=self.run.id, mode=self.mode, dataset=dataset_name)
        if self.mode == "offline":
            # The SDK can queue artifacts offline, but use_artifact requires an active service.
            self.run.log_artifact(dataset)
        else:
            used = self.run.use_artifact(dataset)
            result["dataset_version"] = used.version
        return result

    def log(self, epoch, metrics):
        self.run.log(dict(metrics), step=epoch, commit=True)

    def complete(self, run_dir, record, model_name):
        import wandb

        if Path(run_dir).resolve() != self.root or self.run.id != record["run_id"]:
            raise ValueError("the model and the active W&B run must share a directory and run ID")
        name = model_name or f"robodatakit-{record['params']['model']}"
        metadata = {
            k: record[k]
            for k in ("version", "stream_id", "recipe", "checkpoint_sha256", "weights_sha256", "run_id")
        }
        model = wandb.Artifact(name=name, type="model", metadata=metadata)
        for file in ("latest.pt", "report.json", "experiment.json"):
            _attach(model, self.root, file)
        alias = f"run-{self.run.id}"
        saved = self.run.log_artifact(model, aliases=["latest", alias])
        result = dict(artifact=name, alias=alias, digest=model.digest)
        if self.mode == "online":
            saved.wait()
            result["version"] = saved.version
            if self.registry:
                path = f"wandb-registry-{self.registry}/{name}"
                linked = self.run.link_artifact(artifact=saved, target_path=path, aliases=[alias])
                result.update(registry=path, registry_version=linked.version)
        return result

    def finish(self, success):
        if self.run is not None:
            run, self.run = self.run, None
            run.finish(exit_code=0 if success else 1)
