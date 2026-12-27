"""Coordinate one local experiment and any explicitly requested tracking services on rank zero."""

from contextlib import contextmanager, suppress
import re

from .batch_store import atomic_json
from .experiment_record import describe, seal


def tracking_options(
    experiment=None, name=None, mlflow=None, wandb=None, entity=None, registry=None, model_name=None
):
    if not any(x is not None for x in (experiment, name, mlflow, wandb, entity, registry, model_name)):
        return None
    for label, value in (
        ("experiment", experiment),
        ("model name", model_name),
        ("registry", registry),
        ("entity", entity),
    ):
        if value is None and label != "experiment":
            continue
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value):
            raise ValueError(f"use a simple {label} starting with a letter or number")
    if name is not None and (not name.strip() or not name.isprintable() or len(name) > 128):
        raise ValueError("choose a printable run name of at most 128 characters")
    if wandb not in (None, "offline", "online"):
        raise ValueError("choose offline or online for Weights & Biases")
    if (entity or registry) and wandb != "online":
        raise ValueError("entity and registry require explicit online tracking")
    if mlflow is not None and (not str(mlflow) or "://" in str(mlflow)):
        raise ValueError("choose a local MLflow directory")
    if model_name and mlflow is None and not wandb:
        raise ValueError("a model name requires MLflow or Weights & Biases")
    return dict(
        experiment=experiment,
        name=name,
        mlflow=mlflow,
        wandb=wandb,
        entity=entity,
        registry=registry,
        model_name=model_name,
    )


def _trackers(options):
    if options["mlflow"] is not None:
        from .experiment_mlflow import MLflowTracker

        yield "mlflow", MLflowTracker(options["mlflow"])
    if options["wandb"]:
        from .experiment_wandb import WandbTracker

        yield (
            "wandb",
            WandbTracker(options["wandb"], entity=options["entity"], registry=options["registry"]),
        )


@contextmanager
def _backend(key):
    """Translate vendor exceptions without printing credentials or connection details."""
    try:
        yield
    except ImportError as exc:
        raise ImportError(f"install robodatakit[experiments] for {key} tracking") from exc
    except (ValueError, OSError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(f"{key} tracking failed ({type(exc).__name__})") from exc


class Experiment:
    """The local receipt distinguishes training evidence from backend delivery status."""

    def __init__(self, output, options):
        self.folder = output
        self.options = options
        self.receipts = {}
        self.active = {}

    def _status(self, state):
        atomic_json(
            self.folder / "tracking.json",
            dict(run_id=self.meta["run_id"], status=state, backends=self.receipts),
        )

    def start(self, identity, **settings):
        self.meta = describe(
            identity, experiment=self.options["experiment"], name=self.options["name"], **settings
        )
        self._status("running")
        for key, tracker in _trackers(self.options):
            self.active[key] = tracker
            meta = dict(self.meta, run_dir=self.folder) if key == "wandb" else self.meta
            with _backend(key):
                self.receipts[key] = tracker.start(meta)
            self._status("running")

    def log(self, row):
        metrics = {k: row[k] for k in ("loss", "steps", "samples", "seconds", "samples_per_second")}
        for key, tracker in self.active.items():
            with _backend(key):
                tracker.log(row["epoch"], metrics)

    def complete(self, report, policy):
        record = seal(self.folder, self.meta, report, policy)
        for key, tracker in self.active.items():
            with _backend(key):
                self.receipts[key].update(
                    tracker.complete(self.folder, record, self.options["model_name"])
                )
            self._status("running")
        for key in list(self.active):
            with _backend(key):
                self.active[key].finish(True)
            del self.active[key]
        self._status("finished")

    def fail(self):
        # Preserve the original exception if a service is also unavailable during cleanup.
        for tracker in self.active.values():
            with suppress(Exception):
                tracker.finish(False)
        if hasattr(self, "meta"):
            with suppress(OSError):
                self._status("failed")
