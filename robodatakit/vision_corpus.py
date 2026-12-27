"""Portable observation snapshots. No future frames, pickle payloads or simulator truth in inputs."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


@dataclass
class Corpus:
    meta: dict
    train: list
    validation: list
    images: np.ndarray
    val_images: np.ndarray
    digest: str = ""

    def validate(self):
        m = self.meta
        if m["kind"] not in ("grasp", "lerobot", "scenario"):
            raise ValueError("unrecognized domain")
        cameras = m["cameras"]
        if (
            not cameras
            or len(set(cameras)) != len(cameras)
            or any(not isinstance(c, str) for c in cameras)
        ):
            raise ValueError("camera names must be unique")
        if len(m["scale"]) != len(m["actions"]) or not all(np.isfinite(s) and s > 0 for s in m["scale"]):
            raise ValueError("expected a fixed positive scale per action")
        seen = set()
        for split, episodes, images in (
            ("train", self.train, self.images),
            ("validation", self.validation, self.val_images),
        ):
            ids = m[split + "_ids"]
            if (
                not episodes
                or len(ids) != len(episodes)
                or len(set(ids)) != len(ids)
                or seen.intersection(ids)
            ):
                raise ValueError("invalid partition or shared episode")
            seen.update(ids)
            frames = 0
            for ep in episodes:
                n = len(ep["q"])
                if (
                    n < 1
                    or ep["q"].shape != (n, len(m["states"]))
                    or ep["u"].shape != (n, len(m["actions"]))
                    or not np.isfinite(ep["q"]).all()
                    or not np.isfinite(ep["u"]).all()
                ):
                    raise ValueError("nonfinite or unaligned observations and labels")
                frames += n
            if images.dtype != np.uint8 or images.shape != (
                frames,
                len(cameras),
                m["size"],
                m["size"],
                3,
            ):
                raise ValueError("RGB observations and frame rows misaligned")

    def arrays(self):
        self.validate()
        arrays = {
            "meta": np.array(json.dumps(self.meta, ensure_ascii=False, sort_keys=True, allow_nan=False))
        }
        for split, episodes, images in (
            ("train", self.train, self.images),
            ("validation", self.validation, self.val_images),
        ):
            arrays[split + "_lengths"] = np.array([len(ep["q"]) for ep in episodes], dtype="<i8")
            arrays[split + "_images"] = np.ascontiguousarray(images)
            for k in ("q", "u"):
                arrays[split + "_" + k] = np.ascontiguousarray(
                    np.concatenate([ep[k] for ep in episodes]), dtype="<f4"
                )
        return arrays


def _digest(arrays):
    h = hashlib.sha256()
    for key, arr in sorted(arrays.items()):
        h.update(json.dumps([key, str(arr.dtype), list(arr.shape)]).encode())
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()


def write_corpus(corpus, output):
    dest = Path(output).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("choose a new output directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays = corpus.arrays()
    corpus.digest = _digest(arrays)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        np.savez_compressed(stage / "dataset.npz", **arrays)
        manifest = dict(
            meta=corpus.meta,
            digest=corpus.digest,
            train_frames=len(corpus.images),
            validation_frames=len(corpus.val_images),
        )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        stage.rename(dest)
    return manifest


def read_corpus(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    with np.load(root / "dataset.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    digest = _digest(arrays)
    meta = json.loads(arrays["meta"].item())
    if digest != manifest["digest"] or meta != manifest["meta"]:
        raise ValueError("dataset fingerprint or schema changed")

    def split(name):
        lengths = arrays[name + "_lengths"]
        if lengths.ndim != 1 or lengths.dtype.kind not in "iu" or np.any(lengths < 1):
            raise ValueError("invalid episode lengths")
        end = lengths.cumsum()
        if (
            not len(end)
            or end[-1] != manifest[name + "_frames"]
            or any(len(arrays[name + "_" + k]) != end[-1] for k in ["q", "u", "images"])
        ):
            raise ValueError("mismatched episode boundaries")
        return [{k: arrays[name + "_" + k][a:b] for k in ["q", "u"]} for a, b in zip(end - lengths, end)]

    result = Corpus(
        meta,
        split("train"),
        split("validation"),
        arrays["train_images"],
        arrays["validation_images"],
        digest,
    )
    result.validate()
    return result


def prepare_visual(root, output, *, cameras=None, size=64, max_age_ms=None):
    from .vision_data import load_visual

    if Path(output).resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("choose an output path outside the source")
    data, train, validation, diag = load_visual(root, cameras=cameras, size=size, max_age_ms=max_age_ms)
    names = data.schema["state"].get("names")
    if not isinstance(names, list) or len(names) != data.train[0]["q"].shape[1]:
        names = [f"q{i}" for i in range(data.train[0]["q"].shape[1])]
    meta = dict(
        kind="lerobot",
        size=size,
        fps=data.schema["fps"],
        states=names,
        actions=data.names,
        scale=data.scale,
        cameras=diag["cameras"],
        alignment=diag,
        source_digest=data.digest,
        train_ids=data.ids,
        validation_ids=data.val_ids,
    )
    return write_corpus(Corpus(meta, data.train, data.validation, train, validation), output)


def timed_state(q, t):
    """Known controller phase is shared by all policies, including the nonvisual control."""
    from .grasp import HORIZON

    return np.append(q, np.float32(t / HORIZON)).astype(np.float32)


def grasp_demo(output, *, train=96, validation=16, size=64, seed=1000):
    from . import grasp as g
    import mujoco

    if (
        type(seed) is not int
        or seed < 0
        or any(type(v) is not int or v < 1 for v in (train, validation))
        or seed + train + validation > 1_000_000
    ):
        raise ValueError("use positive partition counts and demo seeds in [0,1000000)")
    if Path(output).exists():
        raise FileExistsError("choose a new output directory")
    ids = list(range(seed, seed + train + validation))
    meta = dict(
        kind="grasp",
        size=size,
        fps=g.FPS,
        states=[*g.STATE_NAMES, "phase"],
        actions=list(g.ACTION_NAMES),
        scale=(g.HIGH - g.LOW).tolist(),
        cameras=list(g.CAMERAS),
        train_ids=ids[:train],
        validation_ids=ids[train:],
        mujoco=mujoco.__version__,
        scene=hashlib.sha256(g.XML.encode()).hexdigest(),
        horizon=g.HORIZON,
        lift=g.LIFT,
        hold_steps=g.HOLD_STEPS,
    )
    episodes = []
    images = np.empty((len(ids) * g.HORIZON, len(g.CAMERAS), size, size, 3), np.uint8)
    with g.GraspEnv(size) as env:
        for i, s in enumerate(ids):
            q = env.reset(s)
            states, actions = [], []
            for t in range(g.HORIZON):
                images[i * g.HORIZON + t] = env.observe()
                states.append(timed_state(q, t))
                u = env.expert()
                actions.append(u)
                q, info = env.step(u)
            if not info["success"]:
                raise ValueError(f"scripted demonstration {s} failed. No failed trial silently removed")
            episodes.append(dict(q=np.stack(states), u=np.stack(actions)))
    stop = train * g.HORIZON
    return write_corpus(
        Corpus(meta, episodes[:train], episodes[train:], images[:stop], images[stop:]), output
    )


def validate_grasp(m):
    """Keep the same task and held-out scene protocol across visual and language policies."""
    from . import grasp as g

    if (
        m["scene"] != hashlib.sha256(g.XML.encode()).hexdigest()
        or m["cameras"] != list(g.CAMERAS)
        or m["states"] != [*g.STATE_NAMES, "phase"]
        or m["actions"] != list(g.ACTION_NAMES)
        or m["horizon"] != g.HORIZON
        or m["fps"] != g.FPS
        or m["lift"] != g.LIFT
        or m["hold_steps"] != g.HOLD_STEPS
        or any(
            type(i) is not int or not 0 <= i < 1_000_000 for i in m["train_ids"] + m["validation_ids"]
        )
    ):
        raise ValueError("simulation schema, scene or seed split changed")
