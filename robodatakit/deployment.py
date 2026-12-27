"""Load one verified, immutable policy without training dependencies."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .batch_store import SHA, digest

FORMAT = "robodatakit.deployment/1"
FILES = {"onnx": "policy.onnx", "tensorrt": "policy.plan"}
# Absolute tolerance in command units, then relative tolerance.
TOLERANCES = {"fp32": (1e-5, 1e-4), "fp16": (2e-3, 1e-2)}


def signature(manifest):
    schema = manifest["schema"]
    cameras, rgb = schema["cameras"], schema["rgb_shape"]
    if (
        manifest["model"] not in ("mlp", "transformer", "act", "diffusion")
        or not isinstance(cameras, list)
        or not all(isinstance(c, str) and c for c in cameras)
        or len(set(cameras)) != len(cameras)
        or not isinstance(rgb, list)
        or bool(cameras) != bool(rgb)
        or (rgb and (len(rgb) != 4 or rgb[:2] != [len(cameras), 3]))
        or any(
            type(d) is not int or d < 1
            for d in [
                *rgb,
                schema["history"],
                schema["state_dim"],
                schema["horizon"],
                schema["action_dim"],
            ]
        )
    ):
        raise ValueError("invalid policy schema")
    inputs = {"state": (np.dtype("float32"), (1, schema["history"], schema["state_dim"]))}
    output = (np.dtype("float32"), (1, schema["horizon"], schema["action_dim"]))
    if cameras:
        inputs["rgb"] = (np.dtype("uint8"), (1, *rgb))
    if manifest["model"] == "diffusion":
        inputs["noise"] = output
    return inputs, output


def probe(manifest):
    """Produce a repeatable synthetic observation without retaining training images."""
    inputs, _ = signature(manifest)
    result = {}
    for key, (dtype, shape) in inputs.items():
        values = np.arange(np.prod(shape), dtype=np.int64) % 251
        if key != "rgb":
            values = (values % 17 - 8) / 16
        result[key] = values.astype(dtype).reshape(shape)
    return result


def check_tensor(name, value, spec):
    dtype, shape = spec
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != dtype
        or value.shape != shape
        or (dtype.kind == "f" and not np.isfinite(value).all())
    ):
        raise ValueError(f"expected finite {name} with shape {shape} and dtype {dtype}")


def difference(expected, actual, spec, precision, decision):
    check_tensor("reference action", expected, spec)
    check_tensor("candidate action", actual, spec)
    reference = expected.astype(np.float64)
    error = np.abs(actual.astype(np.float64) - reference)
    atol, rtol = TOLERANCES[precision]
    failed = error > atol + rtol * np.abs(reference)
    if failed.any():
        i = tuple(np.argwhere(failed)[0])
        raise ValueError(
            f"action mismatch at decision {decision}, step {i[1]}, channel {i[2]} (absolute error {error[i]:.6g})"
        )
    return error


class OnnxRunner:
    def __init__(self, graph, *, optimize=True):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if optimize
            else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        self.session = ort.InferenceSession(
            graph, sess_options=options, providers=["CPUExecutionProvider"]
        )

        def spec(tensor):
            return (
                np.dtype({"tensor(float)": "float32", "tensor(uint8)": "uint8"}[tensor.type]),
                tuple(tensor.shape),
            )

        self.inputs = {t.name: spec(t) for t in self.session.get_inputs()}
        (action,) = self.session.get_outputs()
        if action.name != "action":
            raise ValueError("expected a single action output")
        self.output = spec(action)

    def predict(self, inputs):
        return self.session.run(["action"], inputs)[0]


class Release:
    """Validate the runtime interface before accepting even the first observation."""

    def __init__(self, manifest, backend, data, *, optimize=True):
        self.manifest = manifest
        entry = manifest["backends"][backend]
        self.precision = entry["precision"]
        self.inputs, self.output = signature(manifest)
        if backend == "onnx":
            if self.precision != "fp32":
                raise ValueError("invalid ONNX precision")
            self.runner = OnnxRunner(data, optimize=optimize)
        else:
            from .deploy_tensorrt import TensorRTRunner

            self.runner = TensorRTRunner(data, entry["build"])
            if self.precision != entry["build"]["precision"]:
                raise ValueError("engine precision mismatch")
        if self.runner.inputs != self.inputs or self.runner.output != self.output:
            raise ValueError("runtime tensors differ from the policy schema")
        expected = np.asarray(manifest["probe_action"], dtype=np.float32)
        difference(expected, self.predict(probe(manifest)), self.output, self.precision, "startup")

    def predict(self, inputs):
        if inputs.keys() != self.inputs.keys():
            raise ValueError(f"expected inputs {list(self.inputs)}")
        for key, spec in self.inputs.items():
            check_tensor(key, inputs[key], spec)
        action = self.runner.predict(inputs)
        check_tensor("action", action, self.output)
        return action


def _read(path):
    if path.is_symlink():
        raise ValueError("symbolic links are not allowed in releases")
    return path.read_bytes()


def load_release(store, version, *, backend="onnx", optimize=True):
    """Check identity and executable bytes before constructing a session from those same bytes."""
    if not isinstance(version, str) or not SHA.fullmatch(version) or backend not in FILES:
        raise ValueError("invalid release identifier or backend")
    folder = Path(store) / version
    if folder.is_symlink():
        raise ValueError("release directory cannot be a symbolic link")
    manifest = json.loads(_read(folder / "manifest.json"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != FORMAT
        or manifest.get("id") != version
        or digest({k: v for k, v in manifest.items() if k != "id"}) != version
    ):
        raise ValueError("release manifest digest mismatch")
    if backend not in manifest["backends"]:
        raise ValueError(f"release has no {backend} artifact")
    entry = manifest["backends"][backend]
    data = _read(folder / FILES[backend])
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"{backend} artifact digest mismatch")
    return Release(manifest, backend, data, optimize=optimize)
