"""Build a device-specific TensorRT 10 plan and run a static policy on one CUDA stream."""

from pathlib import Path
import platform
from threading import Lock

import numpy as np


def _environment():
    try:
        import torch
        import tensorrt as trt
    except ImportError as error:
        raise RuntimeError("Install TensorRT 10.x and a CUDA build of PyTorch") from error
    if not trt.__version__.startswith("10."):
        raise RuntimeError("This backend requires TensorRT 10.x")
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT requires a CUDA device accessible to PyTorch")
    device = torch.cuda.current_device()
    metadata = {
        "tensorrt": trt.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "system": platform.system(),
        "machine": platform.machine(),
    }
    return torch, trt, device, metadata


def _check_options(precision, workspace_mib):
    if precision not in ("fp32", "fp16"):
        raise ValueError("TensorRT precision must be fp32 or fp16")
    if type(workspace_mib) is not int or workspace_mib <= 0:
        raise ValueError("workspace_mib must be a positive integer")


def build_engine(onnx_path: Path, output: Path, *, precision="fp32", workspace_mib=1024) -> dict:
    """Compile a self-contained ONNX graph. FP16 permits mixed precision within the graph."""
    _check_options(precision, workspace_mib)
    if output.exists():
        raise FileExistsError(output)
    _, trt, _, metadata = _environment()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse the ONNX graph. {errors}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib << 20)
    config.clear_flag(trt.BuilderFlag.TF32)
    if precision == "fp16":
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("The selected GPU lacks fast native FP16 support")
        config.set_flag(trt.BuilderFlag.FP16)
    plan = builder.build_serialized_network(network, config)
    if not plan:
        raise RuntimeError("TensorRT could not build the policy engine")
    with output.open("xb") as stream:
        stream.write(bytes(plan))
    return dict(metadata, precision=precision, workspace_mib=workspace_mib)


def _bindings(engine, trt):
    """Validate the memory layout before assigning raw device addresses."""
    tensors = {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if name not in ("state", "rgb", "noise", "action") or name in tensors:
            raise ValueError(f"Unexpected TensorRT tensor {name!r}")
        mode = trt.TensorIOMode.OUTPUT if name == "action" else trt.TensorIOMode.INPUT
        dtype = trt.DataType.UINT8 if name == "rgb" else trt.DataType.FLOAT
        shape = tuple(engine.get_tensor_shape(name))
        if (
            engine.get_tensor_mode(name) != mode
            or engine.get_tensor_location(name) != trt.TensorLocation.DEVICE
            or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
            or engine.get_tensor_dtype(name) != dtype
            or len(shape) != (5 if name == "rgb" else 3)
            or shape[0] != 1
            or min(shape) <= 0
            or (name == "rgb" and shape[2] != 3)
        ):
            raise ValueError(f"Invalid static TensorRT binding for {name}")
        tensors[name] = (np.dtype(np.uint8 if name == "rgb" else np.float32), shape)
    if "state" not in tensors or "action" not in tensors:
        raise ValueError("TensorRT requires a state input and an action output")
    if "noise" in tensors and tensors["noise"] != tensors["action"]:
        raise ValueError("TensorRT noise and action shapes differ")
    return tensors


class TensorRTRunner:
    """Load a trusted engine and serialize calls that share its context and reusable buffers."""

    def __init__(self, engine: bytes, metadata: dict):
        _check_options(metadata.get("precision"), metadata.get("workspace_mib"))
        self._torch, trt, self._device, local = _environment()
        for key, value in local.items():
            if metadata.get(key) != value:
                raise ValueError(f"TensorRT environment mismatch for {key}. Rebuild on this host.")

        self._lock = Lock()
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(engine)
        if self._engine is None:
            raise RuntimeError("TensorRT could not deserialize the policy engine")
        bindings = _bindings(self._engine, trt)
        self.inputs = {k: v for k, v in bindings.items() if k != "action"}
        self.output = bindings["action"]
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError("TensorRT could not create an execution context")

        torch = self._torch
        self._stream = torch.cuda.Stream(device=self._device)
        self._host, self._gpu = {}, {}
        with torch.cuda.stream(self._stream):
            for name, (dtype, shape) in bindings.items():
                kind = torch.uint8 if dtype == np.uint8 else torch.float32
                self._host[name] = torch.empty(shape, dtype=kind, device="cpu", pin_memory=True)
                self._gpu[name] = torch.empty(shape, dtype=kind, device="cuda")
                if not self._context.set_tensor_address(name, self._gpu[name].data_ptr()):
                    raise RuntimeError(f"TensorRT could not bind {name}")

    def predict(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Return an independent CPU action chunk after both transfers and inference complete."""
        if inputs.keys() != self.inputs.keys():
            raise ValueError("TensorRT input names do not match the engine")
        for name, (dtype, shape) in self.inputs.items():
            value = inputs[name]
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != shape:
                raise ValueError(f"TensorRT expects {name} with dtype {dtype} and shape {shape}")
            if dtype == np.float32 and not np.isfinite(value).all():
                raise ValueError(f"Nonfinite TensorRT input {name}")

        cuda = self._torch.cuda
        with self._lock, cuda.device(self._device), cuda.stream(self._stream):
            try:
                for name, value in inputs.items():
                    np.copyto(self._host[name].numpy(), value)
                    self._gpu[name].copy_(self._host[name], non_blocking=True)
                if not self._context.execute_async_v3(stream_handle=self._stream.cuda_stream):
                    raise RuntimeError("TensorRT execution failed")
                self._host["action"].copy_(self._gpu["action"], non_blocking=True)
            finally:
                # An enqueue failure can still leave earlier transfers in flight.
                self._stream.synchronize()
            action = self._host["action"].numpy().copy()
        if not np.isfinite(action).all():
            raise RuntimeError("TensorRT produced a nonfinite action")
        return action
