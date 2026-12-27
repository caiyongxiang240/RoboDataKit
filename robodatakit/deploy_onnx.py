"""Export a stream policy with its channel transforms and a fixed, single-request signature."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np

_EXPORT_LOCK = Lock()


def _denoise(head, obs, noise):
    """Use the trained velocity schedule with caller-supplied initial Gaussian noise."""
    import torch

    x = noise
    for t in range(head.steps, 0, -1):
        step = torch.full((1,), t, dtype=torch.long, device=obs.device)
        v = head._velocity(obs, x, step)
        clean = head.alpha[t] * x - head.sigma[t] * v
        eps = head.sigma[t] * x + head.alpha[t] * v
        x = head.alpha[t - 1] * clean + head.sigma[t - 1] * eps
    return x


def _export_module(policy, stats, schema, diffusion):
    import torch
    from torch import nn

    class Pool2x2(nn.Module):
        """Express adaptive pooling as four fixed means, including overlapping odd bins."""

        def __init__(self, height, width):
            super().__init__()
            self.rows = ((0, (height + 1) // 2), (height // 2, height))
            self.cols = ((0, (width + 1) // 2), (width // 2, width))

        def forward(self, pixels):
            rows = []
            for top, bottom in self.rows:
                bins = [
                    pixels[:, :, top:bottom, left:right].mean((2, 3), keepdim=True)
                    for left, right in self.cols
                ]
                rows.append(torch.cat(bins, dim=3))
            return torch.cat(rows, dim=2)

    class PolicyGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = deepcopy(policy)
            for name, value in stats.items():
                self.register_buffer(name, value)
            if self.policy.views:
                # Both padded convolutions halve the spatial dimensions, rounding up.
                height, width = schema["rgb_shape"][-2:]
                self.policy.encoder[4] = Pool2x2((height + 3) // 4, (width + 3) // 4)

        def forward(self, state, *optional):
            obs = (state - self.q_mean) / self.q_std
            if self.policy.views:
                # TensorRT permits uint8 at the boundary. Cast before any other operation.
                rgb = optional[0].float().reshape(*schema["rgb_shape"])
                features = self.policy.encoder(rgb / 255).reshape(1, 1, -1)
                if schema["history"] > 1:
                    padding = features.new_zeros((1, schema["history"] - 1, features.size(-1)))
                    features = torch.cat((padding, features), dim=1)
                obs = torch.cat((obs, features), dim=2)
            head = self.policy.head
            action = _denoise(head, obs, optional[-1]) if diffusion else head._predict(obs)
            return (action * self.u_std + self.u_mean).reshape(
                1, schema["horizon"], schema["action_dim"]
            )

    return PolicyGraph().eval()


class TorchRunner:
    """Restore a CPU reference from a loaded stream checkpoint and export its inference graph."""

    def __init__(self, checkpoint):
        import torch

        from .stream_train import StreamPolicy
        from .streaming import _statistics

        self.stats = _statistics(checkpoint)
        self.schema = schema = deepcopy(checkpoint["schema"])
        model = checkpoint["config"]["model"]
        self.diffusion = model == "diffusion"
        with torch.random.fork_rng(devices=[]):
            self.policy = StreamPolicy(schema, model).eval()
        self.policy.load_state_dict(checkpoint["model"])
        if any(not torch.isfinite(t).all() for t in self.policy.state_dict().values()):
            raise ValueError("the checkpoint contains non-finite model parameters")
        self.output = (np.dtype(np.float32), (1, schema["horizon"], schema["action_dim"]))
        self.inputs = {"state": (np.dtype(np.float32), (1, schema["history"], schema["state_dim"]))}
        if self.policy.views:
            self.inputs["rgb"] = (np.dtype(np.uint8), (1, *schema["rgb_shape"]))
        if self.diffusion:
            self.inputs["noise"] = self.output

    def predict(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Predict an action chunk in the original command units from raw observations."""
        import torch

        if inputs.keys() != self.inputs.keys():
            raise ValueError(f"expected inputs {list(self.inputs)}")
        tensors = {}
        for key, (dtype, shape) in self.inputs.items():
            x = inputs[key]
            if (
                not isinstance(x, np.ndarray)
                or x.shape != shape
                or x.dtype != dtype
                or (dtype == np.float32 and not np.isfinite(x).all())
            ):
                raise ValueError(f"expected finite {key} with shape {shape} and dtype {dtype}")
            tensors[key] = torch.from_numpy(np.ascontiguousarray(x))
        with torch.inference_mode():
            obs = (tensors["state"] - self.stats["q_mean"]) / self.stats["q_std"]
            rgb = tensors.get("rgb")
            if self.diffusion:
                action = _denoise(self.policy.head, self.policy._fuse(obs, rgb), tensors["noise"])
            else:
                action = self.policy.predict(obs, rgb)
            result = (action * self.stats["u_std"] + self.stats["u_mean"]).numpy()
            if not np.isfinite(result).all():
                raise ValueError("the policy returned non-finite commands")
            return result

    def export(self, path) -> None:
        """Check a self-contained ONNX graph before writing it to disk."""
        import onnx
        import torch

        graph = _export_module(self.policy, self.stats, self.schema, self.diffusion)
        args = tuple(torch.from_numpy(np.zeros(shape, dtype)) for dtype, shape in self.inputs.values())
        stream = BytesIO()
        # The fused attention kernel has no opset 17 translation. Restore the process
        # setting even if tracing fails and serialize changes made by concurrent exports.
        with _EXPORT_LOCK:
            fastpath = torch.backends.mha.get_fastpath_enabled()
            try:
                torch.backends.mha.set_fastpath_enabled(False)
                torch.onnx.export(
                    graph,
                    args,
                    stream,
                    input_names=list(self.inputs),
                    output_names=["action"],
                    opset_version=17,
                    dynamo=False,
                    external_data=False,
                )
            finally:
                torch.backends.mha.set_fastpath_enabled(fastpath)
        model = onnx.load_model_from_string(stream.getvalue())
        onnx.checker.check_model(model, full_check=True)
        if any(node.op_type.startswith("Random") for node in model.graph.node):
            raise ValueError("the policy graph must use explicit noise inputs")
        with Path(path).open("xb") as target:
            target.write(stream.getvalue())
