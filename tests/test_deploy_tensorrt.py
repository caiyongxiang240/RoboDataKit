"""Exercise TensorRT contracts on CPU and the native engine on an opt-in NVIDIA host."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from robodatakit.deploy_tensorrt import TensorRTRunner, build_engine


class TensorRTContracts(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.graph, self.output = Path(tmp.name) / "model.onnx", Path(tmp.name) / "model.plan"
        self.graph.write_bytes(b"graph")

        self.trt, self.torch = MagicMock(__version__="10.13.0"), MagicMock(__version__="2.8.0")
        modules = patch.dict(sys.modules, tensorrt=self.trt, torch=self.torch)
        modules.start()
        self.addCleanup(modules.stop)
        self.torch.version.cuda = "12.8"
        self.torch.cuda.get_device_name.return_value = "test GPU"
        self.torch.cuda.get_device_capability.return_value = (8, 9)
        self.builder = self.trt.Builder.return_value
        self.builder.build_serialized_network.return_value = b"plan"
        self.engine = self.trt.Runtime.return_value.deserialize_cuda_engine.return_value
        self.context = self.engine.create_execution_context.return_value
        self.engine.num_io_tensors = 2
        self.engine.get_tensor_name.side_effect = ["action", "state"]
        self.engine.get_tensor_mode.side_effect = [
            self.trt.TensorIOMode.OUTPUT,
            self.trt.TensorIOMode.INPUT,
        ]
        self.engine.get_tensor_dtype.return_value = self.trt.DataType.FLOAT
        self.engine.get_tensor_shape.return_value = (1, 2, 3)
        self.engine.get_tensor_location.return_value = self.trt.TensorLocation.DEVICE
        self.engine.get_tensor_format.return_value = self.trt.TensorFormat.LINEAR

    def test_options_and_capability_errors_precede_publication(self):
        for options in ({"precision": "int8"}, {"workspace_mib": 0}, {"workspace_mib": True}):
            with self.assertRaises(ValueError):
                build_engine(self.graph, self.output, **options)
        self.torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "CUDA device"):
            build_engine(self.graph, self.output)
        self.torch.cuda.is_available.return_value = True
        self.builder.platform_has_fast_fp16 = False
        with self.assertRaisesRegex(RuntimeError, "FP16"):
            build_engine(self.graph, self.output, precision="fp16")
        self.trt.__version__ = "11.0"
        with self.assertRaisesRegex(RuntimeError, "10.x"):
            build_engine(self.graph, self.output)
        self.assertFalse(self.output.exists())

    def test_parser_and_builder_failures_leave_no_engine(self):
        parser = self.trt.OnnxParser.return_value
        parser.parse.return_value = False
        parser.num_errors = 1
        parser.get_error.return_value = "Unsupported operator"
        with self.assertRaisesRegex(RuntimeError, "Unsupported operator"):
            build_engine(self.graph, self.output)
        parser.parse.return_value = True
        self.builder.build_serialized_network.return_value = None
        with self.assertRaisesRegex(RuntimeError, "could not build"):
            build_engine(self.graph, self.output)
        self.assertFalse(self.output.exists())

    def test_build_options_and_environment_guard(self):
        metadata = build_engine(self.graph, self.output, precision="fp16", workspace_mib=64)
        self.assertEqual(self.output.read_bytes(), b"plan")
        config = self.builder.create_builder_config.return_value
        config.set_memory_pool_limit.assert_called_once_with(self.trt.MemoryPoolType.WORKSPACE, 64 << 20)
        config.set_flag.assert_called_once_with(self.trt.BuilderFlag.FP16)
        config.clear_flag.assert_called_once_with(self.trt.BuilderFlag.TF32)
        self.assertEqual(json.loads(json.dumps(metadata)), metadata)
        with self.assertRaises(FileExistsError):
            build_engine(self.graph, self.output)
        for field in ("gpu", "capability", "tensorrt", "cuda", "torch"):
            with self.assertRaisesRegex(ValueError, field):
                TensorRTRunner(b"plan", dict(metadata, **{field: "different"}))
        self.trt.Runtime.assert_not_called()

    def test_dynamic_tensor_rejected_before_allocation(self):
        metadata = build_engine(self.graph, self.output)
        self.engine.get_tensor_shape.return_value = (1, -1, 3)
        with self.assertRaisesRegex(ValueError, "static"):
            TensorRTRunner(b"plan", metadata)
        self.torch.empty.assert_not_called()

    def test_host_buffer_reuse_keeps_prior_results_independent(self):
        metadata = build_engine(self.graph, self.output)
        config = self.builder.create_builder_config.return_value
        config.set_flag.assert_not_called()
        config.clear_flag.assert_called_once_with(self.trt.BuilderFlag.TF32)
        runner = TensorRTRunner(b"plan", metadata)
        state = np.ones((1, 2, 3), dtype=np.float32)
        output = np.zeros_like(state)
        self.torch.empty.return_value.numpy.side_effect = [np.empty_like(state), output] * 3
        first = runner.predict({"state": state})
        output.fill(2)
        second = runner.predict({"state": state})
        output.fill(np.nan)
        with self.assertRaisesRegex(RuntimeError, "nonfinite action"):
            runner.predict({"state": state})
        np.testing.assert_array_equal(first, np.zeros_like(state))
        np.testing.assert_array_equal(second, 2 * state)
        self.assertEqual(self.torch.cuda.Stream.return_value.synchronize.call_count, 3)

    def test_invalid_inputs_and_enqueue_failure(self):
        metadata = build_engine(self.graph, self.output)
        runner = TensorRTRunner(b"plan", metadata)
        self.assertEqual(runner.output, (np.dtype(np.float32), (1, 2, 3)))
        self.assertEqual(runner.inputs, {"state": runner.output})
        state = np.ones((1, 2, 3), dtype=np.float32)
        for value in (state[0], state.astype(np.float64), state * np.nan):
            with self.assertRaises(ValueError):
                runner.predict({"state": value})
        with self.assertRaises(ValueError):
            runner.predict({})
        self.context.execute_async_v3.assert_not_called()
        self.torch.empty.return_value.numpy.return_value = np.empty_like(state)
        self.context.execute_async_v3.return_value = False
        with self.assertRaisesRegex(RuntimeError, "execution failed"):
            runner.predict({"state": state})
        self.torch.cuda.Stream.return_value.synchronize.assert_called_once()


@unittest.skipUnless(os.environ.get("ROBODATAKIT_TEST_TENSORRT") == "1", "Requires an NVIDIA GPU")
class NativeTensorRT(unittest.TestCase):
    def test_multimodal_engine_round_trip(self):
        from onnx import TensorProto, checker, helper, save

        shape = [1, 1, 3]
        tensor = helper.make_tensor_value_info
        graph = helper.make_graph(
            [
                helper.make_node("Cast", ["rgb"], ["pixels"], to=TensorProto.FLOAT),
                helper.make_node("Reshape", ["pixels", "shape"], ["color"]),
                helper.make_node("Add", ["state", "color"], ["fused"]),
                helper.make_node("Add", ["fused", "noise"], ["action"]),
            ],
            "policy",
            [
                tensor("state", TensorProto.FLOAT, shape),
                tensor("rgb", TensorProto.UINT8, [1, 1, 3, 1, 1]),
                tensor("noise", TensorProto.FLOAT, shape),
            ],
            [tensor("action", TensorProto.FLOAT, shape)],
            [helper.make_tensor("shape", TensorProto.INT64, [3], shape)],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        checker.check_model(model)
        with TemporaryDirectory() as tmp:
            source, plan = Path(tmp) / "model.onnx", Path(tmp) / "model.plan"
            save(model, source)
            metadata = build_engine(source, plan)
            runner = TensorRTRunner(plan.read_bytes(), metadata)
            state = np.ones(shape, dtype=np.float32)
            rgb = np.arange(3, dtype=np.uint8).reshape(1, 1, 3, 1, 1)
            first = runner.predict(dict(state=state, rgb=rgb, noise=-state))
            second = runner.predict(dict(state=state, rgb=rgb, noise=state))
            np.testing.assert_array_equal(first, rgb.reshape(shape))
            np.testing.assert_array_equal(second, rgb.reshape(shape) + 2)
