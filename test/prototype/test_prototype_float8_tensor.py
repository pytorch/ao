# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import copy
import unittest
from contextlib import nullcontext
from typing import Tuple

import torch
from torch.testing._internal import common_utils

from torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor import (
    PrototypeFloat8Tensor,
    _choose_quant_func_and_quantize_tensor,
)
from torchao.prototype.quantization.quant_api import (
    Float8ObservedLinear,
    Float8ObservedSoftmax,
    Float8QuantizedSoftmax,
    Float8StaticActivationFloat8WeightConfig,
)
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    quantize_,
)
from torchao.quantization.granularity import PerRow, PerTensor
from torchao.quantization.quantize_.common import IsStaticQuantizationConfig
from torchao.quantization.utils import compute_error
from torchao.testing.model_architectures import ToySingleLinearModel, ToyTwoLinearModel
from torchao.testing.utils import TorchAOIntegrationTestCase
from torchao.utils import (
    is_sm_at_least_90,
)


# copied from test/quantization/quantize_/workflows/float8/test_float8_tensor.py
class ToyConvModel(torch.nn.Module):
    def __init__(
        self, dim, in_channels, out_channels, kernel_size, bias, padding, dtype, device
    ):
        super().__init__()
        convs = {1: torch.nn.Conv1d, 2: torch.nn.Conv2d, 3: torch.nn.Conv3d}
        self.conv = convs[dim](
            in_channels,
            out_channels,
            kernel_size,
            bias=bias,
            padding=padding,
            dtype=dtype,
            device=device,
        )

    def forward(self, x):
        return self.conv(x)


class ToyLinearSoftmaxModel(torch.nn.Module):
    """A simple model with Linear followed by Softmax for testing Softmax quantization."""

    def __init__(self, input_dim, output_dim, dtype, device):
        super().__init__()
        self.linear = torch.nn.Linear(
            input_dim, output_dim, bias=False, dtype=dtype, device=device
        )
        self.softmax = torch.nn.Softmax(dim=-1)

    def forward(self, x):
        x = self.linear(x)
        x = self.softmax(x)
        return x

    def example_inputs(self, batch_size=4):
        return (
            torch.randn(
                batch_size,
                self.linear.in_features,
                dtype=self.linear.weight.dtype,
                device=self.linear.weight.device,
            ),
        )


@unittest.skipIf(not torch.cuda.is_available(), "Need CUDA available")
@unittest.skipIf(not is_sm_at_least_90(), "Need sm90+")
@common_utils.instantiate_parametrized_tests
class TestFloat8StaticActivation(TorchAOIntegrationTestCase):
    def setUp(self):
        super().setUp()
        self.dtype = torch.bfloat16
        torch.manual_seed(42)

    @common_utils.parametrize("granularity", [PerRow(), PerTensor()])
    def test_static_activation_float8_weight(self, granularity):
        """Test that static quantization matches dynamic quantization when using the same scale"""
        torch.compiler.reset()

        dtype = self.dtype

        M, N, K = 32, 32, 32
        input_tensor = torch.randn(M, K, dtype=dtype, device="cuda")

        model = torch.nn.Linear(K, N, bias=False).eval().to(device="cuda", dtype=dtype)
        model_static_quant = copy.deepcopy(model)
        model_dynamic_quant = copy.deepcopy(model)

        # Apply dynamic quantization
        dynamic_config = Float8DynamicActivationFloat8WeightConfig(
            granularity=granularity,
        )
        quantize_(model_dynamic_quant, dynamic_config)

        dynamic_out_eager = model_dynamic_quant(input_tensor)
        model_dynamic_quant = torch.compile(model_dynamic_quant, fullgraph=True)
        dynamic_out_compile = model_dynamic_quant(input_tensor)

        # Get activation scale from dynamic quantization
        float8_input = _choose_quant_func_and_quantize_tensor(
            input_tensor, model_dynamic_quant.weight.act_quant_kwargs
        )
        static_config = Float8StaticActivationFloat8WeightConfig(
            act_quant_scale=float8_input.scale.detach().clone(),
            granularity=granularity,
        )
        quantize_(model_static_quant, static_config)

        # Verify weight is PrototypeFloat8Tensor
        self.assertIsInstance(model_static_quant.weight, PrototypeFloat8Tensor)
        self.assertIsNotNone(model_static_quant.weight.act_quant_scale)
        self.assertIsNotNone(model_static_quant.weight.act_quant_kwargs)

        static_out_eager = model_static_quant(input_tensor)
        model_static_quant = torch.compile(model_static_quant, fullgraph=True)
        static_out_compile = model_static_quant(input_tensor)

        sqnr_static_vs_dynamic_eager = compute_error(
            dynamic_out_eager, static_out_eager
        )
        sqnr_static_vs_dynamic_compile = compute_error(
            dynamic_out_compile, static_out_compile
        )
        self.assertGreater(
            sqnr_static_vs_dynamic_eager,
            40,
            "SQNR of static v.s. dynamic (eager) should be > 40 dB",
        )
        self.assertGreater(
            sqnr_static_vs_dynamic_compile,
            40,
            "SQNR of static v.s. dynamic (compile) should be > 40 dB",
        )

    @common_utils.parametrize("granularity", [PerRow(), PerTensor()])
    def test_creation_and_attributes(self, granularity):
        """Test tensor creation, dtypes, and attributes"""
        M, N, K = 32, 32, 32
        dtype = self.dtype

        input_tensor = torch.randn(M, K, dtype=dtype, device="cuda")
        linear = torch.nn.Linear(K, N, bias=False, dtype=dtype, device="cuda")

        # First get a scale from dynamic quantization
        dynamic_config = Float8DynamicActivationFloat8WeightConfig(
            granularity=granularity,
        )
        model_dynamic = copy.deepcopy(linear)
        quantize_(model_dynamic, dynamic_config)

        quantized_input = _choose_quant_func_and_quantize_tensor(
            input_tensor, model_dynamic.weight.act_quant_kwargs
        )

        static_config = Float8StaticActivationFloat8WeightConfig(
            act_quant_scale=quantized_input.scale.detach().clone(),
            granularity=granularity,
        )
        quantize_(linear, static_config)

        w = linear.weight

        # Verify attributes
        self.assertEqual(w.shape, (N, K))
        self.assertEqual(w.qdata.dtype, torch.float8_e4m3fn)
        self.assertIsInstance(w, PrototypeFloat8Tensor)
        self.assertIsNotNone(w.act_quant_kwargs)
        self.assertIsNotNone(w.act_quant_scale)

        # Check scale shape based on granularity
        if isinstance(granularity, PerRow):
            self.assertEqual(w.scale.shape, (N, 1))
        elif isinstance(granularity, PerTensor):
            self.assertEqual(w.scale.shape, (1, 1))

    @common_utils.parametrize("dtype", [torch.bfloat16, torch.float32])
    @common_utils.parametrize("compile", [True, False])
    @common_utils.parametrize("inference_mode", [True, False])
    # test for 2D/3D conv
    # Inputs are (N, C_in, C_out, (D, H, W), kernel_size or
    # (N, C_in, C_out, (H, W), kernel_size
    @common_utils.parametrize(
        "sizes",
        [
            (1, 160, 320, (3, 194, 130), 3),
            # Note: kernel_size can't be 1, otherwise
            # the weight will be channels_last even though
            # it's contiguous because of the value of
            # stride
            (1, 320, 640, (96, 64), 3),
        ],
    )
    def test_fp8_conv_variants(
        self,
        dtype: torch.dtype,
        compile: bool,
        inference_mode: bool,
        sizes: Tuple,
    ):
        torch.compiler.reset()
        granularity = PerTensor()
        N, C_in, C_out, spatial_dims, kernel_size = sizes
        dim = len(spatial_dims)
        convs = {1: torch.nn.Conv1d, 2: torch.nn.Conv2d, 3: torch.nn.Conv3d}
        assert dim in convs, f"Unsupported dim: {dim}"
        conv_class = convs[dim]
        _is_conv = lambda m, fqn: isinstance(m, conv_class)

        input_tensor = torch.randn(N, C_in, *spatial_dims, dtype=dtype, device="cuda")

        model = ToyConvModel(
            dim,
            C_in,
            C_out,
            kernel_size,
            bias=False,
            padding=0,
            dtype=dtype,
            device="cuda",
        ).eval()

        channels_last_memory_format = (
            torch.channels_last_3d if dim == 3 else torch.channels_last
        )
        input_tensor = input_tensor.to(memory_format=channels_last_memory_format)
        model = model.to(memory_format=channels_last_memory_format)

        quantized_model = copy.deepcopy(model)

        dynamic_config = Float8DynamicActivationFloat8WeightConfig(
            granularity=granularity,
        )
        model_dynamic_quant = copy.deepcopy(model)
        quantize_(model_dynamic_quant, dynamic_config, filter_fn=_is_conv)
        # Get activation scale from dynamic quantization
        tmp_input_tensor = _choose_quant_func_and_quantize_tensor(
            input_tensor.clone(), model_dynamic_quant.conv.weight.act_quant_kwargs
        )
        config = Float8StaticActivationFloat8WeightConfig(
            act_quant_scale=tmp_input_tensor.scale.detach().clone(),
            granularity=granularity,
        )
        quantize_(quantized_model, config, filter_fn=_is_conv)

        if compile:
            quantized_model = torch.compile(quantized_model, fullgraph=True)

        inference_mode_ctx = torch.inference_mode() if inference_mode else nullcontext()
        with inference_mode_ctx:
            output_original = model(input_tensor)
            output_quantized = quantized_model(input_tensor)

        error = compute_error(output_original, output_quantized)
        assert compute_error(output_original, output_quantized) > 20, (
            f"Quantization error is too high got a SQNR of {error}"
        )

    def test_static_quant_flow_with_observers(self):
        """
        Test the full static quantization flow following the AWQ-style API.

        This follows the AWQ pattern:
        1. Prepare model by inserting observers (step="prepare")
        2. Calibrate with representative data
        3. Convert observed model to quantized model (step="convert")
        """
        torch.compiler.reset()
        torch.manual_seed(42)

        dtype = self.dtype

        # Create model
        model = ToyTwoLinearModel(
            input_dim=64, hidden_dim=64, output_dim=32, dtype=dtype, device="cuda"
        ).eval()
        example_inputs = model.example_inputs(batch_size=4)

        # Get reference output before quantization
        before_quant = model(*example_inputs)

        # Step 1: Prepare model by inserting observers
        quantize_(model, Float8StaticActivationFloat8WeightConfig(step="prepare"))

        # Verify observers were inserted
        self.assertIsInstance(model.linear1, Float8ObservedLinear)
        self.assertIsInstance(model.linear2, Float8ObservedLinear)

        # Step 2: Calibrate with representative data
        for _ in range(10):
            model(*example_inputs)

        # Step 3: Convert observed model to quantized model
        quantize_(model, Float8StaticActivationFloat8WeightConfig(step="convert"))

        # Verify quantization was applied
        self.assertIsInstance(model.linear1.weight, PrototypeFloat8Tensor)
        self.assertIsInstance(model.linear2.weight, PrototypeFloat8Tensor)
        self.assertIsNotNone(model.linear1.weight.act_quant_scale)
        self.assertIsNotNone(model.linear2.weight.act_quant_scale)

        # Test inference
        after_quant = model(*example_inputs)

        # Verify quantization quality
        error = compute_error(before_quant, after_quant)
        self.assertGreater(
            error,
            20,
            f"SQNR of quantized vs original should be > 20 dB, got {error}",
        )

        # Test with torch.compile
        model_compiled = torch.compile(model, fullgraph=True)
        after_quant_compiled = model_compiled(*example_inputs)

        error_compiled = compute_error(before_quant, after_quant_compiled)
        self.assertGreater(
            error_compiled,
            20,
            f"SQNR of compiled quantized vs original should be > 20 dB, got {error_compiled}",
        )

    def test_config_implements_static_quant_protocol(self):
        """Test that Float8StaticActivationFloat8WeightConfig implements IsStaticQuantizationConfig protocol"""
        config = Float8StaticActivationFloat8WeightConfig(act_quant_scale=None)

        # Check protocol implementation
        self.assertTrue(isinstance(config, IsStaticQuantizationConfig))
        self.assertTrue(hasattr(config, "act_quant_scale"))
        self.assertTrue(hasattr(config, "get_act_quant_kwargs"))

        # Verify get_act_quant_kwargs returns correct type
        act_quant_kwargs = config.get_act_quant_kwargs()
        self.assertIsNotNone(act_quant_kwargs)

    @common_utils.parametrize("input_shape", [(4, 64), (2, 4, 64)])
    def test_static_quant_with_output_quantization(self, input_shape):
        """
        Test static quantization with output quantization enabled.

        When quantize_and_dequantize_output=True:
        1. An output observer is created during prepare step
        2. The output of the linear layer is quantized to float8 after scaled_mm
        3. The output is then dequantized back to original dtype

        Tests both 2D (batch_size, input_dim) and 3D (batch_size, seq_len, input_dim) inputs.
        """
        torch.compiler.reset()
        torch.manual_seed(42)

        dtype = self.dtype

        # Create model
        model = ToySingleLinearModel(
            input_dim=64, output_dim=32, dtype=dtype, device="cuda"
        ).eval()
        example_inputs = (torch.randn(*input_shape, dtype=dtype, device="cuda"),)

        # Get reference output before quantization
        before_quant = model(*example_inputs)

        # Step 1: Prepare model by inserting observers with output quantization
        quantize_(
            model,
            Float8StaticActivationFloat8WeightConfig(
                step="prepare", quantize_and_dequantize_output=True
            ),
        )

        # Verify observers were inserted including output observers
        self.assertIsInstance(model.linear1, Float8ObservedLinear)
        self.assertIsNotNone(model.linear1.output_act_obs)

        # Step 2: Calibrate with representative data
        for _ in range(10):
            model(*example_inputs)

        # Step 3: Convert observed model to quantized model
        quantize_(model, Float8StaticActivationFloat8WeightConfig(step="convert"))

        # Verify quantization was applied including output quantization params
        self.assertIsInstance(model.linear1.weight, PrototypeFloat8Tensor)
        self.assertIsNotNone(model.linear1.weight.act_quant_scale)
        self.assertIsNotNone(model.linear1.weight.output_act_quant_scale)
        self.assertIsNotNone(model.linear1.weight.output_act_quant_kwargs)

        # Test inference - output should be a regular tensor (dequantized)
        after_quant = model(*example_inputs)

        # The output should be a regular tensor since we dequantize after quantizing
        self.assertNotIsInstance(after_quant, PrototypeFloat8Tensor)
        self.assertEqual(after_quant.dtype, dtype)

        # Verify quantization quality
        error = compute_error(before_quant, after_quant)
        self.assertGreater(
            error,
            15,
            f"SQNR of quantized vs original should be > 15 dB, got {error}",
        )

        # Test with torch.compile
        model_compiled = torch.compile(model, fullgraph=True)
        after_quant_compiled = model_compiled(*example_inputs)

        self.assertNotIsInstance(after_quant_compiled, PrototypeFloat8Tensor)
        self.assertEqual(after_quant_compiled.dtype, dtype)
        error_compiled = compute_error(before_quant, after_quant_compiled)
        self.assertGreater(
            error_compiled,
            15,
            f"SQNR of compiled quantized vs original should be > 15 dB, got {error_compiled}",
        )

    @common_utils.parametrize("granularity", [PerRow(), PerTensor()])
    def test_module_path(self, granularity):
        dtype = self.dtype
        K, N = 32, 32
        input_tensor = torch.randn(1, K, dtype=dtype, device="cuda")
        linear = torch.nn.Linear(K, N, bias=False, dtype=dtype, device="cuda")

        # Get activation scale from dynamic quantization
        dynamic_config = Float8DynamicActivationFloat8WeightConfig(
            granularity=granularity,
        )
        model_dynamic = copy.deepcopy(linear)
        quantize_(model_dynamic, dynamic_config)

        quantized_input = _choose_quant_func_and_quantize_tensor(
            input_tensor, model_dynamic.weight.act_quant_kwargs
        )

        static_config = Float8StaticActivationFloat8WeightConfig(
            act_quant_scale=quantized_input.scale.detach().clone(),
            granularity=granularity,
        )
        quantize_(linear, static_config)

        self.assertEqual(
            str(type(linear.weight)),
            "<class 'torchao.prototype.quantization.float8_static_quant.prototype_float8_tensor.PrototypeFloat8Tensor'>",
        )

    def test_create_tensor_out_of_inference_mode(self):
        # Test https://github.com/pytorch/pytorch/issues/170419
        dtype = self.dtype
        linear = torch.nn.Linear(32, 48, bias=True, device="cuda", dtype=dtype)
        linear.eval()
        linear.requires_grad_(False)

        # Get activation scale from dynamic quantization
        input_tensor = torch.randn(16, 32, dtype=dtype, device="cuda")
        dynamic_config = Float8DynamicActivationFloat8WeightConfig(
            granularity=PerTensor()
        )
        linear_dynamic = copy.deepcopy(linear)
        quantize_(linear_dynamic, dynamic_config)
        quantized_input = _choose_quant_func_and_quantize_tensor(
            input_tensor, linear_dynamic.weight.act_quant_kwargs
        )

        quantize_(
            linear,
            Float8StaticActivationFloat8WeightConfig(
                act_quant_scale=quantized_input.scale.detach().clone(),
                granularity=PerTensor(),
            ),
        )

        # Forward pass inside inference_mode should work
        with torch.inference_mode():
            output = linear(input_tensor)
            self.assertEqual(output.shape, (16, 48))
            self.assertEqual(output.dtype, dtype)

    def test_static_quant_softmax(self):
        """Test end-to-end static quantization of Softmax with SQNR and compile."""
        torch.compiler.reset()
        torch.manual_seed(42)

        dtype = self.dtype

        model = ToyLinearSoftmaxModel(
            input_dim=64, output_dim=32, dtype=dtype, device="cuda"
        ).eval()
        example_inputs = model.example_inputs(batch_size=4)
        before_quant = model(*example_inputs)

        def linear_or_softmax_filter(module, fqn):
            return isinstance(module, (torch.nn.Linear, torch.nn.Softmax))

        quantize_(
            model,
            Float8StaticActivationFloat8WeightConfig(step="prepare"),
            filter_fn=linear_or_softmax_filter,
        )
        self.assertIsInstance(model.linear, Float8ObservedLinear)
        self.assertIsInstance(model.softmax, Float8ObservedSoftmax)

        # Calibration loop: needed for linear observers to collect min/max stats.
        # For softmax, this only records the input device (scale is fixed).
        for _ in range(10):
            model(*example_inputs)

        def observed_filter(module, fqn):
            return isinstance(module, (Float8ObservedLinear, Float8ObservedSoftmax))

        quantize_(
            model,
            Float8StaticActivationFloat8WeightConfig(step="convert"),
            filter_fn=observed_filter,
        )
        self.assertIsInstance(model.linear.weight, PrototypeFloat8Tensor)
        self.assertIsInstance(model.softmax, Float8QuantizedSoftmax)
        self.assertIsNotNone(model.softmax.output_act_quant_scale)
        self.assertIsNotNone(model.softmax.output_act_quant_kwargs)

        after_quant = model(*example_inputs)
        self.assertNotIsInstance(after_quant, PrototypeFloat8Tensor)
        self.assertEqual(after_quant.dtype, dtype)

        error = compute_error(before_quant, after_quant)
        self.assertGreater(error, 15, f"SQNR should be > 15 dB, got {error}")

        # torch.compile
        model_compiled = torch.compile(model, fullgraph=True)
        after_quant_compiled = model_compiled(*example_inputs)
        self.assertNotIsInstance(after_quant_compiled, PrototypeFloat8Tensor)
        self.assertEqual(after_quant_compiled.dtype, dtype)
        error_compiled = compute_error(before_quant, after_quant_compiled)
        self.assertGreater(
            error_compiled, 15, f"Compiled SQNR should be > 15 dB, got {error_compiled}"
        )

    def test_static_quant_softmax_device_and_dims(self):
        """Test Float8QuantizedSoftmax with different devices and input dimensions."""
        torch.compiler.reset()
        torch.manual_seed(42)

        dtype = self.dtype

        input_shapes = [
            (4, 32),  # 2D
            (2, 4, 32),  # 3D
            (2, 2, 4, 32),  # 4D
        ]
        for device in ["cpu", "cuda"]:
            for shape in input_shapes:
                container = torch.nn.ModuleDict({"softmax": torch.nn.Softmax(dim=-1)})

                def softmax_filter(module, fqn):
                    return isinstance(module, torch.nn.Softmax)

                quantize_(
                    container,
                    Float8StaticActivationFloat8WeightConfig(step="prepare"),
                    filter_fn=softmax_filter,
                )

                x = torch.randn(shape, dtype=dtype, device=device)
                container.softmax(x)

                def obs_filter(module, fqn):
                    return isinstance(module, Float8ObservedSoftmax)

                quantize_(
                    container,
                    Float8StaticActivationFloat8WeightConfig(step="convert"),
                    filter_fn=obs_filter,
                )

                self.assertIsInstance(container.softmax, Float8QuantizedSoftmax)
                self.assertEqual(
                    container.softmax.output_act_quant_scale.device.type,
                    device,
                    f"Scale device mismatch for {device}, shape {shape}",
                )

                output = container.softmax(x)
                self.assertEqual(output.device.type, device)
                self.assertEqual(output.shape, shape)
                self.assertEqual(output.dtype, dtype)


class TestFloat8StaticActivationExtraReprGolden(common_utils.TestCase):
    """Golden reprs for the two FP8 static patch sites (RFC ao#5039 PR-B).

    Strings captured from the pre-refactor inline assignments; the refactor
    must keep repr() character-for-char identical. Runs on CPU.
    """

    def test_direct_path_extra_repr_golden(self):
        """Covers the step=None (direct quantization) branch site."""
        torch.manual_seed(0)
        m = torch.nn.Linear(64, 128, bias=True, dtype=torch.bfloat16)
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        y_ref = m(x).detach().clone()

        config = Float8StaticActivationFloat8WeightConfig(
            act_quant_scale=torch.tensor([[1.0]], dtype=torch.float32),
            granularity=PerTensor(),
        )
        quantize_(m, config)

        assert isinstance(m.weight, PrototypeFloat8Tensor)
        assert repr(m) == (
            "Linear(in_features=64, out_features=128, "
            "weight=PrototypeFloat8Tensor("
            "self.act_quant_kwargs=QuantizeTensorToFloat8Kwargs("
            "float8_dtype=torch.float8_e4m3fn, granularity=PerTensor(), "
            "mm_config=Float8MMConfig(emulate=False, use_fast_accum=True, "
            "pad_inner_dim=False), hp_value_lb=None, hp_value_ub=None, "
            "kernel_preference=<KernelPreference.AUTO: 'auto'>), "
            "self.block_size=[128, 64], "
            "self.mm_config=Float8MMConfig(emulate=False, use_fast_accum=True, "
            "pad_inner_dim=False), self.scale.shape=torch.Size([1, 1]), "
            "self.kernel_preference=<KernelPreference.AUTO: 'auto'>))"
        )
        assert compute_error(y_ref, m(x)) > 15.0

    def test_convert_path_extra_repr_golden(self):
        """Covers the step=convert branch site (freshly created Linear)."""
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 128, bias=True, dtype=torch.bfloat16)
        )
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        y_ref = model(x).detach().clone()

        quantize_(
            model,
            Float8StaticActivationFloat8WeightConfig(
                step="prepare", granularity=PerTensor()
            ),
        )
        with torch.no_grad():
            model(x)  # calibration
        quantize_(
            model,
            Float8StaticActivationFloat8WeightConfig(
                step="convert", granularity=PerTensor()
            ),
        )

        assert isinstance(model[0].weight, PrototypeFloat8Tensor)
        assert repr(model[0]) == (
            "Linear(in_features=64, out_features=128, "
            "weight=PrototypeFloat8Tensor("
            "self.act_quant_kwargs=QuantizeTensorToFloat8Kwargs("
            "float8_dtype=torch.float8_e4m3fn, granularity=PerTensor(), "
            "mm_config=Float8MMConfig(emulate=False, use_fast_accum=True, "
            "pad_inner_dim=False), hp_value_lb=None, hp_value_ub=None, "
            "kernel_preference=<KernelPreference.AUTO: 'auto'>), "
            "self.block_size=[128, 64], "
            "self.mm_config=Float8MMConfig(emulate=False, use_fast_accum=True, "
            "pad_inner_dim=False), self.scale.shape=torch.Size([1, 1]), "
            "self.kernel_preference=<KernelPreference.AUTO: 'auto'>))"
        )
        assert compute_error(y_ref, model(x)) > 15.0


if __name__ == "__main__":
    common_utils.run_tests()
