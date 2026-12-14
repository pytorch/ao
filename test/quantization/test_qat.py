# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# mypy: ignore-errors
# This test takes a long time to run

import copy
import unittest
import warnings
from typing import List, Type

import torch
import torch.nn.functional as F
from torch.ao.quantization.fx._decomposed import quantized_decomposed_lib  # noqa: F401
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
)

from torchao import quantize_
from torchao.core.config import AOBaseConfig
from torchao.float8.config import e4m3_dtype
from torchao.prototype.quantization import (
    IntxStaticActQATConfig,
    IntxStaticActQATLinear,
)
from torchao.quantization import Float8Tensor
from torchao.quantization.granularity import (
    Granularity,
    PerAxis,
    PerGroup,
    PerRow,
    PerTensor,
    PerToken,
)
from torchao.quantization.linear_quant_modules import (
    _replace_linear_8da4w,
    _replace_linear_int4,
)
from torchao.quantization.qat import TwoStepQuantizer
from torchao.quantization.qat.api import (
    ComposableQATQuantizer,
    FromIntXQuantizationAwareTrainingConfig,
    IntXQuantizationAwareTrainingConfig,
    QATConfig,
    QATStep,
    initialize_fake_quantizers,
)
from torchao.quantization.qat.embedding import (
    FakeQuantizedEmbedding,
)
from torchao.quantization.qat.fake_quantize_config import (
    Float8FakeQuantizeConfig,
    Int4WeightFakeQuantizeConfig,
    IntxFakeQuantizeConfig,
)
from torchao.quantization.qat.fake_quantizer import (
    Float8FakeQuantizer,
    Int4WeightFakeQuantizer,
    IntxFakeQuantizer,
)
from torchao.quantization.qat.linear import (
    FakeQuantizedLinear,
    Float8ActInt4WeightQATQuantizer,
    Int4WeightOnlyQATLinear,
    Int8DynActInt4WeightQATLinear,
)
from torchao.quantization.qat.utils import (
    _fake_quantize_per_channel_group,
    _fake_quantize_per_token,
    _get_qmin_qmax,
)
from torchao.quantization.quant_api import (
    Float8DynamicActivationFloat8WeightConfig,
    Float8DynamicActivationInt4WeightConfig,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    Int8DynamicActivationIntxWeightConfig,
    Int8WeightOnlyConfig,
    IntxWeightOnlyConfig,
)
from torchao.quantization.quant_primitives import (
    _DTYPE_TO_QVALUE_BOUNDS,
    MappingType,
    TorchAODType,
    ZeroPointDomain,
    _fake_quantize_affine,
    choose_qparams_affine,
    choose_qparams_affine_with_min_max,
    dequantize_affine,
    quantize_affine,
)
from torchao.quantization.quantize_.workflows import Int4PackingFormat
from torchao.quantization.utils import (
    _get_per_token_block_size,
    compute_error,
    get_group_qparams_symmetric,
    get_groupwise_affine_qparams,
    groupwise_affine_quantize_tensor,
)
from torchao.testing.utils import skip_if_xpu
from torchao.utils import (
    _is_mslk_available,
    get_current_accelerator_device,
    is_fbcode,
    is_MI300,
    is_MI350,
    is_sm_at_least_89,
)

# TODO: put this in a common test utils file
_CUDA_IS_AVAILABLE = torch.cuda.is_available()
_DEVICE = (
    get_current_accelerator_device() if torch.accelerator.is_available() else "cpu"
)


class Sub(torch.nn.Module):
    def __init__(self, bias: bool = False):
        super().__init__()
        self.linear = torch.nn.Linear(256, 256, bias=bias).to(torch.float)

    def example_inputs(self):
        return (torch.randn(1, 256).to(torch.float),)

    def forward(self, x):
        return self.linear(x)


class M(torch.nn.Module):
    def __init__(self, bias: bool = False):
        super().__init__()
        self.linear1 = torch.nn.Linear(512, 256, bias=bias).to(torch.float)
        self.sub = Sub(bias=bias)
        self.linear2 = torch.nn.Linear(256, 512, bias=bias).to(torch.float)

    def example_inputs(self, device: torch.device = None):
        return (torch.randn((1, 512), device=device).to(torch.float),)

    def _get_all_weight_scales(self) -> List[torch.Tensor]:
        return [
            self.linear1.weight_fake_quantizer.scale,
            self.sub.linear.weight_fake_quantizer.scale,
            self.linear2.weight_fake_quantizer.scale,
        ]

    def _get_all_weight_zero_points(self) -> List[torch.Tensor]:
        return [
            self.linear1.weight_fake_quantizer.zero_point,
            self.sub.linear.weight_fake_quantizer.zero_point,
            self.linear2.weight_fake_quantizer.zero_point,
        ]

    def _get_all_weight_qparams(self) -> List[torch.Tensor]:
        return self._get_all_weight_scales() + self._get_all_weight_zero_points()

    def forward(self, x):
        x = self.linear1(x)
        x = self.sub(x)
        x = self.linear2(x)
        return x


class M2(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 512)

    def example_inputs(self):
        return (torch.randint(1, 10, (1, 512)),)

    def forward(self, x):
        return self.embedding(x)


class M3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 512)
        self.linear1 = torch.nn.Linear(512, 256, bias=False).to(torch.float)
        self.linear2 = torch.nn.Linear(256, 512, bias=False).to(torch.float)
        self.relu = torch.nn.ReLU()

    def example_inputs(self):
        return (torch.randint(1, 10, (1, 512)),)

    def forward(self, x):
        x = self.embedding(x)
        x = self.linear1(x)
        x = self.linear2(x)
        x = self.relu(x)
        return x


class M4(torch.nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.dtype = dtype
        self.linear = torch.nn.Linear(512, 256, bias=False).to(dtype)

    def example_inputs(self):
        return (torch.randn(1, 512).to(self.dtype),)

    def forward(self, x):
        return self.linear(x)


class ModelWithLinearBias(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = torch.nn.Linear(512, 256, bias=True)
        self.linear2 = torch.nn.Linear(256, 512, bias=True)

    def example_inputs(self):
        return (torch.randn(1, 512),)

    def forward(self, x):
        x = self.linear1(x)
        x = self.linear2(x)
        return x


class TestQAT(TestCase):
    SEED = 123

    def test_fake_quantize_per_channel_group(self):
        n_bit = 4
        (qmin, qmax) = _get_qmin_qmax(n_bit)
        group_size = 128

        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256).requires_grad_()
        (s, zp) = get_group_qparams_symmetric(x, n_bit, group_size)
        zp = zp.to(torch.int32)
        x2 = copy.deepcopy(x)

        # fake quant op
        out = _fake_quantize_per_channel_group(
            x,
            s,
            zp,
            qmin,
            qmax,
            group_size,
        )
        out.sum().backward()

        # compare against PTQ ops
        out_ptq = torch.ops.quantized_decomposed.quantize_per_channel_group(
            x2,
            s,
            zp,
            qmin,
            qmax,
            torch.int8,
            group_size,
        )
        out_ptq = torch.ops.quantized_decomposed.dequantize_per_channel_group(
            out_ptq,
            s,
            zp,
            qmin,
            qmax,
            torch.int8,
            group_size,
            torch.float32,
        )
        torch.testing.assert_close(out, out_ptq, atol=0, rtol=0)

    def test_fake_quantize_per_token(self):
        (qmin, qmax) = _get_qmin_qmax(8)

        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256).requires_grad_()
        x2 = copy.deepcopy(x)
        block_size = _get_per_token_block_size(x)
        (s, zp) = choose_qparams_affine(
            x,
            mapping_type=MappingType.ASYMMETRIC,
            block_size=block_size,
            target_dtype=torch.int8,
            quant_min=-128,
            quant_max=127,
            scale_dtype=torch.float32,
            zero_point_dtype=torch.int32,
        )

        # fake quant op
        out = _fake_quantize_per_token(x, s, zp, qmin, qmax)
        out.sum().backward()

        # compare against PTQ ops
        out_ptq = quantize_affine(
            x2,
            block_size,
            s,
            zp,
            torch.int8,
            qmin,
            qmax,
        )
        out_ptq = dequantize_affine(
            out_ptq,
            block_size,
            s,
            zp,
            torch.int8,
            qmin,
            qmax,
            output_dtype=torch.float32,
        )
        torch.testing.assert_close(out, out_ptq, atol=0, rtol=0)

    def test_fake_quantize_per_token_symmetric(self):
        """Test symmetric per-token fake quantization against PTQ ops."""
        qmin, qmax = _get_qmin_qmax(8)
        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256).requires_grad_()
        x2 = copy.deepcopy(x)
        fake_quantizer = IntxFakeQuantizer(
            IntxFakeQuantizeConfig(torch.int8, PerToken(), is_symmetric=True)
        )

        out = fake_quantizer(x)
        out.sum().backward()

        block_size = _get_per_token_block_size(x2)
        scale, zero_point = choose_qparams_affine(
            x2,
            mapping_type=MappingType.SYMMETRIC,
            block_size=block_size,
            target_dtype=torch.int8,
            quant_min=qmin,
            quant_max=qmax,
            scale_dtype=torch.float32,
            zero_point_dtype=torch.int32,
        )
        out_ptq = quantize_affine(
            x2, block_size, scale, zero_point, torch.int8, qmin, qmax
        )
        out_ptq = dequantize_affine(
            out_ptq,
            block_size,
            scale,
            zero_point,
            torch.int8,
            qmin,
            qmax,
            output_dtype=torch.float32,
        )
        torch.testing.assert_close(out, out_ptq, atol=0, rtol=0)

    @parametrize("quant_dtype", [torch.int8, torch.int16])
    @parametrize("is_dynamic", [True, False])
    def test_fake_quantize_per_tensor(self, quant_dtype: torch.dtype, is_dynamic: bool):
        torch.manual_seed(self.SEED)
        x = torch.randn(4, 8)
        block_size = tuple(x.shape)
        qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[quant_dtype]
        config = IntxFakeQuantizeConfig(
            quant_dtype,
            PerTensor(),
            is_dynamic=is_dynamic,
        )
        fake_quantizer = IntxFakeQuantizer(config)
        scale, zero_point = choose_qparams_affine(
            x,
            mapping_type=MappingType.SYMMETRIC,
            block_size=block_size,
            target_dtype=quant_dtype,
            quant_min=qmin,
            quant_max=qmax,
            scale_dtype=torch.float32,
            zero_point_dtype=torch.int32,
        )
        # Per-tensor quantization uses one scalar qparam pair.
        self.assertEqual(scale.shape, torch.Size([]))
        self.assertEqual(zero_point.shape, torch.Size([]))
        expected = _fake_quantize_affine(
            x,
            block_size,
            scale,
            zero_point,
            quant_dtype,
            qmin,
            qmax,
        )
        actual = fake_quantizer(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        scale = fake_quantizer.scale
        fake_quantizer(x * 2)
        if is_dynamic:
            torch.testing.assert_close(fake_quantizer.scale, scale * 2)
        else:
            self.assertIs(fake_quantizer.scale, scale)

    def test_fake_quantize_per_tensor_asymmetric_custom_range(self):
        x = torch.tensor([[1.0, 2.0, 4.0], [2.0, 3.0, 3.0]])
        qmin, qmax = 0, 2**16 - 1
        config = IntxFakeQuantizeConfig(
            torch.int32,
            PerTensor(),
            MappingType.ASYMMETRIC,
            quant_min=qmin,
            quant_max=qmax,
            eps=1e-9,
        )
        fake_quantizer = IntxFakeQuantizer(config)

        actual = fake_quantizer(x)

        expected_scale = torch.tensor(4.0 / (qmax - qmin))
        expected_zero_point = torch.tensor(0, dtype=torch.int32)
        torch.testing.assert_close(fake_quantizer.scale, expected_scale)
        torch.testing.assert_close(fake_quantizer.zero_point, expected_zero_point)
        torch.testing.assert_close(actual, x, atol=float(expected_scale), rtol=0)

    def test_fake_quantize_per_tensor_symmetric_no_clipping_err(self):
        x = torch.tensor([[-5.0, -1.0, 0.0, 3.0], [-2.0, 0.0, 1.0, 4.0]])
        qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[torch.int16]
        config = IntxFakeQuantizeConfig(
            torch.int16,
            PerTensor(),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        fake_quantizer = IntxFakeQuantizer(config)
        actual = fake_quantizer(x)
        expected_scale, expected_zero_point = choose_qparams_affine(
            x,
            mapping_type=MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            block_size=tuple(x.shape),
            target_dtype=torch.int16,
            quant_min=qmin,
            quant_max=qmax,
            scale_dtype=torch.float32,
            zero_point_dtype=torch.int32,
        )
        expected = _fake_quantize_affine(
            x,
            tuple(x.shape),
            expected_scale,
            expected_zero_point,
            torch.int16,
            qmin,
            qmax,
        )
        torch.testing.assert_close(fake_quantizer.scale, expected_scale)
        torch.testing.assert_close(fake_quantizer.zero_point, expected_zero_point)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_fake_quantize_per_group_symmetric_no_clipping_err(self):
        x = torch.tensor([[-5.0, -1.0, 0.0, 3.0], [-2.0, 0.0, 1.0, 4.0]])
        group_size = x.shape[-1]
        group_config = IntxFakeQuantizeConfig(
            torch.int4,
            PerGroup(group_size),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        group_fake_quantizer = IntxFakeQuantizer(group_config)
        actual = group_fake_quantizer(x)
        expected_scale, expected_zero_point = get_group_qparams_symmetric(
            x,
            4,
            group_size,
            mapping_type=MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        expected_zero_point = expected_zero_point.to(group_config.zero_point_precision)
        qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[torch.int4]
        expected = _fake_quantize_per_channel_group(
            x,
            expected_scale,
            expected_zero_point,
            qmin,
            qmax,
            group_size,
        )
        torch.testing.assert_close(group_fake_quantizer.scale, expected_scale)
        torch.testing.assert_close(group_fake_quantizer.zero_point, expected_zero_point)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_fake_quantize_symmetric_no_clipping_err_weight_gradient(self):
        group_size = 2
        config = IntxFakeQuantizeConfig(
            torch.int4,
            PerGroup(group_size),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        weight = torch.tensor(
            [[-5.0, -1.0, 1.0, 4.0], [-2.0, 3.0, -6.0, 2.0]],
            requires_grad=True,
        )
        reference_weight = weight.detach().clone().requires_grad_()
        qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[torch.int4]
        grouped_weight = reference_weight.reshape(2, -1, group_size)
        min_val = torch.amin(grouped_weight, dim=-1)
        max_val = torch.amax(grouped_weight, dim=-1)
        scale = torch.maximum(min_val / qmin, max_val / qmax).clamp(
            min=torch.finfo(weight.dtype).smallest_normal
        )
        zero_point = torch.zeros_like(scale, dtype=torch.int32)
        expected = _fake_quantize_per_channel_group(
            reference_weight,
            scale,
            zero_point,
            qmin,
            qmax,
            group_size,
            ZeroPointDomain.INT,
        )
        actual = IntxFakeQuantizer(config)(weight)
        grad_output = torch.tensor([[0.5, -1.0, 1.5, -0.5], [1.0, 0.25, -0.75, 2.0]])
        actual.backward(grad_output)
        expected.backward(grad_output)

        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(weight.grad, reference_weight.grad, atol=0, rtol=0)

    def test_uint4_symmetric_no_clipping_err_uses_existing_path(self):
        group_size = 2
        config = IntxFakeQuantizeConfig(
            torch.uint4,
            PerGroup(group_size),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        weight = torch.tensor([[-5.0, -1.0, 1.0, 4.0]])
        fake_quantizer = IntxFakeQuantizer(config)

        actual = fake_quantizer(weight)

        expected_scale, expected_zero_point = get_group_qparams_symmetric(
            weight,
            4,
            group_size,
            config.scale_precision,
            mapping_type=config.mapping_type,
            eps=config.eps,
        )
        expected_zero_point = expected_zero_point.to(config.zero_point_precision)
        qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[torch.uint4]
        expected = _fake_quantize_per_channel_group(
            weight,
            expected_scale,
            expected_zero_point,
            qmin,
            qmax,
            group_size,
            config.zero_point_domain,
        )
        torch.testing.assert_close(fake_quantizer.scale, expected_scale)
        torch.testing.assert_close(fake_quantizer.zero_point, expected_zero_point)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_fake_quantizer_static_state_dict(self):
        config = IntxFakeQuantizeConfig(
            torch.int16,
            PerTensor(),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            is_dynamic=False,
        )
        fake_quantizer = IntxFakeQuantizer(config)
        fake_quantizer(torch.randn(4, 8))
        state_dict = copy.deepcopy(fake_quantizer.state_dict())

        restored = IntxFakeQuantizer(config)
        restored.load_state_dict(state_dict)
        x = torch.randn(4, 8)
        torch.testing.assert_close(restored(x), fake_quantizer(x), atol=0, rtol=0)
        self.assertIn("scale", dict(restored.named_buffers()))
        self.assertIn("zero_point", dict(restored.named_buffers()))

        moved_restored = IntxFakeQuantizer(config).to(dtype=torch.float64)
        moved_restored.load_state_dict(state_dict)
        self.assertEqual(moved_restored.scale.dtype, torch.float64)

        legacy_state_dict = copy.deepcopy(state_dict)
        legacy_state_dict.pop("scale")
        legacy_state_dict.pop("zero_point")
        legacy_restored = IntxFakeQuantizer(config)
        legacy_restored.load_state_dict(legacy_state_dict)
        self.assertNotIn("scale", legacy_state_dict)
        self.assertNotIn("zero_point", legacy_state_dict)
        # Empty buffers have zero elements and trigger qparam initialization.
        self.assertEqual(legacy_restored.scale.numel(), 0)
        self.assertEqual(legacy_restored.zero_point.numel(), 0)
        x = torch.randn(4, 8)
        expected = IntxFakeQuantizer(config)(x)
        torch.testing.assert_close(legacy_restored(x), expected, atol=0, rtol=0)
        self.assertEqual(legacy_restored.scale.numel(), 1)
        self.assertEqual(legacy_restored.zero_point.numel(), 1)

    def test_fake_quantizer_static_state_dict_per_group(self):
        config = IntxFakeQuantizeConfig(
            torch.int4,
            PerGroup(4),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            is_dynamic=False,
        )
        fake_quantizer = IntxFakeQuantizer(config)
        x = torch.randn(4, 8)
        expected = fake_quantizer(x)
        self.assertGreater(fake_quantizer.scale.numel(), 1)
        self.assertGreater(fake_quantizer.zero_point.numel(), 1)

        restored = IntxFakeQuantizer(config)
        restored.load_state_dict(copy.deepcopy(fake_quantizer.state_dict()))
        torch.testing.assert_close(restored(x), expected, atol=0, rtol=0)
        torch.testing.assert_close(restored.scale, fake_quantizer.scale)
        torch.testing.assert_close(restored.zero_point, fake_quantizer.zero_point)

    def test_intx_static_activation_qat_linear(self):
        activation_config = IntxFakeQuantizeConfig(
            torch.int16,
            PerTensor(),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            is_dynamic=False,
        )
        weight_config = IntxFakeQuantizeConfig(
            torch.int4,
            PerGroup(4),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        linear = IntxStaticActQATLinear(
            4,
            3,
            activation_config=activation_config,
            weight_config=weight_config,
        )
        activation_fake_quantizer = linear.activation_fake_quantizer
        weight_fake_quantizer = linear.weight_fake_quantizer
        linear.enable_calibration()

        calibration_inputs = [
            torch.tensor([[-4.0, -1.0, 0.0, 2.0]]),
            torch.tensor([[-2.0, 1.0, 3.0, 6.0], [0.0, 2.0, 4.0, 5.0]]),
        ]
        # Calibration bypasses activation fake quantization but keeps weight fake quantization enabled.
        for x in calibration_inputs:
            expected = F.linear(x, weight_fake_quantizer(linear.weight))
            torch.testing.assert_close(linear(x), expected, atol=0, rtol=0)

        expected_min = torch.tensor(-4.0)
        expected_max = torch.tensor(6.0)
        torch.testing.assert_close(linear.activation_observer.min_val, expected_min)
        torch.testing.assert_close(linear.activation_observer.max_val, expected_max)
        self.assertTrue(linear.calibration_enabled)
        self.assertTrue(activation_fake_quantizer.enabled)
        self.assertTrue(weight_fake_quantizer.enabled)

        qmin, qmax = _DTYPE_TO_QVALUE_BOUNDS[torch.int16]
        expected_scale, expected_zero_point = choose_qparams_affine_with_min_max(
            expected_min,
            expected_max,
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            (),
            torch.int16,
            qmin,
            qmax,
            scale_dtype=activation_config.scale_precision,
            zero_point_dtype=activation_config.zero_point_precision,
        )
        # Finalization derives fixed qparams and exits calibration mode.
        linear.finalize_calibration()
        torch.testing.assert_close(activation_fake_quantizer.scale, expected_scale)
        torch.testing.assert_close(
            activation_fake_quantizer.zero_point, expected_zero_point
        )
        self.assertFalse(linear.calibration_enabled)
        self.assertTrue(activation_fake_quantizer.enabled)

        first_scale = activation_fake_quantizer.scale.clone()
        linear.enable_calibration()
        recalibration_input = torch.tensor([[-8.0, -2.0, 4.0, 12.0]])
        linear(recalibration_input)
        recalibrated_min = torch.tensor(-8.0)
        recalibrated_max = torch.tensor(12.0)
        torch.testing.assert_close(linear.activation_observer.min_val, recalibrated_min)
        torch.testing.assert_close(linear.activation_observer.max_val, recalibrated_max)
        expected_scale, expected_zero_point = choose_qparams_affine_with_min_max(
            recalibrated_min,
            recalibrated_max,
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            (),
            torch.int16,
            qmin,
            qmax,
            scale_dtype=activation_config.scale_precision,
            zero_point_dtype=activation_config.zero_point_precision,
        )
        linear.finalize_calibration()
        torch.testing.assert_close(activation_fake_quantizer.scale, expected_scale)
        torch.testing.assert_close(
            activation_fake_quantizer.zero_point, expected_zero_point
        )
        self.assertFalse(torch.equal(activation_fake_quantizer.scale, first_scale))

        state_dict = copy.deepcopy(linear.state_dict())
        self.assertNotIn("activation_observer.min_val", state_dict)
        self.assertNotIn("activation_observer.max_val", state_dict)
        restored = IntxStaticActQATLinear(
            4,
            3,
            activation_config=activation_config,
            weight_config=weight_config,
        )
        restored.load_state_dict(state_dict)
        x = torch.tensor([[-3.0, 0.0, 1.0, 5.0]])
        torch.testing.assert_close(restored(x), linear(x), atol=0, rtol=0)

    def test_activation_calibration_observer_uses_input_dtype(self):
        config = IntxFakeQuantizeConfig(
            torch.int16,
            PerTensor(),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            is_dynamic=False,
            scale_precision=torch.float32,
        )
        for input_dtype in (torch.float16, torch.bfloat16):
            linear = IntxStaticActQATLinear(
                2,
                1,
                activation_config=config,
                dtype=input_dtype,
            )
            linear.enable_calibration()
            linear(torch.tensor([[-4.0, 6.0]], dtype=input_dtype))
            self.assertEqual(linear.activation_observer.min_val.dtype, input_dtype)
            self.assertEqual(linear.activation_observer.max_val.dtype, input_dtype)

    def test_activation_calibration_state(self):
        config = IntxFakeQuantizeConfig(
            torch.int8,
            PerTensor(),
            MappingType.SYMMETRIC,
            is_dynamic=False,
        )
        linear = IntxStaticActQATLinear(
            2,
            1,
            activation_config=config,
        )

        with self.assertRaisesRegex(ValueError, "Calibration must be enabled"):
            linear.finalize_calibration()

        linear.activation_fake_quantizer.enabled = False
        linear.enable_calibration()
        linear(torch.tensor([[-4.0, 6.0]]))
        linear.finalize_calibration()
        self.assertFalse(linear.calibration_enabled)
        self.assertFalse(linear.activation_fake_quantizer.enabled)

        linear.activation_fake_quantizer.enabled = True
        linear.enable_calibration()
        with self.assertRaisesRegex(ValueError, "No calibration data was collected"):
            linear.finalize_calibration()
        self.assertFalse(linear.calibration_enabled)
        self.assertTrue(linear.activation_fake_quantizer.enabled)

    @parametrize(
        "dtype,granularity,mapping_type",
        [
            (torch.int8, PerAxis(0), MappingType.SYMMETRIC),
            (torch.int8, PerGroup(2), MappingType.SYMMETRIC),
            (torch.int8, PerAxis(0), MappingType.ASYMMETRIC),
        ],
    )
    def test_activation_calibration_rejects_non_per_tensor_granularity(
        self,
        dtype: torch.dtype,
        granularity: Granularity,
        mapping_type: MappingType,
    ):
        config = IntxFakeQuantizeConfig(
            dtype,
            granularity,
            mapping_type,
            is_dynamic=False,
        )
        with self.assertRaisesRegex(
            ValueError,
            "only supported for static per-tensor",
        ):
            IntxStaticActQATConfig(config)

    def test_activation_calibration_static_asymmetric(self):
        qmin, qmax = 0, 2**16 - 1
        config = IntxFakeQuantizeConfig(
            torch.int32,
            PerTensor(),
            MappingType.ASYMMETRIC,
            is_dynamic=False,
            eps=1e-9,
            quant_min=qmin,
            quant_max=qmax,
        )
        linear = IntxStaticActQATLinear(
            2,
            1,
            activation_config=config,
        )
        linear.enable_calibration()
        linear(torch.tensor([[1.0, 2.0]]))
        linear(torch.tensor([[3.0, 4.0]]))
        linear.finalize_calibration()

        expected_scale = torch.tensor(4.0 / (qmax - qmin))
        expected_zero_point = torch.tensor(0, dtype=torch.int32)
        torch.testing.assert_close(
            linear.activation_fake_quantizer.scale, expected_scale
        )
        torch.testing.assert_close(
            linear.activation_fake_quantizer.zero_point, expected_zero_point
        )

    @parametrize(
        "granularity,is_dynamic,range_learning",
        [
            (PerTensor(), True, False),
            (PerTensor(), False, True),
            (PerToken(), False, False),
        ],
    )
    def test_activation_calibration_rejects_unsupported_config(
        self,
        granularity: Granularity,
        is_dynamic: bool,
        range_learning: bool,
    ):
        config = IntxFakeQuantizeConfig(
            torch.int8,
            granularity,
            MappingType.ASYMMETRIC,
            is_dynamic=is_dynamic,
            range_learning=range_learning,
        )
        error = "Calibration is only supported for static per-tensor"
        with self.assertRaisesRegex(ValueError, error):
            IntxStaticActQATLinear(
                4,
                2,
                activation_config=config,
            )
        with self.assertRaisesRegex(ValueError, error):
            IntxStaticActQATConfig(config)

    @parametrize(
        "zero_point_domain",
        [ZeroPointDomain.FLOAT, ZeroPointDomain.NONE],
    )
    def test_activation_calibration_rejects_non_int_zero_point_domain(
        self,
        zero_point_domain: ZeroPointDomain,
    ):
        config = IntxFakeQuantizeConfig(
            torch.int8,
            PerTensor(),
            MappingType.SYMMETRIC,
            zero_point_domain=zero_point_domain,
            is_dynamic=False,
        )
        with self.assertRaisesRegex(
            ValueError, "Calibration requires an integer zero-point domain"
        ):
            IntxStaticActQATConfig(config)

    def test_activation_calibration_config_preserves_parameters(self):
        activation_config = IntxFakeQuantizeConfig(
            torch.int16,
            PerTensor(),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            is_dynamic=False,
        )
        weight_config = IntxFakeQuantizeConfig(
            torch.int4,
            PerGroup(2),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        original = torch.nn.Linear(4, 2)
        weight = original.weight
        bias = original.bias
        model = torch.nn.Sequential(original)

        quantize_(
            model,
            IntxStaticActQATConfig(
                activation_config,
                weight_config,
            ),
        )

        self.assertIsInstance(
            model[0],
            IntxStaticActQATLinear,
        )
        self.assertIs(model[0].weight, weight)
        self.assertIs(model[0].bias, bias)

    def test_activation_calibration_config_supports_meta_device(self):
        activation_config = IntxFakeQuantizeConfig(
            torch.int16,
            PerTensor(),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            is_dynamic=False,
        )
        original = torch.nn.Linear(4, 2, device="meta")
        weight = original.weight
        bias = original.bias
        model = torch.nn.Sequential(original)

        quantize_(
            model,
            IntxStaticActQATConfig(
                activation_config,
            ),
        )

        self.assertIsInstance(
            model[0],
            IntxStaticActQATLinear,
        )
        self.assertEqual(model[0].weight.device, torch.device("meta"))
        self.assertEqual(model[0].weight.shape, weight.shape)
        self.assertEqual(model[0].weight.dtype, weight.dtype)
        self.assertIsNot(model[0].weight, weight)
        self.assertIsNot(model[0].bias, bias)

    def _set_ptq_weight(
        self,
        ptq_linear: torch.nn.Module,
        qat_linear: torch.nn.Module,
    ):
        """
        Set the weight to the quantized version of the given fp32 weights,
        for making linear outputs comparable with QAT.
        """
        from torchao.quantization.linear_quant_modules import (
            Int8DynActInt4WeightLinear,
            WeightOnlyInt4Linear,
        )
        from torchao.quantization.qat.linear import (
            Int4WeightOnlyQATLinear,
            Int8DynActInt4WeightQATLinear,
        )

        n_bit = 4
        (qmin, qmax) = _get_qmin_qmax(n_bit)
        group_size = qat_linear.weight_fake_quantizer.config.group_size
        if isinstance(ptq_linear, Int8DynActInt4WeightLinear):
            assert isinstance(qat_linear, Int8DynActInt4WeightQATLinear)
            fp32_weight = qat_linear.weight
            (s, zp) = get_group_qparams_symmetric(fp32_weight, n_bit, group_size)
            q_weight = torch.ops.quantized_decomposed.quantize_per_channel_group(
                fp32_weight,
                s,
                zp,
                qmin,
                qmax,
                torch.int8,
                group_size,
            )
            ptq_linear.weight = q_weight
            ptq_linear.scales = s
            ptq_linear.zeros = zp
        elif isinstance(ptq_linear, WeightOnlyInt4Linear):
            assert isinstance(qat_linear, Int4WeightOnlyQATLinear)
            (q_weight, scales_and_zeros) = groupwise_affine_quantize_tensor(
                qat_linear.weight,
                n_bit,
                group_size,
            )
            device = get_current_accelerator_device()
            q_weight = torch.ops.aten._convert_weight_to_int4pack(
                q_weight.to(device),
                qat_linear.inner_k_tiles,
            )
            ptq_linear.weight = q_weight
            ptq_linear.scales_and_zeros = scales_and_zeros
        else:
            raise ValueError("Unknown ptq_linear type: %s" % type(ptq_linear))

    def test_qat_8da4w_linear(self):
        from torchao.quantization.linear_quant_modules import Int8DynActInt4WeightLinear
        from torchao.quantization.qat.linear import Int8DynActInt4WeightQATLinear

        group_size = 128
        torch.manual_seed(self.SEED)
        qat_linear = Int8DynActInt4WeightQATLinear(
            256,
            688,
            bias=False,
            groupsize=group_size,
        )
        ptq_linear = Int8DynActInt4WeightLinear(
            256,
            688,
            bias=False,
            groupsize=group_size,
        )

        # Force the weights to be the same
        self._set_ptq_weight(ptq_linear, qat_linear)

        # Compare linear values
        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256)
        x2 = copy.deepcopy(x)
        qat_out = qat_linear(x)
        ptq_out = ptq_linear(x2)
        torch.testing.assert_close(ptq_out, qat_out, atol=0, rtol=0)

    def test_qat_8da4w_quantizer(self):
        from torchao.quantization.linear_quant_modules import (
            Int8DynActInt4WeightQuantizer,
        )
        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer

        group_size = 16
        torch.manual_seed(self.SEED)
        m = M()
        m2 = copy.deepcopy(m)
        qat_quantizer = Int8DynActInt4WeightQATQuantizer(groupsize=group_size)
        ptq_quantizer = Int8DynActInt4WeightQuantizer(groupsize=group_size)
        qat_model = qat_quantizer.prepare(m)
        ptq_model = ptq_quantizer.quantize(m2)

        # Compare model values
        torch.manual_seed(self.SEED)
        x = m.example_inputs()
        x2 = copy.deepcopy(x)
        qat_out = qat_model(*x)
        ptq_out = ptq_model(*x2)
        torch.testing.assert_close(ptq_out, qat_out, atol=0, rtol=0)

        # Convert QAT model and compare model values
        converted_model = qat_quantizer.convert(qat_model)
        converted_out = converted_model(*x)
        torch.testing.assert_close(ptq_out, converted_out, atol=0, rtol=0)

        # Compare converted state dict
        ptq_state_dict = ptq_model.state_dict()
        converted_state_dict = converted_model.state_dict()
        self.assertEqual(ptq_state_dict.keys(), converted_state_dict.keys())
        for k in ptq_state_dict.keys():
            torch.testing.assert_close(
                ptq_state_dict[k], converted_state_dict[k], atol=0, rtol=0
            )

    def test_qat_8da4w_quantizer_meta_weights(self):
        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer

        with torch.device("meta"):
            m = M()
        self.assertTrue(all(v.is_meta for v in m.state_dict().values()))
        group_size = 16
        qat_quantizer = Int8DynActInt4WeightQATQuantizer(groupsize=group_size)
        qat_model = qat_quantizer.prepare(m)
        self.assertTrue(all(v.is_meta for v in qat_model.state_dict().values()))

    def test_qat_8da4w_quantizer_disable_fake_quant(self):
        """
        Test that 8da4w QAT with disabled fake quant matches nn.Linear in forward.
        """
        from torchao.quantization.qat.linear import (
            Int8DynActInt4WeightQATQuantizer,
            disable_8da4w_fake_quant,
            enable_8da4w_fake_quant,
        )

        group_size = 16
        torch.manual_seed(self.SEED)
        m = M()
        m2 = copy.deepcopy(m)
        m3 = copy.deepcopy(m)
        quantizer = Int8DynActInt4WeightQATQuantizer(groupsize=group_size)
        qat_model = quantizer.prepare(m)
        qat_model.apply(disable_8da4w_fake_quant)
        self.assertFalse(qat_model.linear1.activation_fake_quantizer.enabled)
        self.assertFalse(qat_model.linear1.weight_fake_quantizer.enabled)
        self.assertFalse(qat_model.linear2.activation_fake_quantizer.enabled)
        self.assertFalse(qat_model.linear2.weight_fake_quantizer.enabled)
        self.assertFalse(qat_model.sub.linear.activation_fake_quantizer.enabled)
        self.assertFalse(qat_model.sub.linear.weight_fake_quantizer.enabled)

        # Disabled fake quant is just a normal linear
        m2.linear1.weight = torch.nn.Parameter(qat_model.linear1.weight)
        m2.linear2.weight = torch.nn.Parameter(qat_model.linear2.weight)
        m2.sub.linear.weight = torch.nn.Parameter(qat_model.sub.linear.weight)
        torch.manual_seed(self.SEED)
        x = m.example_inputs()
        x2 = copy.deepcopy(x)
        qat_out = qat_model(*x)
        nn_out = m2(*x2)
        torch.testing.assert_close(nn_out, qat_out, atol=0, rtol=0)

        # Renable fake quant
        qat_model.apply(enable_8da4w_fake_quant)
        self.assertTrue(qat_model.linear1.activation_fake_quantizer.enabled)
        self.assertTrue(qat_model.linear1.weight_fake_quantizer.enabled)
        self.assertTrue(qat_model.linear2.activation_fake_quantizer.enabled)
        self.assertTrue(qat_model.linear2.weight_fake_quantizer.enabled)
        self.assertTrue(qat_model.sub.linear.activation_fake_quantizer.enabled)
        self.assertTrue(qat_model.sub.linear.weight_fake_quantizer.enabled)

        # Fake quant should be applied as normal
        quantizer2 = Int8DynActInt4WeightQATQuantizer(groupsize=group_size)
        qat_model2 = quantizer2.prepare(m3)
        qat_model2.linear1.weight = qat_model.linear1.weight
        qat_model2.linear2.weight = qat_model.linear2.weight
        qat_model2.sub.linear.weight = qat_model.sub.linear.weight
        torch.manual_seed(self.SEED)
        x = m.example_inputs()
        x2 = copy.deepcopy(x)
        qat_out = qat_model(*x)
        qat_out2 = qat_model2(*x2)
        torch.testing.assert_close(qat_out, qat_out2, atol=0, rtol=0)

    def test_qat_8da4w_quantizer_disable_fake_quant_backward(self):
        """
        Test that 8da4w QAT with disabled fake quant matches nn.Linear in backward.
        """
        from torchao.quantization.qat.linear import (
            Int8DynActInt4WeightQATQuantizer,
            disable_8da4w_fake_quant,
        )

        group_size = 16
        torch.manual_seed(self.SEED)
        m = M()
        nn_model = copy.deepcopy(m)
        quantizer = Int8DynActInt4WeightQATQuantizer(groupsize=group_size)
        qat_model = quantizer.prepare(m)
        qat_model.apply(disable_8da4w_fake_quant)
        nn_model.linear1.weight = torch.nn.Parameter(qat_model.linear1.weight)
        nn_model.linear2.weight = torch.nn.Parameter(qat_model.linear2.weight)
        nn_model.sub.linear.weight = torch.nn.Parameter(qat_model.sub.linear.weight)

        # Simulate training for both models
        optimizer1 = torch.optim.SGD(
            nn_model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-5
        )
        optimizer2 = torch.optim.SGD(
            qat_model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-5
        )
        loss_fn1 = torch.nn.CrossEntropyLoss()
        loss_fn2 = torch.nn.CrossEntropyLoss()
        example_inputs = nn_model.example_inputs()
        target = torch.randn(1, 512).float()
        output1 = nn_model(*example_inputs)
        output2 = qat_model(*example_inputs)
        torch.testing.assert_close(output1, output2, atol=0, rtol=0)
        loss1 = loss_fn1(output1, target)
        loss2 = loss_fn2(output2, target)
        optimizer1.zero_grad()
        optimizer2.zero_grad()
        loss1.backward()
        loss2.backward()
        optimizer1.step()
        optimizer2.step()

        # After 1 training step, weights should match exactly
        torch.testing.assert_close(
            nn_model.linear1.weight, qat_model.linear1.weight, atol=0, rtol=0
        )
        torch.testing.assert_close(
            nn_model.linear2.weight, qat_model.linear2.weight, atol=0, rtol=0
        )
        torch.testing.assert_close(
            nn_model.sub.linear.weight, qat_model.sub.linear.weight, atol=0, rtol=0
        )

    def _test_qat_quantized_gradients(self, quantizer):
        """
        Test that QAT produces gradients in the backward pass.
        """
        num_steps = 10
        torch.manual_seed(self.SEED)
        m = M()
        model = quantizer.prepare(m)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-5
        )
        loss_fn = torch.nn.CrossEntropyLoss()

        # Simulate training
        current_step = 0
        last_linear1_grad = None
        last_linear2_grad = None
        last_sub_linear_grad = None
        while current_step < num_steps:
            example_inputs = model.example_inputs()
            target = torch.randn(1, 512).float()
            output = model(*example_inputs)
            loss = loss_fn(output, target)
            loss.backward()
            # assert each linear grad is updated
            new_linear1_grad = model.linear1.weight.grad
            new_linear2_grad = model.linear2.weight.grad
            new_sub_linear_grad = model.sub.linear.weight.grad
            self.assertIsNotNone(new_linear1_grad)
            self.assertIsNotNone(new_linear2_grad)
            self.assertIsNotNone(new_sub_linear_grad)
            if current_step > 0:
                self.assertFalse(torch.equal(last_linear1_grad, new_linear1_grad))
                self.assertFalse(torch.equal(last_linear2_grad, new_linear2_grad))
                self.assertFalse(torch.equal(last_sub_linear_grad, new_sub_linear_grad))
            last_linear1_grad = new_linear1_grad
            last_linear2_grad = new_linear2_grad
            last_sub_linear_grad = new_sub_linear_grad
            optimizer.zero_grad()
            optimizer.step()
            current_step += 1

    def test_qat_8da4w_quantizer_gradients(self):
        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer

        quantizer = Int8DynActInt4WeightQATQuantizer(groupsize=16)
        self._test_qat_quantized_gradients(quantizer)

    def _assert_close_4w(self, val, ref):
        # Note: for int4 weight-only quantization, we do not expect exact match
        # because torch._weight_int4pack_mm and torch.mm do not match exactly.
        # Here we use the same error bar as PyTorch core to determine closeness:
        # https://github.com/pytorch/pytorch/blob/6079c5091091d872b8dafbaa4e31a5b6194647ad/test/test_linalg.py#L6079
        mean_err = ((val - ref) / ref).mean().abs()
        print(mean_err)
        self.assertTrue(mean_err < 0.05)

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    def test_qat_4w_primitives(self):
        n_bit = 4
        group_size = 32
        inner_k_tiles = 8
        scales_precision = torch.bfloat16
        _DEVICE = get_current_accelerator_device()
        device = torch.device(_DEVICE)
        dtype = torch.bfloat16
        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256, dtype=dtype, device=device)
        weight = torch.randn(512, 256, dtype=dtype, device=device)

        # PTQ
        (q_weight, scales_and_zeros) = groupwise_affine_quantize_tensor(
            weight,
            n_bit,
            group_size,
            scales_precision,
        )
        q_weight = torch.ops.aten._convert_weight_to_int4pack(
            q_weight.to(device),
            inner_k_tiles,
        )
        ptq_out = torch.ops.aten._weight_int4pack_mm(
            x, q_weight, group_size, scales_and_zeros
        )

        # QAT
        block_size = (1, group_size)
        quant_min = 0
        quant_max = 2**n_bit - 1
        scales, zero_points = get_groupwise_affine_qparams(
            weight,
            n_bit,
            group_size,
            scales_precision,
        )
        w_fq = _fake_quantize_affine(
            weight,
            block_size,
            scales,
            zero_points,
            torch.int32,
            quant_min,
            quant_max,
            zero_point_domain=ZeroPointDomain.FLOAT,
        )
        qat_out = torch.nn.functional.linear(x, w_fq)

        self._assert_close_4w(qat_out, ptq_out)

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    def test_qat_4w_linear(self):
        from torchao.quantization.linear_quant_modules import WeightOnlyInt4Linear
        from torchao.quantization.qat.linear import Int4WeightOnlyQATLinear

        group_size = 128
        _DEVICE = get_current_accelerator_device()
        device = torch.device(_DEVICE)
        dtype = torch.bfloat16
        torch.manual_seed(self.SEED)
        qat_linear = Int4WeightOnlyQATLinear(
            256,
            688,
            bias=False,
            groupsize=group_size,
            device=device,
        )
        ptq_linear = WeightOnlyInt4Linear(
            256,
            688,
            bias=False,
            groupsize=group_size,
            device=device,
        )

        # Force the weights to be the same
        self._set_ptq_weight(ptq_linear, qat_linear)

        # Compare linear values
        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256, dtype=dtype, device=device)
        x2 = copy.deepcopy(x)
        qat_out = qat_linear(x)
        ptq_out = ptq_linear(x2)
        self._assert_close_4w(qat_out, ptq_out)

    def test_qat_4w_quantizer_gradients(self):
        from torchao.quantization.qat import Int4WeightOnlyQATQuantizer

        quantizer = Int4WeightOnlyQATQuantizer(groupsize=32, inner_k_tiles=8)
        self._test_qat_quantized_gradients(quantizer)

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    @skip_if_xpu("skipped due to https://github.com/intel/torch-xpu-ops/issues/1770")
    def test_qat_4w_quantizer(self):
        from torchao.quantization.linear_quant_modules import Int4WeightOnlyQuantizer
        from torchao.quantization.qat import Int4WeightOnlyQATQuantizer

        group_size = 32
        inner_k_tiles = 8
        _DEVICE = get_current_accelerator_device()
        device = torch.device(_DEVICE)
        dtype = torch.bfloat16
        torch.manual_seed(self.SEED)
        m = M().to(device).to(dtype)
        m2 = copy.deepcopy(m)
        qat_quantizer = Int4WeightOnlyQATQuantizer(
            groupsize=group_size,
            inner_k_tiles=inner_k_tiles,
        )
        ptq_quantizer = Int4WeightOnlyQuantizer(
            groupsize=group_size, inner_k_tiles=inner_k_tiles, device=device
        )
        qat_model = qat_quantizer.prepare(m)
        ptq_model = ptq_quantizer.quantize(m2)

        # Compare model values
        torch.manual_seed(self.SEED)
        x = [i.to(device).to(dtype) for i in m.example_inputs()]
        x2 = copy.deepcopy(x)
        qat_out = qat_model(*x)
        ptq_out = ptq_model(*x2)
        self._assert_close_4w(qat_out, ptq_out)

        # Convert QAT model and compare model values
        converted_model = qat_quantizer.convert(qat_model)
        converted_out = converted_model(*x)
        torch.testing.assert_close(converted_out, ptq_out, atol=0, rtol=0)

        # Compare converted state dict
        ptq_state_dict = ptq_model.state_dict()
        converted_state_dict = converted_model.state_dict()
        self.assertEqual(ptq_state_dict.keys(), converted_state_dict.keys())
        for k in ptq_state_dict.keys():
            torch.testing.assert_close(
                ptq_state_dict[k], converted_state_dict[k], atol=0, rtol=0
            )

    class _MyQATQuantizer(TwoStepQuantizer):
        """
        Dummy quantizer that attaches a certain value to each nn.Linear's
        `_temp_quantizer_values` attribute.
        """

        ATTR_NAME = "_temp_quantizer_values"

        def __init__(self, value: str):
            self.value = value

        def _attach_value(self, module: torch.nn.Module):
            if isinstance(module, torch.nn.Linear):
                if not hasattr(module, self.ATTR_NAME):
                    setattr(module, self.ATTR_NAME, [])
                getattr(module, self.ATTR_NAME).append(self.value)

        def prepare(self, model: torch.nn.Module):
            model.apply(self._attach_value)
            return model

        def convert(self, model: torch.nn.Module):
            model.apply(self._attach_value)
            return model

    def test_composable_qat_quantizer(self):
        quantizer1 = self._MyQATQuantizer("quantizer1")
        quantizer2 = self._MyQATQuantizer("quantizer2")
        composable_quantizer = ComposableQATQuantizer([quantizer1, quantizer2])
        model = M()
        model = composable_quantizer.prepare(model)
        self.assertTrue(hasattr(model.linear1, self._MyQATQuantizer.ATTR_NAME))
        values_list = getattr(model.linear1, self._MyQATQuantizer.ATTR_NAME)
        self.assertEqual(values_list, ["quantizer1", "quantizer2"])
        composable_quantizer.convert(model)
        values_list = getattr(model.linear1, self._MyQATQuantizer.ATTR_NAME)
        self.assertEqual(
            values_list, ["quantizer1", "quantizer2", "quantizer1", "quantizer2"]
        )

    def test_qat_4w_embedding(self):
        from torchao._executorch_ops import (
            _quantized_decomposed_quantize_per_channel_group_wrapper,
        )
        from torchao.quantization.qat import Int4WeightOnlyEmbeddingQATQuantizer

        group_size = 256
        model = M2()
        x = model.example_inputs()
        model(*x)
        quantizer = Int4WeightOnlyEmbeddingQATQuantizer(group_size)
        prepared = quantizer.prepare(model)
        prepared_embedding_weight = copy.deepcopy(prepared.embedding.weight)
        prepared(*x)
        converted = quantizer.convert(model)
        converted(*x)

        # Assert the scales, zero points, and weights are correct after convert
        qmin, qmax = -8, 7
        (s, zp) = get_group_qparams_symmetric(
            prepared_embedding_weight,
            4,
            group_size,
        )
        zp = zp.to(torch.int32)
        q_weight = _quantized_decomposed_quantize_per_channel_group_wrapper(
            prepared_embedding_weight,
            s,
            zp,
            qmin,
            qmax,
            torch.int8,
            group_size,
        )
        torch.testing.assert_close(converted.embedding.weight, q_weight)
        torch.testing.assert_close(converted.embedding.scale, s)
        torch.testing.assert_close(converted.embedding.zero_point, zp)

    def test_fake_quantize_config_granularity(self):
        """
        Test initialization and property setting of `IntxFakeQuantizeConfig`'s granularity.
        """
        # per token
        per_token_config1 = IntxFakeQuantizeConfig(torch.int8, PerToken())
        per_token_config2 = IntxFakeQuantizeConfig(torch.int8, "per_token")
        self.assertIsInstance(per_token_config1.granularity, PerToken)
        self.assertIsInstance(per_token_config2.granularity, PerToken)

        # per channel
        per_channel_config1 = IntxFakeQuantizeConfig(torch.int8, PerAxis(0))
        per_channel_config2 = IntxFakeQuantizeConfig(torch.int8, "per_channel")
        self.assertIsInstance(per_channel_config1.granularity, PerAxis)
        self.assertIsInstance(per_channel_config2.granularity, PerAxis)
        self.assertEqual(per_channel_config1.granularity.axis, 0)
        self.assertEqual(per_channel_config2.granularity.axis, 0)

        # per group
        per_group_config1 = IntxFakeQuantizeConfig(torch.int8, PerGroup(32))
        per_group_config2 = IntxFakeQuantizeConfig(
            torch.int8, "per_group", group_size=32
        )
        per_group_config3 = IntxFakeQuantizeConfig(torch.int8, group_size=32)
        self.assertIsInstance(per_group_config1.granularity, PerGroup)
        self.assertIsInstance(per_group_config2.granularity, PerGroup)
        self.assertIsInstance(per_group_config3.granularity, PerGroup)
        self.assertEqual(per_group_config1.group_size, 32)
        self.assertEqual(per_group_config2.group_size, 32)
        self.assertEqual(per_group_config3.group_size, 32)

        # per tensor
        per_tensor_config1 = IntxFakeQuantizeConfig(torch.int8, PerTensor())
        per_tensor_config2 = IntxFakeQuantizeConfig(torch.int8, "per_tensor")
        self.assertIsInstance(per_tensor_config1.granularity, PerTensor)
        self.assertIsInstance(per_tensor_config2.granularity, PerTensor)

        # set `group_size` after initialization
        per_token_config1.group_size = 64
        per_channel_config1.group_size = 64
        per_group_config1.group_size = 64
        self.assertIsInstance(per_token_config1.granularity, PerGroup)
        self.assertIsInstance(per_channel_config1.granularity, PerGroup)
        self.assertIsInstance(per_group_config1.granularity, PerGroup)
        self.assertEqual(per_token_config1.granularity.group_size, 64)
        self.assertEqual(per_channel_config1.granularity.group_size, 64)
        self.assertEqual(per_group_config1.granularity.group_size, 64)

    def test_fake_quantize_config_granularity_error_cases(self):
        """
        Test incorrect settings of `IntxFakeQuantizeConfig`'s granularity.
        """
        # no granularity provided
        with self.assertRaisesRegex(
            ValueError, "`granularity` or `group_size` must be set"
        ):
            IntxFakeQuantizeConfig(torch.int8)

        # group_size with conflicting granularity
        msg = "`group_size` conflicts with granularity"
        with self.assertRaisesRegex(ValueError, msg):
            IntxFakeQuantizeConfig(torch.int8, PerToken(), group_size=32)
        with self.assertRaisesRegex(ValueError, msg):
            IntxFakeQuantizeConfig(torch.int8, PerGroup(64), group_size=32)
        with self.assertRaisesRegex(ValueError, msg):
            IntxFakeQuantizeConfig(torch.int8, "per_token", group_size=32)

        # 'per_group' but no group_size
        msg = "Granularity was 'per_group' but no `group_size` was set"
        with self.assertRaisesRegex(ValueError, msg):
            IntxFakeQuantizeConfig(torch.int8, "per_group")

        # not supported
        with self.assertRaisesRegex(ValueError, "not supported"):
            IntxFakeQuantizeConfig(torch.int8, PerRow())
        with self.assertRaisesRegex(ValueError, "Only axis=0 is supported"):
            IntxFakeQuantizeConfig(torch.int8, PerAxis(1))
        with self.assertRaisesRegex(ValueError, "Unexpected granularity"):
            IntxFakeQuantizeConfig(torch.int8, "blah")
        with self.assertRaisesRegex(ValueError, "unexpected type"):
            IntxFakeQuantizeConfig(torch.int8, 1234)

    def test_fake_quantize_config_mapping_type(self):
        """
        Test initialization and property setting of `IntxFakeQuantizeConfig`'s mapping type.
        """
        # symmetric
        symmetric_config1 = IntxFakeQuantizeConfig(torch.int8, "per_token")
        symmetric_config2 = IntxFakeQuantizeConfig(
            torch.int8, "per_token", is_symmetric=True
        )
        symmetric_config3 = IntxFakeQuantizeConfig(
            torch.int8, "per_token", MappingType.SYMMETRIC
        )
        self.assertEqual(symmetric_config1.mapping_type, MappingType.SYMMETRIC)
        self.assertEqual(symmetric_config2.mapping_type, MappingType.SYMMETRIC)
        self.assertEqual(symmetric_config3.mapping_type, MappingType.SYMMETRIC)
        self.assertTrue(symmetric_config1.is_symmetric)
        self.assertTrue(symmetric_config2.is_symmetric)
        self.assertTrue(symmetric_config3.is_symmetric)

        # asymmetric
        asymmetric_config1 = IntxFakeQuantizeConfig(
            torch.int8, "per_token", is_symmetric=False
        )
        asymmetric_config2 = IntxFakeQuantizeConfig(
            torch.int8, "per_token", MappingType.ASYMMETRIC
        )
        self.assertEqual(asymmetric_config1.mapping_type, MappingType.ASYMMETRIC)
        self.assertEqual(asymmetric_config2.mapping_type, MappingType.ASYMMETRIC)
        self.assertFalse(asymmetric_config1.is_symmetric)
        self.assertFalse(asymmetric_config2.is_symmetric)

        no_clipping_config = IntxFakeQuantizeConfig(
            torch.int8,
            "per_tensor",
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        self.assertEqual(
            no_clipping_config.mapping_type,
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )
        self.assertTrue(no_clipping_config.is_symmetric)
        no_clipping_config.is_symmetric = True
        self.assertEqual(
            no_clipping_config.mapping_type,
            MappingType.SYMMETRIC,
        )
        no_clipping_config.is_symmetric = False
        self.assertEqual(no_clipping_config.mapping_type, MappingType.ASYMMETRIC)
        self.assertFalse(no_clipping_config.is_symmetric)

        # set `is_symmetric` after initialization
        asymmetric_config1.is_symmetric = True
        self.assertEqual(asymmetric_config1.mapping_type, MappingType.SYMMETRIC)
        self.assertTrue(asymmetric_config1.is_symmetric)

        # bad config1: both mapping_type and is_symmetric are set
        msg = "Cannot set both `mapping_type` and `is_symmetric`"
        with self.assertRaisesRegex(ValueError, msg):
            IntxFakeQuantizeConfig(
                torch.int8, "per_token", MappingType.SYMMETRIC, is_symmetric=False
            )
        with self.assertRaisesRegex(ValueError, "not supported for per-token"):
            IntxFakeQuantizeConfig(
                torch.int8,
                "per_token",
                MappingType.SYMMETRIC_NO_CLIPPING_ERR,
            )

    def test_fake_quantize_config_dtype(self):
        """
        Test that unsupported dtypes are caught in `IntxFakeQuantizeConfig`.
        """
        msg = "Unsupported dtype"
        with self.assertRaisesRegex(ValueError, msg):
            IntxFakeQuantizeConfig(torch.bfloat16, "per_token")
        with self.assertRaisesRegex(ValueError, msg):
            IntxFakeQuantizeConfig(torch.float32, "per_token")
        # OK
        IntxFakeQuantizeConfig(torch.uint1, "per_token")
        IntxFakeQuantizeConfig(torch.uint2, "per_token")
        IntxFakeQuantizeConfig(torch.uint3, "per_token")
        IntxFakeQuantizeConfig(torch.uint4, "per_token")
        IntxFakeQuantizeConfig(torch.uint5, "per_token")
        IntxFakeQuantizeConfig(torch.uint6, "per_token")
        IntxFakeQuantizeConfig(torch.uint7, "per_token")
        IntxFakeQuantizeConfig(torch.uint8, "per_token")
        IntxFakeQuantizeConfig(TorchAODType.INT1, "per_token")
        IntxFakeQuantizeConfig(TorchAODType.INT2, "per_token")
        IntxFakeQuantizeConfig(TorchAODType.INT3, "per_token")
        IntxFakeQuantizeConfig(TorchAODType.INT4, "per_token")
        IntxFakeQuantizeConfig(TorchAODType.INT5, "per_token")
        IntxFakeQuantizeConfig(TorchAODType.INT6, "per_token")
        IntxFakeQuantizeConfig(TorchAODType.INT7, "per_token")
        IntxFakeQuantizeConfig(torch.int8, "per_token")
        IntxFakeQuantizeConfig(torch.int16, "per_tensor")

        with self.assertRaisesRegex(ValueError, "explicit quantization range"):
            IntxFakeQuantizeConfig(torch.int32, "per_tensor")
        IntxFakeQuantizeConfig(
            torch.int32,
            "per_tensor",
            quant_min=0,
            quant_max=2**16 - 1,
        )

    def test_fake_quantize_config_custom_range(self):
        with self.assertRaisesRegex(ValueError, "must be set together"):
            IntxFakeQuantizeConfig(torch.int16, "per_tensor", quant_min=0)
        with self.assertRaisesRegex(ValueError, "only supported for torch.int32"):
            IntxFakeQuantizeConfig(
                torch.int16,
                "per_tensor",
                quant_min=-100,
                quant_max=100,
            )
        with self.assertRaisesRegex(ValueError, "invalid for dtype"):
            IntxFakeQuantizeConfig(
                torch.int32,
                "per_tensor",
                quant_min=0,
                quant_max=2**31,
            )
        x = torch.tensor([[-2.0, -1.0, 0.0, 1.0], [2.0, 3.0, 4.0, 5.0]])
        for granularity in (PerToken(), PerAxis(0), PerGroup(2), PerTensor()):
            with self.subTest(granularity=granularity):
                config = IntxFakeQuantizeConfig(
                    torch.int32,
                    granularity,
                    MappingType.ASYMMETRIC,
                    quant_min=0,
                    quant_max=2**16 - 1,
                )
                fake_quantizer = IntxFakeQuantizer(config)
                actual = fake_quantizer(x)
                torch.testing.assert_close(
                    actual,
                    x,
                    atol=float(fake_quantizer.scale.max()),
                    rtol=0,
                )

    def test_fake_quantize_config_dynamic_and_range_learning(self):
        """
        Test that `is_dynamic` and `range_learning` cannot both be set.
        """
        IntxFakeQuantizeConfig(
            torch.int8, "per_channel", is_dynamic=True, range_learning=False
        )
        IntxFakeQuantizeConfig(
            torch.int8, "per_channel", is_dynamic=False, range_learning=True
        )
        with self.assertRaisesRegex(ValueError, "not compatible"):
            IntxFakeQuantizeConfig(
                torch.int8, "per_channel", is_dynamic=True, range_learning=True
            )

    def test_fake_quantized_linear_8da4w(self):
        """
        Test that we can express int8 dynamic activations + int4 weights with `FakeQuantizedLinear`.
        """
        group_size = 128
        torch.manual_seed(self.SEED)
        fq_linear = FakeQuantizedLinear(
            256,
            688,
            bias=False,
            activation_config=IntxFakeQuantizeConfig(
                torch.int8, "per_token", is_symmetric=False
            ),
            weight_config=IntxFakeQuantizeConfig(
                TorchAODType.INT4, group_size=group_size
            ),
        )

        def linear_forward_8da4w(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            """
            Baseline for int8 dynamic per token asymmetric + int4 per group symmetric quant.
            """
            # activations
            (s, zp) = choose_qparams_affine(
                x,
                mapping_type=MappingType.ASYMMETRIC,
                block_size=_get_per_token_block_size(x),
                target_dtype=torch.int8,
                quant_min=-128,
                quant_max=127,
                scale_dtype=torch.float32,
                zero_point_dtype=torch.int32,
            )
            (qmin, qmax) = _get_qmin_qmax(8)
            x_fq = _fake_quantize_per_token(x, s, zp, qmin, qmax)

            # weights
            (s, zp) = get_group_qparams_symmetric(weight, 4, group_size, torch.float32)
            zp = zp.to(torch.int32)
            (qmin, qmax) = _get_qmin_qmax(4)
            w_fq = _fake_quantize_per_channel_group(
                weight, s, zp, qmin, qmax, group_size
            )
            return F.linear(x_fq, w_fq)

        # Compare linear values
        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256)
        x2 = copy.deepcopy(x)
        fq_out = fq_linear(x)
        baseline_out = linear_forward_8da4w(x2, fq_linear.weight)
        torch.testing.assert_close(baseline_out, fq_out, atol=0, rtol=0)

    def test_fake_quantized_linear_4w(self):
        """
        Test that we can express int4 weight only (tinygemm) with `FakeQuantizedLinear`.
        """
        group_size = 128
        weight_config = IntxFakeQuantizeConfig(
            dtype=torch.uint4,
            group_size=group_size,
            is_symmetric=False,
            zero_point_domain=ZeroPointDomain.FLOAT,
        )
        torch.manual_seed(self.SEED)
        fq_linear = FakeQuantizedLinear(
            256,
            688,
            bias=False,
            activation_config=None,
            weight_config=weight_config,
        )

        def linear_forward_4w(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            """
            Baseline for int4 weight only fake quantization that simulates the tinygemm kernel.
            """
            (qmin, qmax) = _get_qmin_qmax(4, symmetric=False)
            (s, zp) = get_groupwise_affine_qparams(weight, 4, group_size, torch.float32)
            zp = zp.to(torch.int32)
            w_fq = _fake_quantize_per_channel_group(
                weight,
                s,
                zp,
                qmin,
                qmax,
                group_size,
                zero_point_domain=ZeroPointDomain.FLOAT,
            )
            return F.linear(x, w_fq)

        # Compare linear values
        torch.manual_seed(self.SEED)
        x = torch.randn(100, 256)
        x2 = copy.deepcopy(x)
        fq_out = fq_linear(x)
        baseline_out = linear_forward_4w(x2, fq_linear.weight)
        torch.testing.assert_close(baseline_out, fq_out, atol=0, rtol=0)

    def test_replace_linear_8da4w(self):
        module = torch.nn.ModuleList(
            [
                torch.nn.Linear(in_features=256, out_features=50, bias=True),
                torch.nn.Linear(in_features=256, out_features=50, bias=False),
            ]
        )
        _replace_linear_8da4w(
            module,
            256,
            False,
            torch.float32,
            torch.float32,
            Int8DynActInt4WeightQATLinear,
            copy_weights=True,
        )
        assert isinstance(module[0], Int8DynActInt4WeightQATLinear)
        assert isinstance(module[1], Int8DynActInt4WeightQATLinear)

    def test_replace_linear_int4(self):
        module = torch.nn.ModuleList(
            [torch.nn.Linear(in_features=256, out_features=50, bias=True)]
        )
        _replace_linear_int4(
            module,
            256,
            8,
            padding_allowed=True,
            precision=torch.bfloat16,
            scales_precision=torch.bfloat16,
            linear_class=Int4WeightOnlyQATLinear,
            copy_weights=True,
        )
        assert not isinstance(module[0], Int4WeightOnlyQATLinear) and isinstance(
            module[0], torch.nn.Linear
        )
        module = torch.nn.ModuleList(
            [torch.nn.Linear(in_features=256, out_features=50, bias=False)]
        )
        _replace_linear_int4(
            module,
            256,
            8,
            padding_allowed=True,
            precision=torch.bfloat16,
            scales_precision=torch.bfloat16,
            linear_class=Int4WeightOnlyQATLinear,
            copy_weights=True,
        )
        assert isinstance(module[0], Int4WeightOnlyQATLinear)

    def test_fake_quantized_embedding_4w(self):
        """
        Test that we can express int4 per group symmetric weight only fake quantization
        with `FakeQuantizedEmbedding`.
        """
        num_embeddings = 64
        embedding_dim = 128
        group_size = 32
        torch.manual_seed(self.SEED)
        fq_embedding = FakeQuantizedEmbedding(
            num_embeddings,
            embedding_dim,
            weight_config=IntxFakeQuantizeConfig(
                TorchAODType.INT4, group_size=group_size
            ),
        )

        def embedding_forward_4w(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
            """
            Baseline for int4 per group symmetric weight only fake quantization.
            """
            (s, zp) = get_group_qparams_symmetric(weight, 4, group_size, torch.float32)
            zp = zp.to(torch.int32)
            (qmin, qmax) = _get_qmin_qmax(4)
            w_fq = _fake_quantize_per_channel_group(
                weight, s, zp, qmin, qmax, group_size
            )
            return F.embedding(x, w_fq)

        # Compare embedding values
        torch.manual_seed(self.SEED)
        x = torch.randint(num_embeddings, (5, 10))
        x2 = copy.deepcopy(x)
        fq_out = fq_embedding(x)
        baseline_out = embedding_forward_4w(x2, fq_embedding.weight)
        torch.testing.assert_close(baseline_out, fq_out, atol=0, rtol=0)

    def test_qat_prototype_bc(self):
        """
        Just to make sure we can import all the old prototype paths.
        We will remove this test in the near future when we actually break BC.
        """
        from torchao.quantization.prototype.qat import (  # noqa: F401, F811, I001
            disable_4w_fake_quant,
            disable_8da4w_fake_quant,
            enable_4w_fake_quant,
            enable_8da4w_fake_quant,
            ComposableQATQuantizer,
            Int8DynActInt4WeightQATLinear,
            Int4WeightOnlyEmbeddingQATQuantizer,
            Int4WeightOnlyQATQuantizer,
            Int8DynActInt4WeightQATQuantizer,
        )
        from torchao.quantization.prototype.qat._module_swap_api import (  # noqa: F401, F811
            disable_4w_fake_quant_module_swap,
            enable_4w_fake_quant_module_swap,
            disable_8da4w_fake_quant_module_swap,
            enable_8da4w_fake_quant_module_swap,
            Int4WeightOnlyQATQuantizerModuleSwap,
            Int8DynActInt4WeightQATQuantizerModuleSwap,
        )
        from torchao.quantization.prototype.qat.affine_fake_quantized_tensor import (  # noqa: F401, F811
            _AffineFakeQuantizedTensor,
            _to_affine_fake_quantized,
        )
        from torchao.quantization.prototype.qat.api import (  # noqa: F401, F811
            ComposableQATQuantizer,
            FakeQuantizeConfig,
        )
        from torchao.quantization.prototype.qat.embedding import (  # noqa: F401, F811
            FakeQuantizedEmbedding,
            Int4WeightOnlyEmbeddingQATQuantizer,
            Int4WeightOnlyEmbedding,
            Int4WeightOnlyQATEmbedding,
        )
        from torchao.quantization.prototype.qat.fake_quantizer import (  # noqa: F401, F811
            FakeQuantizer,
        )
        from torchao.quantization.prototype.qat.linear import (  # noqa: F401, F811
            disable_4w_fake_quant,
            disable_8da4w_fake_quant,
            enable_4w_fake_quant,
            enable_8da4w_fake_quant,
            FakeQuantizedLinear,
            Int4WeightOnlyQATLinear,
            Int4WeightOnlyQATQuantizer,
            Int8DynActInt4WeightQATLinear,
            Int8DynActInt4WeightQATQuantizer,
        )

    def test_qat_config_init(self):
        """
        Test that the correct errors are thrown if `QATConfig` is not instantiated properly.
        """
        base_config = Int4WeightOnlyConfig(group_size=32)
        fq_config = IntxFakeQuantizeConfig(torch.int8, "per_channel")

        # OK
        QATConfig(base_config, step="prepare")
        QATConfig(base_config, step="convert")
        QATConfig(base_config, step=QATStep.PREPARE)
        QATConfig(base_config, step=QATStep.CONVERT)
        QATConfig(activation_config=fq_config, weight_config=fq_config, step="prepare")
        QATConfig(weight_config=fq_config, step="prepare")
        QATConfig(step="convert")

        # OK: good step values
        self.assertEqual(QATConfig(base_config).step, "prepare")
        self.assertEqual(QATConfig(base_config, step="Prepare").step, "prepare")
        self.assertEqual(QATConfig(base_config, step="CONVERT").step, "convert")

        # Bad step
        with self.assertRaisesRegex(ValueError, "`step` must be one of"):
            QATConfig(base_config, step="blah")

        # Step was not a keyword arg
        with self.assertRaisesRegex(
            TypeError, "4 positional arguments but 5 were given"
        ):
            QATConfig(base_config, None, None, "prepare")

        # No configs were provided in prepare step
        with self.assertRaisesRegex(
            ValueError,
            "Must specify `base_config`, `activation_config`, or `weight_config` in the prepare step",
        ):
            QATConfig(step="prepare")

        # Clashing configs are provided
        with self.assertRaisesRegex(ValueError, "Cannot specify both"):
            QATConfig(base_config, weight_config=fq_config, step="prepare")
        with self.assertRaisesRegex(ValueError, "Cannot specify both"):
            QATConfig(base_config, activation_config=fq_config, step="prepare")
        with self.assertRaisesRegex(
            ValueError, "Cannot specify .* in the convert step"
        ):
            QATConfig(weight_config=fq_config, step="convert")

        # FakeQuantizeConfigBase was specified as base_config
        with self.assertRaisesRegex(
            ValueError,
            "was passed as `base_config`. Did you mean to do the following instead?",
        ):
            QATConfig(fq_config, step="prepare")

    def test_quantize_api_prepare(self):
        """
        Test that the following:

            quantize_(model, QATConfig(...))

        can produce the same results as `ComposableQATQuantizer`.
        """
        from torchao.quantization.qat import (
            ComposableQATQuantizer,
            Int4WeightOnlyEmbeddingQATQuantizer,
            Int8DynActInt4WeightQATQuantizer,
        )

        group_size = 16
        torch.manual_seed(self.SEED)
        m = M3()
        baseline_model = copy.deepcopy(m)

        # Baseline quantizer
        baseline_quantizer = ComposableQATQuantizer(
            [
                Int8DynActInt4WeightQATQuantizer(groupsize=group_size),
                Int4WeightOnlyEmbeddingQATQuantizer(group_size=group_size),
            ]
        )
        baseline_model = baseline_quantizer.prepare(baseline_model)

        # quantize_ API
        act_config = IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
        weight_config = IntxFakeQuantizeConfig(TorchAODType.INT4, group_size=group_size)
        qat_config1 = QATConfig(
            activation_config=act_config, weight_config=weight_config
        )
        qat_config2 = QATConfig(weight_config=weight_config)
        quantize_(m, qat_config1)
        quantize_(
            m, qat_config2, filter_fn=lambda m, _: isinstance(m, torch.nn.Embedding)
        )

        # Compare model values
        torch.manual_seed(self.SEED)
        x = m.example_inputs()
        x2 = copy.deepcopy(x)
        out = m(*x)
        baseline_out = baseline_model(*x2)
        torch.testing.assert_close(out, baseline_out, atol=0, rtol=0)

    @parametrize(
        "activation_mapping",
        [MappingType.SYMMETRIC_NO_CLIPPING_ERR, MappingType.ASYMMETRIC],
    )
    def test_static_a16w4_qat_workflow(self, activation_mapping: MappingType):
        if activation_mapping == MappingType.ASYMMETRIC:
            activation_config = IntxFakeQuantizeConfig(
                torch.int32,
                PerTensor(),
                activation_mapping,
                is_dynamic=False,
                quant_min=0,
                quant_max=2**16 - 1,
            )
        else:
            activation_config = IntxFakeQuantizeConfig(
                torch.int16,
                PerTensor(),
                activation_mapping,
                is_dynamic=False,
            )
        weight_config = IntxFakeQuantizeConfig(
            torch.int4,
            PerGroup(2),
            MappingType.SYMMETRIC_NO_CLIPPING_ERR,
        )

        def prepare_model():
            model = torch.nn.Sequential(
                torch.nn.Linear(4, 4),
                torch.nn.ReLU(),
                torch.nn.Linear(4, 2),
            )
            quantize_(
                model,
                IntxStaticActQATConfig(
                    activation_config,
                    weight_config,
                ),
            )
            return model

        torch.manual_seed(self.SEED)
        model = prepare_model()
        calibration_linears = [
            module
            for module in model.modules()
            if isinstance(
                module,
                IntxStaticActQATLinear,
            )
        ]
        module_ids = [id(module) for module in calibration_linears]
        parameter_ids = [
            (id(module.weight), id(module.bias)) for module in calibration_linears
        ]
        for module in calibration_linears:
            module.enable_calibration()

        calibration_inputs = [torch.randn(2, 4), torch.randn(2, 4)]
        with torch.no_grad():
            for x in calibration_inputs:
                model(x)
        for module in calibration_linears:
            module.finalize_calibration()

        activation_scales = [
            module.activation_fake_quantizer.scale.clone()
            for module in calibration_linears
        ]

        reference_linear = FakeQuantizedLinear(
            4,
            4,
            bias=True,
            activation_config=activation_config,
            weight_config=weight_config,
        )
        reference_linear.load_state_dict(
            copy.deepcopy(calibration_linears[0].state_dict())
        )
        observed_input = torch.randn(2, 4, requires_grad=True)
        reference_input = observed_input.detach().clone().requires_grad_()
        observed_output = calibration_linears[0](observed_input)
        reference_output = reference_linear(reference_input)
        output_gradient = torch.randn_like(observed_output)
        observed_output.backward(output_gradient)
        reference_output.backward(output_gradient)
        torch.testing.assert_close(observed_output, reference_output, atol=0, rtol=0)
        torch.testing.assert_close(
            observed_input.grad, reference_input.grad, atol=0, rtol=0
        )
        torch.testing.assert_close(
            calibration_linears[0].weight.grad,
            reference_linear.weight.grad,
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            calibration_linears[0].bias.grad,
            reference_linear.bias.grad,
            atol=0,
            rtol=0,
        )
        calibration_linears[0].zero_grad(set_to_none=True)

        weight_before = calibration_linears[0].weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, foreach=True)
        loss = model(torch.randn(2, 4)).square().mean()
        loss.backward()
        optimizer.step()

        self.assertFalse(torch.equal(calibration_linears[0].weight, weight_before))
        for module, scale in zip(calibration_linears, activation_scales):
            torch.testing.assert_close(
                module.activation_fake_quantizer.scale, scale, atol=0, rtol=0
            )

        for module in calibration_linears:
            module.enable_calibration()
        recalibration_inputs = [x * 16 for x in calibration_inputs]
        with torch.no_grad():
            for x in recalibration_inputs:
                model(x)
        for module in calibration_linears:
            module.finalize_calibration()

        expected_min = torch.stack([x.min() for x in recalibration_inputs]).min()
        expected_max = torch.stack([x.max() for x in recalibration_inputs]).max()
        recalibrated_observer = calibration_linears[0].activation_observer
        torch.testing.assert_close(
            recalibrated_observer.min_val, expected_min, atol=0, rtol=0
        )
        torch.testing.assert_close(
            recalibrated_observer.max_val, expected_max, atol=0, rtol=0
        )
        self.assertFalse(
            torch.equal(
                calibration_linears[0].activation_fake_quantizer.scale,
                activation_scales[0],
            )
        )
        self.assertEqual([id(module) for module in calibration_linears], module_ids)
        self.assertEqual(
            [(id(module.weight), id(module.bias)) for module in calibration_linears],
            parameter_ids,
        )

        state_dict = copy.deepcopy(model.state_dict())
        self.assertFalse(any("activation_observer" in key for key in state_dict))
        torch.manual_seed(self.SEED)
        restored = prepare_model()
        restored.load_state_dict(state_dict)
        x = torch.randn(2, 4)
        torch.testing.assert_close(restored(x), model(x), atol=0, rtol=0)

        restored_linears = [
            module
            for module in restored.modules()
            if isinstance(
                module,
                IntxStaticActQATLinear,
            )
        ]
        for module, restored_module in zip(calibration_linears, restored_linears):
            torch.testing.assert_close(
                restored_module.activation_fake_quantizer.scale,
                module.activation_fake_quantizer.scale,
                atol=0,
                rtol=0,
            )

        restored.to(dtype=torch.float64)
        for module in restored_linears:
            self.assertEqual(
                module.activation_fake_quantizer.scale.dtype, torch.float64
            )

    def test_quantize_api_errors(self):
        """
        Test that we throw exceptions with helpful error messages if `quantize_`
        runs into unexpected configurations.
        """
        fq_config = IntxFakeQuantizeConfig(torch.int8, group_size=32)
        qat_config = QATConfig(activation_config=fq_config, weight_config=fq_config)
        m = M3()

        # Embedding currently only supports weight-only quantization
        with self.assertRaisesRegex(
            ValueError, "Activation fake quantization is not supported for embedding"
        ):
            quantize_(m, qat_config, lambda m, _: isinstance(m, torch.nn.Embedding))

        # Only linear and embedding are supported currently
        with self.assertRaisesRegex(ValueError, "does not have QAT support"):
            quantize_(m, qat_config, lambda m, _: isinstance(m, torch.nn.ReLU))

    def test_fake_quantize_config_torch_intx(self):
        """
        Test that `IntxFakeQuantizeConfig` works with torch.intx.
        """
        group_size = 16
        config1 = IntxFakeQuantizeConfig(TorchAODType.INT4, group_size=group_size)
        config2 = IntxFakeQuantizeConfig(torch.int4, group_size=group_size)
        linear1 = FakeQuantizedLinear(32, 64, weight_config=config1)
        linear2 = FakeQuantizedLinear(32, 64, weight_config=config2)
        linear2.weight = linear1.weight
        torch.manual_seed(self.SEED)
        x = torch.randn((1, 32)).to(torch.float)
        x2 = copy.deepcopy(x)
        out1 = linear1(*x)
        out2 = linear2(*x2)
        torch.testing.assert_close(out1, out2, atol=0, rtol=0)

    def test_fake_quantizer_repr(self):
        """
        Test that `repr(IntxFakeQuantizer(config))` exposes useful config details.
        """
        config = IntxFakeQuantizeConfig(torch.int4, group_size=128)
        fake_quantizer = IntxFakeQuantizer(config)
        fake_quantizer_repr = repr(fake_quantizer)
        self.assertTrue("dtype=torch.int4" in fake_quantizer_repr)
        self.assertTrue("group_size=128" in fake_quantizer_repr)
        self.assertTrue("PerGroup" in fake_quantizer_repr)
        self.assertTrue("MappingType.SYMMETRIC" in fake_quantizer_repr)

    def test_qat_linear_bias(self):
        """
        Test that QAT supports linear bias.
        """
        m = ModelWithLinearBias()
        act_config = IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
        weight_config = IntxFakeQuantizeConfig(TorchAODType.INT4, group_size=32)
        qat_config = QATConfig(
            activation_config=act_config, weight_config=weight_config
        )
        quantize_(m, qat_config)
        example_inputs = m.example_inputs()
        m(*example_inputs)

    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_fake_quantize_per_token_vs_convert(self, dtype: torch.dtype):
        """
        Test that the following produce the exact same numerics:
          1. IntxFakeQuantizer with asymmetric per_token config
          2. torchao.quantization.utils.per_token_dynamic_quant
        """
        from torchao.quantization.utils import per_token_dynamic_quant

        torch.manual_seed(self.SEED)
        x = torch.randn(1, 235, 2048).to(dtype)
        config = IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
        fake_quantizer = IntxFakeQuantizer(config)
        fake_quantizer_out = fake_quantizer(x)
        baseline_out = per_token_dynamic_quant(x)
        torch.testing.assert_close(fake_quantizer_out, baseline_out, atol=0, rtol=0)

    @parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    def test_qat_8da4w_prepare_vs_convert(self, dtype: torch.dtype):
        """
        Test that the prepare and convert steps of Int8DynActInt4QATQuantizer produces
        numerics that match exactly over N trials.
        """
        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer

        num_trials = 1000
        group_size = 16
        non_inf_sqnr = []

        for seed in range(self.SEED, self.SEED + num_trials):
            torch.manual_seed(seed)
            m = M4(dtype)
            torch.manual_seed(seed)
            x = m.example_inputs()

            quantizer = Int8DynActInt4WeightQATQuantizer(
                groupsize=group_size, precision=dtype, scales_precision=dtype
            )
            prepared = quantizer.prepare(m)
            prepared_out = prepared(*x)
            converted = quantizer.convert(prepared)
            converted_out = converted(*x)
            sqnr = compute_error(prepared_out, converted_out).item()
            if sqnr != float("inf"):
                non_inf_sqnr.append(sqnr)

        avg_sqnr = (
            sum(non_inf_sqnr) / len(non_inf_sqnr) if len(non_inf_sqnr) > 0 else -1
        )
        fail_message = "%s/%s trials did not match exactly, average sqnr = %s" % (
            len(non_inf_sqnr),
            num_trials,
            avg_sqnr,
        )
        self.assertEqual(len(non_inf_sqnr), 0, fail_message)

    def test_fake_quantize_config_eps(self):
        """
        Test that users can set arbitrary eps value in `IntxFakeQuantizeConfig`.
        """
        eps = 0.00123
        x = torch.randn(2, 3).to(torch.float32)
        scale, zp = choose_qparams_affine(
            x,
            mapping_type=MappingType.ASYMMETRIC,
            block_size=(1, 3),
            target_dtype=torch.int8,
            quant_min=-128,
            quant_max=127,
            eps=eps,
        )
        expected_out = _fake_quantize_per_token(x, scale, zp, -128, 127)
        config = IntxFakeQuantizeConfig(
            torch.int8,
            "per_token",
            is_symmetric=False,
            eps=eps,
        )
        fake_quantizer = IntxFakeQuantizer(config)
        actual_out = fake_quantizer(x)
        torch.testing.assert_close(expected_out, actual_out, atol=0, rtol=0)

    def test_qat_8da4w_eps(self):
        """
        Test that the 8da4w QAT flow uses the expected eps.
        """
        from torchao.quantization.qat import Int8DynActInt4WeightQATQuantizer
        from torchao.quantization.utils import per_token_dynamic_quant

        group_size = 16
        torch.manual_seed(self.SEED)
        m = M()
        quantizer = Int8DynActInt4WeightQATQuantizer(groupsize=group_size)

        # prepare
        prepared_model = quantizer.prepare(m)
        self.assertEqual(
            prepared_model.linear1.activation_fake_quantizer.config.eps,
            torch.finfo(torch.float32).eps,
        )

        # convert
        converted_model = quantizer.convert(m)
        x = m.example_inputs()[0]
        _input = per_token_dynamic_quant(
            x,
            scale_dtype=torch.float32,
            zero_point_dtype=torch.float32,
            eps=torch.finfo(torch.float32).eps,
        )
        _weight_dq = dequantize_affine(
            converted_model.linear1.weight,
            (1, group_size),
            converted_model.linear1.scales,
            converted_model.linear1.zeros,
            torch.int8,
            quant_min=-8,
            quant_max=7,
            output_dtype=torch.float32,
        )
        expected_out = torch.nn.functional.linear(
            _input,
            _weight_dq,
            converted_model.linear1.bias,
        )
        actual_out = converted_model.linear1(x)
        torch.testing.assert_close(expected_out, actual_out, atol=0, rtol=0)

    @parametrize("is_symmetric", [True, False])
    def test_fake_quantizer_range_learning(self, is_symmetric):
        """
        Test that range learning requires `IntxFakeQuantizer`s to be initialized correctly.
        """
        config = IntxFakeQuantizeConfig(
            torch.int8,
            "per_channel",
            is_dynamic=False,
            range_learning=True,
            scale_precision=torch.float32,
            zero_point_precision=torch.float32,
            is_symmetric=is_symmetric,
        )
        fake_quantizer = IntxFakeQuantizer(config)
        example_inputs = (torch.randn(2, 3),)

        # Not initialized, should fail
        self.assertFalse(fake_quantizer._initialized)
        self.assertIsNone(fake_quantizer.scale)
        self.assertIsNone(fake_quantizer.zero_point)
        with self.assertRaisesRegex(
            ValueError,
            "Please call `torchao.quantization.qat.initialize_fake_quantizers` "
            "before initializing the optimizer and beginning training.",
        ):
            fake_quantizer(*example_inputs)

        # Should pass after initializing
        initialize_fake_quantizers(fake_quantizer, example_inputs)
        self.assertTrue(fake_quantizer._initialized)
        self.assertIsInstance(fake_quantizer.scale, torch.nn.Parameter)
        self.assertTrue(fake_quantizer.scale.requires_grad)
        if config.is_symmetric:
            self.assertFalse(isinstance(fake_quantizer.zero_point, torch.nn.Parameter))
            self.assertTrue(torch.all(fake_quantizer.zero_point == 0))
        else:
            self.assertIsInstance(fake_quantizer.zero_point, torch.nn.Parameter)
            self.assertTrue(fake_quantizer.zero_point.requires_grad)
        fake_quantizer(*example_inputs)

    @parametrize("is_symmetric", [True, False])
    def test_qat_range_learning(self, is_symmetric):
        """
        Test end-to-end QAT flow with range learning.
        """
        config = IntxFakeQuantizeConfig(
            torch.int8,
            "per_channel",
            is_dynamic=False,
            range_learning=True,
            scale_precision=torch.float32,
            zero_point_precision=torch.float32,
            is_symmetric=is_symmetric,
        )
        m = M()
        example_inputs = m.example_inputs()
        quantize_(m, QATConfig(weight_config=config))

        # Not initialized, should fail
        for t in m._get_all_weight_qparams():
            self.assertIsNone(t)
        with self.assertRaisesRegex(
            ValueError,
            "Please call `torchao.quantization.qat.initialize_fake_quantizers` "
            "before initializing the optimizer and beginning training.",
        ):
            m(*example_inputs)

        # Should pass after initializing
        # All scales and zero points should be in `m.parameters()`
        initialize_fake_quantizers(m, example_inputs)
        params = set(m.parameters())

        for scale in m._get_all_weight_scales():
            self.assertIsInstance(scale, torch.nn.Parameter)
            self.assertTrue(scale.requires_grad)
            self.assertTrue(scale in params)

        for zero_point in m._get_all_weight_zero_points():
            if config.is_symmetric:
                self.assertFalse(isinstance(zero_point, torch.nn.Parameter))
                self.assertTrue(torch.all(zero_point == 0))
            else:
                self.assertIsInstance(zero_point, torch.nn.Parameter)
                self.assertTrue(zero_point.requires_grad)
                self.assertTrue(zero_point in params)

        m(*example_inputs)

        # Simulate training
        num_steps = 10
        optimizer = torch.optim.SGD(
            m.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-5
        )
        loss_fn = torch.nn.CrossEntropyLoss()
        for i in range(num_steps):
            prev_scale = copy.deepcopy(m.linear1.weight_fake_quantizer.scale)
            prev_weight = copy.deepcopy(m.linear1.weight)
            optimizer.zero_grad()
            target = torch.randn(1, 512).float()
            out = m(*example_inputs)
            loss = loss_fn(out, target)
            loss.backward()
            optimizer.step()
            # Assert that scales have valid gradients and are being updated
            new_scale = m.linear1.weight_fake_quantizer.scale
            self.assertIsNotNone(new_scale.grad)
            self.assertNotEqual(torch.count_nonzero(new_scale.grad), 0)
            self.assertFalse(torch.equal(new_scale, prev_scale))
            # Assert that weights have valid gradients and are being updated
            new_weight = m.linear1.weight
            self.assertIsNotNone(new_weight.grad)
            self.assertNotEqual(torch.count_nonzero(new_weight.grad), 0)
            self.assertFalse(torch.equal(new_weight, prev_weight))

    def test_qat_fp8a4w_quantizer(self):
        """
        Test basic model training with `Float8ActInt4WeightQATQuantizer`.
        """
        torch.manual_seed(self.SEED)
        m = M()
        qat_quantizer = Float8ActInt4WeightQATQuantizer()
        qat_model = qat_quantizer.prepare(m)
        for linear in [m.linear1, m.sub.linear, m.linear2]:
            self.assertIsInstance(linear, FakeQuantizedLinear)
            self.assertIsInstance(
                linear.activation_fake_quantizer,
                Float8FakeQuantizer,
            )
            self.assertIsInstance(linear.weight_fake_quantizer, IntxFakeQuantizer)
        prev_weight = copy.deepcopy(m.linear1.weight)

        # Simulate training
        optimizer = torch.optim.SGD(
            m.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-5
        )
        loss_fn = torch.nn.CrossEntropyLoss()
        optimizer.zero_grad()
        target = torch.randn(1, 512).float()
        example_inputs = m.example_inputs()
        out = qat_model(*example_inputs)
        loss = loss_fn(out, target)
        loss.backward()
        optimizer.step()
        # Assert that weights have valid gradients and are being updated
        new_weight = m.linear1.weight
        self.assertIsNotNone(new_weight.grad)
        self.assertNotEqual(torch.count_nonzero(new_weight.grad), 0)
        self.assertFalse(torch.equal(new_weight, prev_weight))

    def test_qat_api_deprecation(self):
        """
        Test that the appropriate deprecation warning is logged exactly once per class.
        """
        from torchao.quantization.qat import (
            FakeQuantizeConfig,
            FakeQuantizer,
            from_intx_quantization_aware_training,
            intx_quantization_aware_training,
        )

        # Reset deprecation warning state, otherwise we won't log warnings here
        warnings.resetwarnings()

        # Map from deprecated API to the args needed to instantiate it
        deprecated_apis_to_args = {
            IntXQuantizationAwareTrainingConfig: (),
            FromIntXQuantizationAwareTrainingConfig: (),
            intx_quantization_aware_training: (),
            from_intx_quantization_aware_training: (),
            FakeQuantizeConfig: (torch.int8, "per_channel"),
            FakeQuantizer: (IntxFakeQuantizeConfig(torch.int8, "per_channel"),),
        }

        with warnings.catch_warnings(record=True) as _warnings:
            # Call each deprecated API twice
            for cls, args in deprecated_apis_to_args.items():
                cls(*args)
                cls(*args)

            # Each call should trigger the warning only once
            self.assertEqual(len(_warnings), len(deprecated_apis_to_args))
            for w in _warnings:
                self.assertIn(
                    "is deprecated and will be removed in a future release",
                    str(w.message),
                )

    def test_qat_api_convert_no_quantization(self):
        """
        Test that `QATConfig(step="convert")` swaps back to nn modules without quantization.
        """
        torch.manual_seed(self.SEED)
        m = M()
        baseline_model = copy.deepcopy(m)

        # Prepare swaps to FakeQuantizedLinear
        quantize_(m, QATConfig(Int4WeightOnlyConfig(), step="prepare"))
        self.assertEqual(type(m.linear1), FakeQuantizedLinear)
        self.assertEqual(type(m.sub.linear), FakeQuantizedLinear)
        self.assertEqual(type(m.linear2), FakeQuantizedLinear)

        # Convert without a `base_config` swaps back to nn.Linear
        quantize_(m, QATConfig(step="convert"))
        self.assertEqual(type(m.linear1), torch.nn.Linear)
        self.assertEqual(type(m.sub.linear), torch.nn.Linear)
        self.assertEqual(type(m.linear2), torch.nn.Linear)

        # Model weights should be identical to before
        torch.manual_seed(self.SEED)
        x = m.example_inputs()
        x2 = copy.deepcopy(x)
        out = m(*x)
        baseline_out = baseline_model(*x2)
        torch.testing.assert_close(out, baseline_out, atol=0, rtol=0)

    def test_float8_fake_quantize_config(self):
        """
        Test that the correct errors are thrown if `Float8FakeQuantizeConfig` is not instantiated properly.
        """
        # OK
        Float8FakeQuantizeConfig(torch.float8_e4m3fn)
        Float8FakeQuantizeConfig(torch.float8_e4m3fn, PerRow())
        Float8FakeQuantizeConfig(torch.float8_e4m3fn, PerTensor())

        with self.assertRaisesRegex(ValueError, "not a float8 dtype"):
            Float8FakeQuantizeConfig(torch.int8)
        with self.assertRaisesRegex(
            ValueError, "Please specify the granularity object instead of the class"
        ):
            Float8FakeQuantizeConfig(granularity=PerRow)
        with self.assertRaisesRegex(
            ValueError, "Expected PerRow or PerTensor granularity"
        ):
            Float8FakeQuantizeConfig(granularity=PerToken())

    @parametrize("granularity", [PerTensor(), PerRow()])
    def test_float8_fake_quantize(self, granularity: Granularity):
        """
        Test that `Float8FakeQuantizer` is numerically close to `Float8Tensor`.
        """
        dtype = torch.float8_e4m3fn
        fq_config = Float8FakeQuantizeConfig(dtype, granularity)
        fake_quantizer = Float8FakeQuantizer(fq_config)
        torch.manual_seed(self.SEED)
        x = torch.randn(32, 64)
        out = fake_quantizer(x)
        out_expected = Float8Tensor.from_hp(x, dtype, granularity).dequantize()
        sqnr = compute_error(out, out_expected)
        self.assertGreater(sqnr, 16)

    def test_fake_quantizer_enabled_attribute(self):
        """
        Test that `Int4WeightFakeQuantizer` and `Float8FakeQuantizer` initialize
        `enabled = True` and gate fake quantization in forward, matching the
        behavior of `IntxFakeQuantizer`.
        """
        # Int4WeightFakeQuantizer: enabled gate exercised on CPU via the
        # bf16 activation path, which only uses ATen ops.
        int4_config = Int4WeightFakeQuantizeConfig(
            group_size=32,
            activation_dtype=torch.bfloat16,
        )
        int4_fake_quantizer = Int4WeightFakeQuantizer(int4_config)
        self.assertTrue(int4_fake_quantizer.enabled)

        torch.manual_seed(self.SEED)
        w = torch.randn(64, 64, dtype=torch.bfloat16)

        int4_fake_quantizer.enabled = False
        torch.testing.assert_close(int4_fake_quantizer(w), w, atol=0, rtol=0)

        int4_fake_quantizer.enabled = True
        self.assertFalse(torch.equal(int4_fake_quantizer(w), w))

        # Float8FakeQuantizer: only the disabled path is exercised here,
        # since the enabled path requires fp8-capable hardware (covered by
        # `test_float8_fake_quantize`).
        float8_config = Float8FakeQuantizeConfig(torch.float8_e4m3fn, PerRow())
        float8_fake_quantizer = Float8FakeQuantizer(float8_config)
        self.assertTrue(float8_fake_quantizer.enabled)

        x = torch.randn(32, 64)
        float8_fake_quantizer.enabled = False
        torch.testing.assert_close(float8_fake_quantizer(x), x, atol=0, rtol=0)

    def _test_quantize_api_against_ptq(
        self,
        base_config: AOBaseConfig,
        target_prepare_sqnr: float,
        target_convert_sqnr: float,
        dtype: torch.dtype = torch.bfloat16,
        module_type: str = "linear",
    ):
        """
        Test the following:

            quantize_(model, QATConfig(base_config, step="prepare"))
            quantize_(model, QATConfig(base_config, step="convert"))

        and compare model outputs of each step against:

            quantize_(model, base_config)
        """
        torch.manual_seed(self.SEED)
        device = get_current_accelerator_device()

        if module_type == "linear":
            m = M().to(dtype).to(device)
            example_inputs = (m.example_inputs()[0].to(dtype).to(device),)
            filter_fn = lambda m, fqn: isinstance(m, torch.nn.Linear)
        elif module_type == "embedding":
            m = M3().to(dtype).to(device)
            example_inputs = (m.example_inputs()[0].to(device),)
            filter_fn = lambda m, fqn: isinstance(m, torch.nn.Embedding)
        else:
            raise ValueError(f"Unknown module type {module_type}")

        # baseline
        m_baseline = copy.deepcopy(m)
        quantize_(m_baseline, base_config, filter_fn)
        out_baseline = m_baseline(*example_inputs)

        # compare prepare
        quantize_(m, QATConfig(base_config, step="prepare"), filter_fn)
        out_prepared = m(*example_inputs)
        prepare_sqnr = compute_error(out_prepared, out_baseline)
        self.assertGreaterEqual(prepare_sqnr, target_prepare_sqnr)

        # compare convert
        quantize_(m, QATConfig(base_config, step="convert"), filter_fn)
        out_converted = m(*example_inputs)
        convert_sqnr = compute_error(out_converted, out_baseline)
        self.assertGreaterEqual(convert_sqnr, target_convert_sqnr)

    @parametrize("granularity", [PerTensor(), PerRow()])
    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @unittest.skipIf(
        not (is_sm_at_least_89() or is_MI300() or is_MI350()),
        "Need sm89+ or MI300/MI350",
    )
    def test_quantize_api_fp8_fp8(self, granularity: Granularity):
        """
        Test the following:
            quantize_(model, QATConfig(Float8DynamicActivationFloat8Weight(), step="prepare"))
            quantize_(model, QATConfig(Float8DynamicActivationFloat8Weight(), step="convert"))
        """
        self._test_quantize_api_against_ptq(
            Float8DynamicActivationFloat8WeightConfig(granularity=granularity),
            target_prepare_sqnr=15,
            target_convert_sqnr=float("inf"),
        )

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @unittest.skipIf(not is_sm_at_least_89(), "Need sm89+")
    @unittest.skipIf(not _is_mslk_available(), "Requires mslk >= 1.0.0")
    def test_quantize_api_fp8_int4(self):
        """
        Test the following:
            quantize_(model, QATConfig(Float8DynamicActivationInt4WeightConfig(), step="prepare"))
            quantize_(model, QATConfig(Float8DynamicActivationInt4WeightConfig(), step="convert"))
        """
        self._test_quantize_api_against_ptq(
            Float8DynamicActivationInt4WeightConfig(),
            target_prepare_sqnr=22,
            target_convert_sqnr=float("inf"),
        )

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @unittest.skipIf(not _is_mslk_available(), "Requires mslk >= 1.0.0")
    @unittest.skipIf(is_fbcode(), "cutlass cannot initialize")
    @parametrize("version", [1, 2])
    @parametrize(
        "packing_format", [Int4PackingFormat.PLAIN, Int4PackingFormat.PRESHUFFLED]
    )
    def test_quantize_api_int4(self, version: int, packing_format: Int4PackingFormat):
        """
        Test the following:
            quantize_(model, QATConfig(Int4WeightOnlyConfig(), step="prepare"))
            quantize_(model, QATConfig(Int4WeightOnlyConfig(), step="convert"))
        """
        self._test_quantize_api_against_ptq(
            Int4WeightOnlyConfig(version=version, int4_packing_format=packing_format),
            target_prepare_sqnr=45 if version == 2 else 12,
            target_convert_sqnr=float("inf"),
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    @parametrize(
        "weight_dtype, weight_granularity, dtype",
        [
            (weight_dtype, weight_granularity, dtype)
            for weight_dtype in [getattr(torch, f"int{i}") for i in range(2, 9)]
            for weight_granularity in [PerGroup(32), PerAxis(0)]
            for dtype in [torch.bfloat16, torch.float32]
        ],
    )
    def test_quantize_api_int8_intx(self, weight_dtype, weight_granularity, dtype):
        """
        Test the following:
            quantize_(model, QATConfig(Int8DynamicActivationIntxWeightConfig(), step="prepare"))
            quantize_(model, QATConfig(Int8DynamicActivationIntxWeightConfig(), step="convert"))
        """
        self._test_quantize_api_against_ptq(
            Int8DynamicActivationIntxWeightConfig(
                weight_dtype=weight_dtype, weight_granularity=weight_granularity
            ),
            target_prepare_sqnr=float("inf"),
            target_convert_sqnr=float("inf"),
            dtype=dtype,
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    @skip_if_xpu("XPU enablement in progress")
    @parametrize(
        "act_mapping_type, dtype",
        [
            (mapping_type, dtype)
            for mapping_type in [MappingType.SYMMETRIC, MappingType.ASYMMETRIC]
            for dtype in [torch.bfloat16, torch.float32]
        ],
    )
    def test_quantize_api_int8_int8(self, act_mapping_type, dtype):
        self._test_quantize_api_against_ptq(
            Int8DynamicActivationInt8WeightConfig(
                act_mapping_type=act_mapping_type
            ),
            target_prepare_sqnr=35,
            target_convert_sqnr=float("inf"),
            dtype=dtype,
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    @skip_if_xpu("XPU enablement in progress")
    @parametrize(
        "granularity, dtype",
        [
            (granularity, dtype)
            for granularity in [PerRow(), PerGroup(32), PerTensor()]
            for dtype in [torch.bfloat16, torch.float32]
        ],
    )
    def test_quantize_api_int8_weight_only(self, granularity, dtype):
        target_prepare_sqnr = (
            40 if isinstance(granularity, (PerRow, PerTensor)) else float("inf")
        )
        self._test_quantize_api_against_ptq(
            Int8WeightOnlyConfig(granularity=granularity),
            target_prepare_sqnr=target_prepare_sqnr,
            target_convert_sqnr=float("inf"),
            dtype=dtype,
        )

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    @skip_if_xpu("XPU enablement in progress")
    @parametrize(
        "weight_dtype, granularity, dtype, module_type",
        [
            (weight_dtype, granularity, dtype, module_type)
            for weight_dtype in [getattr(torch, f"int{i}") for i in range(2, 9)]
            for granularity in [PerGroup(32), PerAxis(0)]
            for dtype in [torch.bfloat16, torch.float32]
            for module_type in ["linear", "embedding"]
        ],
    )
    def test_quantize_api_intx(self, weight_dtype, granularity, dtype, module_type):
        """
        Test the following:
            quantize_(model, QATConfig(IntxWeightOnlyConfig(), step="prepare"))
            quantize_(model, QATConfig(IntxWeightOnlyConfig(), step="convert"))
        """
        self._test_quantize_api_against_ptq(
            IntxWeightOnlyConfig(weight_dtype=weight_dtype, granularity=granularity),
            target_prepare_sqnr=float("inf"),
            target_convert_sqnr=float("inf"),
            dtype=dtype,
            module_type=module_type,
        )

    def test_infer_fp8_int4_config(self):
        """
        Test that fake quantize configs are correctly inferred from
        `Float8DynamicActivationInt4WeightConfig`.
        """
        from torchao.quantization.qat.fake_quantize_config import (
            _infer_fake_quantize_configs,
        )

        base_config = Float8DynamicActivationInt4WeightConfig()
        (act_config, weight_config) = _infer_fake_quantize_configs(base_config)
        self.assertIsInstance(act_config, Float8FakeQuantizeConfig)
        self.assertEqual(act_config.dtype, e4m3_dtype)
        self.assertIsInstance(act_config.granularity, PerRow)
        self.assertIsInstance(weight_config, Int4WeightFakeQuantizeConfig)
        self.assertEqual(weight_config.group_size, 128)
        self.assertEqual(weight_config.activation_dtype, e4m3_dtype)

    @parametrize("group_size", [256, 128, 64, 32])
    def test_infer_int4_weight_only_config(self, group_size: int):
        """
        Test that fake quantize configs are correctly inferred from `Int4WeightOnlyConfig`.
        """
        from torchao.quantization.qat.fake_quantize_config import (
            _infer_fake_quantize_configs,
        )

        base_config = Int4WeightOnlyConfig(version=2, group_size=group_size)
        (act_config, weight_config) = _infer_fake_quantize_configs(base_config)
        self.assertIsNone(act_config)
        self.assertIsInstance(weight_config, Int4WeightFakeQuantizeConfig)
        self.assertEqual(weight_config.group_size, group_size)
        self.assertEqual(weight_config.activation_dtype, torch.bfloat16)

    def test_infer_int8_configs(self):
        from torchao.quantization.qat.fake_quantize_config import (
            _infer_fake_quantize_configs,
        )

        base_config = Int8DynamicActivationInt8WeightConfig()
        act_config, weight_config = _infer_fake_quantize_configs(base_config)
        self.assertIsInstance(act_config, IntxFakeQuantizeConfig)
        self.assertEqual(act_config.dtype, torch.int8)
        self.assertIsInstance(act_config.granularity, PerToken)
        self.assertEqual(act_config.mapping_type, MappingType.SYMMETRIC)
        self.assertIsInstance(weight_config, IntxFakeQuantizeConfig)
        self.assertEqual(weight_config.dtype, torch.int8)
        self.assertIsInstance(weight_config.granularity, PerAxis)
        self.assertEqual(weight_config.granularity.axis, 0)
        self.assertTrue(weight_config.is_symmetric)

        base_config = Int8DynamicActivationInt8WeightConfig(
            act_mapping_type=MappingType.ASYMMETRIC
        )
        act_config, weight_config = _infer_fake_quantize_configs(base_config)
        self.assertEqual(act_config.mapping_type, MappingType.ASYMMETRIC)
        self.assertTrue(weight_config.is_symmetric)

        for granularity, expected_granularity in (
            (PerRow(), PerAxis(0)),
            (PerGroup(64), PerGroup(64)),
            (PerTensor(), PerTensor()),
        ):
            base_config = Int8WeightOnlyConfig(granularity=granularity)
            act_config, weight_config = _infer_fake_quantize_configs(base_config)
            self.assertIsNone(act_config)
            self.assertIsInstance(weight_config, IntxFakeQuantizeConfig)
            self.assertEqual(weight_config.dtype, torch.int8)
            self.assertEqual(weight_config.granularity, expected_granularity)
            self.assertEqual(weight_config.mapping_type, MappingType.SYMMETRIC)
            self.assertEqual(weight_config.eps, torch.finfo(torch.float32).eps)

        with self.assertRaisesRegex(AssertionError, "Only PerRow"):
            _infer_fake_quantize_configs(
                Int8DynamicActivationInt8WeightConfig(granularity=PerTensor())
            )

    @unittest.skipIf(not is_sm_at_least_89(), "Need sm89+")
    @parametrize("use_per_tensor_scale", [True, False])
    def test_quantize_api_nvfp4(self, use_per_tensor_scale: bool):
        """
        Test the following:
            quantize_(model, QATConfig(NVFP4DynamicActivationNVFP4WeightConfig(), step="prepare"))
            quantize_(model, QATConfig(NVFP4DynamicActivationNVFP4WeightConfig(), step="convert"))
        """
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig

        self._test_quantize_api_against_ptq(
            NVFP4DynamicActivationNVFP4WeightConfig(
                use_dynamic_per_tensor_scale=use_per_tensor_scale
            ),
            target_prepare_sqnr=float("inf"),
            target_convert_sqnr=float("inf"),
        )

    @unittest.skipIf(not is_sm_at_least_89(), "Need sm89+")
    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("use_per_tensor_scale", [True, False])
    def test_qat_nvfp4(self, use_per_tensor_scale: bool):
        """
        Test QAT with `NVFP4FakeQuantizeConfig`.
        """
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor
        from torchao.prototype.qat import (
            NVFP4FakeQuantizeConfig,
            NVFP4FakeQuantizedLinear,
        )

        torch.manual_seed(self.SEED)
        m = M().cuda()
        baseline_model = copy.deepcopy(m)
        base_config = NVFP4DynamicActivationNVFP4WeightConfig(
            use_dynamic_per_tensor_scale=use_per_tensor_scale
        )
        quantize_(baseline_model, base_config)
        qat_config = QATConfig(
            activation_config=NVFP4FakeQuantizeConfig(use_per_tensor_scale),
            weight_config=NVFP4FakeQuantizeConfig(use_per_tensor_scale),
            step="prepare",
        )
        quantize_(m, qat_config)
        self.assertEqual(type(m.linear1), NVFP4FakeQuantizedLinear)
        self.assertEqual(type(m.linear2), NVFP4FakeQuantizedLinear)
        self.assertEqual(type(m.sub.linear), NVFP4FakeQuantizedLinear)

        # Compare prepared values
        torch.manual_seed(self.SEED)
        x = m.example_inputs("cuda")
        out = m(*x)
        baseline_out = baseline_model(*x)
        sqnr = compute_error(out, baseline_out).item()
        self.assertGreaterEqual(sqnr, float("inf"))

        # Compare converted values
        quantize_(m, QATConfig(base_config, step="convert"))
        self.assertEqual(type(m.linear1), torch.nn.Linear)
        self.assertEqual(type(m.linear2), torch.nn.Linear)
        self.assertEqual(type(m.sub.linear), torch.nn.Linear)
        self.assertEqual(type(m.linear1.weight), NVFP4Tensor)
        self.assertEqual(type(m.linear2.weight), NVFP4Tensor)
        self.assertEqual(type(m.sub.linear.weight), NVFP4Tensor)
        out = m(*x)
        sqnr = compute_error(out, baseline_out).item()
        self.assertGreaterEqual(sqnr, float("inf"))

    @unittest.skipIf(not is_sm_at_least_89(), "Need sm89+")
    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("use_per_tensor_scale", [True, False])
    @parametrize("use_bias", [True, False])
    def test_qat_nvfp4_training(self, use_per_tensor_scale: bool, use_bias: bool):
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig

        torch.manual_seed(self.SEED)
        m = M(bias=use_bias).cuda()
        base_config = NVFP4DynamicActivationNVFP4WeightConfig(
            use_dynamic_per_tensor_scale=use_per_tensor_scale
        )
        quantize_(m, QATConfig(base_config, step="prepare"))

        # Simulate training
        num_steps = 10
        optimizer = torch.optim.SGD(
            m.parameters(), lr=0.001, momentum=0.9, weight_decay=1e-5
        )
        loss_fn = torch.nn.CrossEntropyLoss()
        for i in range(num_steps):
            example_inputs = m.example_inputs("cuda")
            prev_weight = copy.deepcopy(m.linear1.weight)
            optimizer.zero_grad()
            target = torch.randn(1, 512).float().cuda()
            out = m(*example_inputs)
            loss = loss_fn(out, target)
            loss.backward()
            optimizer.step()
            # Assert that weights have valid gradients and are being updated
            new_weight = m.linear1.weight
            self.assertIsNotNone(new_weight.grad)
            self.assertNotEqual(torch.count_nonzero(new_weight.grad), 0)
            self.assertFalse(torch.equal(new_weight, prev_weight))
            # Bias gradients must also flow, otherwise biases are silently frozen
            if use_bias:
                self.assertIsNotNone(m.linear1.bias.grad)
                self.assertNotEqual(torch.count_nonzero(m.linear1.bias.grad), 0)

    @unittest.skipIf(not is_sm_at_least_89(), "Need sm89+")
    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_nvfp4_fake_quanitzed_linear_mixed_precision(self):
        """
        Test `NVFP4FakeQuantizedLinear` with bf16 input activations and fp32 weights.
        """
        from torchao.prototype.qat.nvfp4 import (
            NVFP4FakeQuantizeConfig,
            NVFP4FakeQuantizedLinear,
        )

        activation_dtype = torch.bfloat16
        weight_dtype = torch.float32
        linear = torch.nn.Linear(128, 512, dtype=weight_dtype).cuda()
        activation_config = NVFP4FakeQuantizeConfig(use_per_tensor_scale=True)
        weight_config = NVFP4FakeQuantizeConfig(use_per_tensor_scale=True)
        linear = NVFP4FakeQuantizedLinear.from_linear(
            linear, activation_config, weight_config
        )

        # simulate 1 step of training
        optimizer = torch.optim.SGD(linear.parameters())
        loss_fn = torch.nn.CrossEntropyLoss()
        target = torch.randn(1, 512).float().cuda()
        x = torch.randn(1, 128, dtype=activation_dtype).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = linear(x)
            self.assertEqual(linear.weight.dtype, weight_dtype)
            self.assertEqual(x.dtype, activation_dtype)
            self.assertEqual(out.dtype, activation_dtype)
        loss = loss_fn(out, target)
        loss.backward()
        self.assertEqual(linear.weight.grad.dtype, weight_dtype)
        optimizer.step()
        optimizer.zero_grad()

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @unittest.skipIf(not _is_mslk_available(), "Requires mslk >= 1.0.0")
    @unittest.skipIf(is_fbcode(), "triton compilation error")
    def test_mslk_fp8_primitives(self):
        """
        Compare numerics between:
            (1) mslk.quantize.triton.fp8_quantize.quantize_fp8_row
            (2) Our reference QAT version in `Float8FakeQuantizer`
        """
        from mslk.quantize.triton.fp8_quantize import quantize_fp8_row

        from torchao.quantization.quant_primitives import (
            _choose_scale_float8,
            _quantize_affine_float8,
        )

        x1 = torch.randn([128, 256], dtype=torch.bfloat16).cuda()
        x2 = copy.deepcopy(x1)

        # (1) Just call `quantize_fp8_row`
        (q1, scale1) = quantize_fp8_row(x1)

        # (2) Our reference implementation for QAT without the dequantize
        scale2 = _choose_scale_float8(
            x2,
            (1, x2.shape[-1]),
            torch.float8_e4m3fn,
            hp_value_lb=1e-12,
        )
        q2 = _quantize_affine_float8(x2, scale2, torch.float8_e4m3fn)
        sqnr = compute_error(q1.to(torch.float32), q2.to(torch.float32))
        scale_sqnr = compute_error(
            scale1.to(torch.float32).flatten(),
            scale2.to(torch.float32).flatten(),
        )
        self.assertGreater(sqnr, 40)
        self.assertGreater(scale_sqnr, 50)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @unittest.skipIf(not _is_mslk_available(), "Requires mslk >= 1.0.0")
    @unittest.skipIf(is_fbcode(), "triton compilation error")
    def test_mslk_fp8_int4_preshuffled_primitives(self):
        """
        Compare numerics between:
            (1) mslk.quantize.shuffle.quantize_int4_preshuffle
            (2) Our reference QAT version in `Int4WeightFakeQuantizer`
        """
        from mslk.quantize.shuffle import (
            int4_row_quantize,
            pack_int4,
            quantize_int4_preshuffle,
        )
        from mslk.quantize.triton.fp8_quantize import quantize_fp8_row

        from torchao.quantization.quant_primitives import (
            _choose_scale_float8,
            _quantize_affine_float8,
            _quantize_affine_no_dtype_cast,
        )

        group_size = 128
        x1 = torch.randn([128, 256], dtype=torch.bfloat16).cuda()
        x2 = copy.deepcopy(x1)
        x3 = copy.deepcopy(x1)

        # (1) Just call `quantize_int4_preshuffle`
        (q1, (scale1, _)) = quantize_int4_preshuffle(x1, group_size, dtype="fp8")

        # (2) Call `quantize_int4_preshuffle` but skip packing and shuffling
        (q2, _) = quantize_fp8_row(x2)
        (q2, scale2) = int4_row_quantize(q2, group_size)

        # (3) Reference implementation for QAT without the dequantize
        fp8_scale = _choose_scale_float8(
            x3,
            (1, x3.shape[-1]),
            torch.float8_e4m3fn,
            hp_value_lb=1e-12,
        )
        x3_fp8 = _quantize_affine_float8(x3, fp8_scale, torch.float8_e4m3fn)
        x3_fp8 = x3_fp8.to(torch.float32)
        x3_fp8_grouped = x3_fp8.view(x3_fp8.shape[0], -1, group_size)
        max_abs = torch.amax(torch.abs(x3_fp8_grouped), dim=-1, keepdim=False)
        scale = torch.clamp(max_abs / 8, min=1e-6)
        zero_point = torch.zeros_like(scale)
        q3 = _quantize_affine_no_dtype_cast(
            x3_fp8,
            (1, group_size),
            scale,
            zero_point,
            quant_min=-8,
            quant_max=7,
        )
        scale3 = scale

        def shuffle_and_pack(t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            t = pack_int4(t.to(torch.int8))
            return torch.ops.mslk.preshuffle_i4(t, scale.to(torch.float8_e4m3fn))[0]

        # First, sanity check that shuffle_and_pack(q2) == q1
        torch.testing.assert_close(q1, shuffle_and_pack(q2, scale2), atol=0, rtol=0)

        # Now check q2 vs q3 with and without shuffle
        sqnr_q2_q3 = compute_error(q2.to(torch.float32), q3.to(torch.float32))
        sqnr_q2_q3_preshuffle = compute_error(
            shuffle_and_pack(q2, scale2).to(torch.float32),
            shuffle_and_pack(q3, scale3).to(torch.float32),
        )
        self.assertGreater(sqnr_q2_q3, 32)
        self.assertGreater(sqnr_q2_q3_preshuffle, 32)

        # Now check shuffle_and_pack(q3) vs q1
        sqnr_q1_q3_preshuffle = compute_error(
            q1.to(torch.float32),
            shuffle_and_pack(q3, scale3).to(torch.float32),
        )
        self.assertGreater(sqnr_q1_q3_preshuffle, 32)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @unittest.skipIf(not _is_mslk_available(), "Requires mslk >= 1.0.0")
    @unittest.skipIf(is_fbcode(), "triton compilation error")
    def test_mslk_int4_weight_only_primitives(self):
        """
        Compare numerics between:
            (1) mslk.quantize.shuffle.int4_row_quantize_zp
            (2) Our reference QAT version in `Int4WeightFakeQuantizer`
        """
        from mslk.quantize.shuffle import (
            int4_row_quantize_zp,
            pack_int4,
            quantize_int4_preshuffle,
        )

        group_size = 128
        x1 = torch.randn([128, 256], dtype=torch.bfloat16).cuda()
        x2 = copy.deepcopy(x1)
        x3 = copy.deepcopy(x1)

        # (1) Just call `quantize_int4_preshuffle` with dtype="bf16"
        (q1, (scale1, _)) = quantize_int4_preshuffle(x1, group_size, dtype="bf16")

        # (2) Call `int4_row_quantize_zp`, which should be the same as (1)
        # but without the packing and shuffling
        (q2, scale2, _) = int4_row_quantize_zp(x2, group_size)

        # (3) Reference implementation for QAT without the dequantize
        eps = 1e-6
        qmin, qmax = 0, 15
        mslk_symmetric_qmax = 8
        w_grouped = x3.to(torch.float32).view(x3.shape[0], -1, group_size)
        max_val = torch.amax(w_grouped, dim=-1, keepdim=True)
        min_val = torch.amin(w_grouped, dim=-1, keepdim=True)
        scale3 = torch.clamp(max_val - min_val, min=eps) / qmax
        q3 = (w_grouped.sub(min_val).div(scale3)).round().clamp_(qmin, qmax)
        q3 = q3 - mslk_symmetric_qmax
        q3 = q3.view(x3.shape)

        def shuffle_and_pack(t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            t = pack_int4(t.to(torch.int8))
            return torch.ops.mslk.preshuffle_i4(t, scale.to(torch.bfloat16))[0]

        # First, sanity check that shuffle_and_pack(q2) == q1
        torch.testing.assert_close(q1, shuffle_and_pack(q2, scale2), atol=0, rtol=0)

        # Now check q2 vs q3 with and without shuffle
        torch.testing.assert_close(q2.to(torch.float32), q3, atol=0, rtol=0)
        torch.testing.assert_close(
            shuffle_and_pack(q2, scale2).to(torch.float32),
            shuffle_and_pack(q3, scale3).to(torch.float32),
            atol=0,
            rtol=0,
        )

        # Now check shuffle_and_pack(q3) vs q1
        torch.testing.assert_close(
            q1.to(torch.float32),
            shuffle_and_pack(q3, scale3).to(torch.float32),
            atol=0,
            rtol=0,
        )

    @parametrize(
        "base_config_cls",
        [
            IntxWeightOnlyConfig,
            Int8DynamicActivationIntxWeightConfig,
        ],
    )
    def test_range_learning_convert_pass_qparams(
        self, base_config_cls: Type[AOBaseConfig]
    ):
        """
        Verify that range learning QAT can pass qparams from the prepared
        model to the convert model.
        """
        group_size = 32
        config = IntxFakeQuantizeConfig(
            torch.int4,
            group_size=group_size,
            is_symmetric=True,
            is_dynamic=False,
            range_learning=True,
        )
        m = M()
        example_inputs = m.example_inputs()
        quantize_(m, QATConfig(weight_config=config, step="prepare"))
        initialize_fake_quantizers(m, example_inputs)

        # convert and verify scales are what we expect
        scale1 = m.linear1.weight_fake_quantizer.scale
        scale2 = m.linear2.weight_fake_quantizer.scale
        sub_scale = m.sub.linear.weight_fake_quantizer.scale
        base_config = base_config_cls(torch.int4, PerGroup(group_size))
        quantize_(m, QATConfig(base_config, step="convert"))
        torch.testing.assert_close(m.linear1.weight.scale, scale1)
        torch.testing.assert_close(m.linear2.weight.scale, scale2)
        torch.testing.assert_close(m.sub.linear.weight.scale, sub_scale)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("bias", [True, False])
    @parametrize(
        "input_shape,out_channels,groups",
        [
            ((64, 8, 8), 32, 1),
            ((2, 64, 8, 10), 64, 1),
            ((1, 64, 10, 6), 32, 2),
        ],
    )
    @parametrize(
        "dtype",
        [torch.float4_e2m1fn_x2, torch.float8_e4m3fn, torch.float8_e5m2],
    )
    def test_mx_fake_quantized_conv2d_forward(
        self, bias, input_shape, out_channels, groups, dtype
    ):
        """Test MX Conv2d forward with supported dtypes and input ranks."""
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        activation_config = MXFakeQuantizeConfig(dtype=dtype, block_size=32)
        weight_config = MXFakeQuantizeConfig(dtype=dtype, block_size=32)
        conv = torch.nn.Conv2d(
            64,
            out_channels,
            3,
            padding=1,
            groups=groups,
            bias=bias,
            device="cuda",
            dtype=torch.bfloat16,
        )
        fq_conv = MXFakeQuantizedConv2d.from_conv2d(
            conv,
            activation_config=activation_config,
            weight_config=weight_config,
        )
        x = torch.randn(*input_shape, device="cuda", dtype=torch.bfloat16)

        expected = conv(x)
        actual = fq_conv(x)

        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        sqnr = compute_error(expected, actual)
        if dtype == torch.float4_e2m1fn_x2:
            self.assertGreaterEqual(sqnr, 5.0)
        else:
            self.assertGreaterEqual(sqnr, 10.0)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("memory_format", [torch.contiguous_format, torch.channels_last])
    def test_mx_fake_quantized_conv2d_preserves_memory_format(self, memory_format):
        """Test that MX Conv2d fake quantization preserves memory format."""
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        config = MXFakeQuantizeConfig(block_size=32)
        conv = torch.nn.Conv2d(
            64,
            32,
            3,
            device="cuda",
            dtype=torch.bfloat16,
        ).to(memory_format=memory_format)
        fq_conv = MXFakeQuantizedConv2d.from_conv2d(
            conv,
            activation_config=config,
            weight_config=config,
        )
        x = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.bfloat16).contiguous(
            memory_format=memory_format
        )

        quantized_input = fq_conv._fake_quantize_input_channel_blocks(x, config)
        quantized_weight = fq_conv._fake_quantize_input_channel_blocks(
            fq_conv.weight, config
        )

        self.assertTrue(quantized_input.is_contiguous(memory_format=memory_format))
        self.assertTrue(quantized_weight.is_contiguous(memory_format=memory_format))

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("bias", [True, False])
    def test_mx_fake_quantized_conv2d_backward(self, bias):
        """Test MX Conv2d backward against the analytic STE result."""
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        config = MXFakeQuantizeConfig(block_size=32)
        conv = torch.nn.Conv2d(
            64,
            32,
            3,
            padding=1,
            bias=bias,
            device="cuda",
            dtype=torch.bfloat16,
        )
        fq_conv = MXFakeQuantizedConv2d.from_conv2d(conv, config, config)
        x = torch.randn(
            2, 64, 8, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        grad_output = torch.randn(2, 32, 8, 8, device="cuda", dtype=torch.bfloat16)

        quantized_input = fq_conv._fake_quantize_input_channel_blocks(
            x, config
        ).requires_grad_()
        quantized_weight = fq_conv._fake_quantize_input_channel_blocks(
            fq_conv.weight, config
        ).requires_grad_()
        reference_bias = (
            fq_conv.bias.detach().clone().requires_grad_()
            if fq_conv.bias is not None
            else None
        )
        F.conv2d(
            quantized_input,
            quantized_weight,
            reference_bias,
            stride=fq_conv.stride,
            padding=fq_conv.padding,
            dilation=fq_conv.dilation,
            groups=fq_conv.groups,
        ).backward(grad_output)
        fq_conv(x).backward(grad_output)

        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(fq_conv.weight.grad)
        torch.testing.assert_close(x.grad, quantized_input.grad)
        torch.testing.assert_close(fq_conv.weight.grad, quantized_weight.grad)
        if bias:
            self.assertIsNotNone(fq_conv.bias.grad)
            self.assertIsNotNone(reference_bias)
            torch.testing.assert_close(fq_conv.bias.grad, reference_bias.grad)

    def test_mx_fake_quantized_conv2d_quantizes_input_channel_axis(self):
        from torchao.prototype.mx_formats.mx_tensor import MXTensor
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        config = MXFakeQuantizeConfig(block_size=4)
        fq_conv = MXFakeQuantizedConv2d.from_conv2d(
            torch.nn.Conv2d(4, 4, 1),
            activation_config=config,
            weight_config=config,
        )
        tensor = (
            torch.arange(1, 17, dtype=torch.float32)
            .reshape(1, 4, 2, 2)
            .requires_grad_()
        )
        expected = torch.empty_like(tensor)
        for batch in range(tensor.shape[0]):
            for height in range(tensor.shape[2]):
                for width in range(tensor.shape[3]):
                    channel_block = tensor.detach()[
                        batch, :, height, width
                    ].contiguous()
                    expected[batch, :, height, width] = MXTensor.to_mx(
                        channel_block,
                        elem_dtype=config.dtype,
                        block_size=config.block_size,
                        scaling_mode=config.scaling_mode,
                        kernel_preference=config.kernel_preference,
                    ).dequantize()

        actual = fq_conv._fake_quantize_input_channel_blocks(tensor, config)

        torch.testing.assert_close(actual, expected)
        self.assertFalse(actual.requires_grad)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_mx_conv2d_training_simulation(self):
        """Simulate a short training loop with MX Conv2d QAT."""
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        config = MXFakeQuantizeConfig(block_size=32)
        model = torch.nn.Sequential(
            torch.nn.Conv2d(32, 16, 3, bias=True, device="cuda", dtype=torch.bfloat16)
        )
        mx_model = torch.nn.Sequential(
            MXFakeQuantizedConv2d.from_conv2d(model[0], config, config)
        )
        optimizer = torch.optim.SGD(mx_model.parameters(), lr=0.01)
        initial_weight = mx_model[0].weight.detach().clone()

        for _ in range(5):
            x = torch.randn(2, 32, 8, 8, device="cuda", dtype=torch.bfloat16)
            target = torch.randn(2, 16, 6, 6, device="cuda", dtype=torch.bfloat16)
            optimizer.zero_grad()
            output = mx_model(x)
            torch.nn.functional.mse_loss(output, target).backward()
            optimizer.step()

        self.assertFalse(torch.allclose(mx_model[0].weight, initial_weight))

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_mx_fake_quantized_conv2d_to_conv2d(self):
        """Test converting MXFakeQuantizedConv2d back to nn.Conv2d."""
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        config = MXFakeQuantizeConfig(block_size=32)
        original_conv = torch.nn.Conv2d(
            64,
            32,
            (3, 5),
            stride=(1, 2),
            padding=(1, 2),
            dilation=(1, 2),
            groups=2,
            bias=True,
            padding_mode="reflect",
            device="cuda",
            dtype=torch.bfloat16,
        )
        fq_conv = MXFakeQuantizedConv2d.from_conv2d(
            original_conv,
            activation_config=config,
            weight_config=config,
        )

        converted_conv = fq_conv.to_conv2d()

        self.assertIsInstance(converted_conv, torch.nn.Conv2d)
        self.assertEqual(converted_conv.in_channels, original_conv.in_channels)
        self.assertEqual(converted_conv.out_channels, original_conv.out_channels)
        self.assertEqual(converted_conv.kernel_size, original_conv.kernel_size)
        self.assertEqual(converted_conv.stride, original_conv.stride)
        self.assertEqual(converted_conv.padding, original_conv.padding)
        self.assertEqual(converted_conv.dilation, original_conv.dilation)
        self.assertEqual(converted_conv.groups, original_conv.groups)
        self.assertEqual(converted_conv.padding_mode, original_conv.padding_mode)
        self.assertIs(converted_conv.weight, fq_conv.weight)
        self.assertIs(converted_conv.bias, fq_conv.bias)

    def test_mx_conv2d_config_error_handling(self):
        """Test required MX Conv2d fake-quantize configs."""
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        with self.assertRaisesRegex(ValueError, "Must specify `weight_config`"):
            MXFakeQuantizedConv2d(
                32,
                32,
                3,
                activation_config=MXFakeQuantizeConfig(),
                weight_config=None,
            )

        with self.assertRaisesRegex(ValueError, "Weight only MX QAT not supported yet"):
            MXFakeQuantizedConv2d(
                32,
                32,
                3,
                activation_config=None,
                weight_config=MXFakeQuantizeConfig(),
            )

        with self.assertRaisesRegex(
            ValueError,
            "Input channels per group must be divisible by the activation block size",
        ):
            MXFakeQuantizedConv2d.from_conv2d(
                torch.nn.Conv2d(48, 6, 3),
                activation_config=MXFakeQuantizeConfig(),
                weight_config=MXFakeQuantizeConfig(),
            )

        with self.assertRaisesRegex(
            ValueError,
            "Input channels per group must be divisible by the activation block size",
        ):
            MXFakeQuantizedConv2d.from_conv2d(
                torch.nn.Conv2d(64, 64, 3, groups=2),
                activation_config=MXFakeQuantizeConfig(block_size=64),
                weight_config=MXFakeQuantizeConfig(),
            )

        with self.assertRaisesRegex(
            ValueError, "Input channels per group must be divisible"
        ):
            MXFakeQuantizedConv2d.from_conv2d(
                torch.nn.Conv2d(64, 64, 3, groups=2),
                activation_config=MXFakeQuantizeConfig(),
                weight_config=MXFakeQuantizeConfig(block_size=64),
            )

        with self.assertRaisesRegex(
            ValueError,
            "only supports torch.float32 and torch.bfloat16 weights",
        ):
            quantize_(
                torch.nn.Conv2d(32, 32, 3, dtype=torch.float16),
                QATConfig(
                    activation_config=MXFakeQuantizeConfig(),
                    weight_config=MXFakeQuantizeConfig(),
                    step="prepare",
                ),
                lambda module, _: isinstance(module, torch.nn.Conv2d),
            )

        with self.assertRaisesRegex(ValueError, "explicit fake-quantize configs"):
            quantize_(
                torch.nn.Conv2d(32, 32, 3),
                QATConfig(MXDynamicActivationMXWeightConfig(), step="prepare"),
                lambda module, _: isinstance(module, torch.nn.Conv2d),
            )

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_quantize_api_mx_conv2d(self):
        """Test the explicit-config MX Conv2d prepare and convert workflow."""
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
        from torchao.prototype.mx_formats.config import ScaleCalculationMode
        from torchao.prototype.qat import (
            MXFakeQuantizeConfig,
            MXFakeQuantizedConv2d,
        )

        model = torch.nn.Sequential(
            torch.nn.Conv2d(
                64,
                32,
                3,
                padding=1,
                device="cuda",
                dtype=torch.bfloat16,
            )
        )
        reference = copy.deepcopy(model)
        original_weight = model[0].weight
        activation_config = MXFakeQuantizeConfig(
            dtype=torch.float8_e4m3fn,
            block_size=16,
            scaling_mode=ScaleCalculationMode.FLOOR,
        )
        weight_config = MXFakeQuantizeConfig(
            dtype=torch.float8_e5m2,
            block_size=32,
            scaling_mode=ScaleCalculationMode.CEIL,
        )
        conv_filter = lambda module, _: isinstance(module, torch.nn.Conv2d)
        x = torch.randn(2, 64, 8, 8, device="cuda", dtype=torch.bfloat16)

        quantize_(
            model,
            QATConfig(
                activation_config=activation_config,
                weight_config=weight_config,
                step="prepare",
            ),
            conv_filter,
        )

        self.assertIsInstance(model[0], MXFakeQuantizedConv2d)
        prepared_sqnr = compute_error(reference(x), model(x))
        self.assertGreaterEqual(prepared_sqnr, 10.0)
        with self.assertRaisesRegex(ValueError, "does not accept a base config"):
            quantize_(
                copy.deepcopy(model),
                QATConfig(MXDynamicActivationMXWeightConfig(), step="convert"),
                conv_filter,
            )

        quantize_(model, QATConfig(step="convert"), conv_filter)

        self.assertIs(type(model[0]), torch.nn.Conv2d)
        self.assertIs(model[0].weight, original_weight)
        torch.testing.assert_close(model(x), reference(x))

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_mx_fake_quantize_config(self):
        """Test MXFakeQuantizeConfig dataclass with various element dtypes."""
        from torchao.prototype.mx_formats.config import ScaleCalculationMode
        from torchao.prototype.qat import MXFakeQuantizeConfig
        from torchao.quantization.quantize_.common.kernel_preference import (
            KernelPreference,
        )

        # Test default config (MXFP4)
        config = MXFakeQuantizeConfig()
        self.assertEqual(config.block_size, 32)
        self.assertEqual(config.scaling_mode, ScaleCalculationMode.RCEIL)
        self.assertEqual(config.kernel_preference, KernelPreference.EMULATED)
        self.assertEqual(config.dtype, torch.float4_e2m1fn_x2)

        # Test MXFP8 config (e4m3)
        config_fp8_e4m3 = MXFakeQuantizeConfig(
            dtype=torch.float8_e4m3fn,
            block_size=32,
            scaling_mode=ScaleCalculationMode.RCEIL,
            kernel_preference=KernelPreference.EMULATED,
        )
        self.assertEqual(config_fp8_e4m3.block_size, 32)
        self.assertEqual(config_fp8_e4m3.scaling_mode, ScaleCalculationMode.RCEIL)
        self.assertEqual(config_fp8_e4m3.dtype, torch.float8_e4m3fn)

        # Test MXFP8 config (e5m2)
        config_fp8_e5m2 = MXFakeQuantizeConfig(
            dtype=torch.float8_e5m2,
            block_size=32,
        )
        self.assertEqual(config_fp8_e5m2.dtype, torch.float8_e5m2)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("bias", [True, False])
    @parametrize("input_shape", [(128, 256), (1, 128, 256), (2, 4, 128, 256)])
    @parametrize(
        "dtype",
        [torch.float4_e2m1fn_x2, torch.float8_e4m3fn, torch.float8_e5m2],
    )
    def test_mx_fake_quantized_linear_forward(self, bias, input_shape, dtype):
        """Test MXFakeQuantizedLinear forward pass with various dtypes and input ranks."""
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        K, N = 256, 128

        activation_config = MXFakeQuantizeConfig(
            dtype=dtype,
            block_size=32,
        )
        weight_config = MXFakeQuantizeConfig(
            dtype=dtype,
            block_size=32,
        )

        linear = torch.nn.Linear(K, N, bias=bias, device="cuda", dtype=torch.bfloat16)
        mx_linear = MXFakeQuantizedLinear.from_linear(
            linear,
            activation_config=activation_config,
            weight_config=weight_config,
        )

        x = torch.randn(*input_shape, device="cuda", dtype=torch.bfloat16)
        y_ref = linear(x)
        y_mx = mx_linear(x)

        self.assertEqual(y_mx.shape, y_ref.shape)
        self.assertEqual(y_mx.dtype, y_ref.dtype)

        # Check SQNR - MXFP4 has lower precision so use lower threshold
        # MXFP8 has higher precision
        sqnr = compute_error(y_ref, y_mx)
        if dtype == torch.float4_e2m1fn_x2:
            self.assertGreaterEqual(sqnr, 5.0)
        else:
            self.assertGreaterEqual(sqnr, 10.0)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("bias", [True, False])
    def test_mx_fake_quantized_linear_backward(self, bias):
        """Test MXFakeQuantizedLinear backward pass."""
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        M, K, N = 128, 256, 128

        activation_config = MXFakeQuantizeConfig(block_size=32)
        weight_config = MXFakeQuantizeConfig(block_size=32)

        linear = torch.nn.Linear(K, N, bias=bias, device="cuda", dtype=torch.bfloat16)
        linear_ref = copy.deepcopy(linear)
        mx_linear = MXFakeQuantizedLinear.from_linear(
            linear,
            activation_config=activation_config,
            weight_config=weight_config,
        )

        x_ref = torch.randn(
            M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        x = x_ref.clone().detach().requires_grad_(True)
        grad_output = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)

        # Forward and backward for reference
        y_ref = linear_ref(x_ref)
        y_ref.backward(grad_output)

        # Forward and backward for MX
        y_mx = mx_linear(x)
        y_mx.backward(grad_output)

        # Check that gradients are computed
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(mx_linear.weight.grad)
        if bias:
            self.assertIsNotNone(mx_linear.bias.grad)

        # Check gradient shapes
        self.assertEqual(x.grad.shape, x_ref.grad.shape)
        self.assertEqual(mx_linear.weight.grad.shape, linear_ref.weight.grad.shape)
        if bias:
            self.assertEqual(mx_linear.bias.grad.shape, linear_ref.bias.grad.shape)
            torch.testing.assert_close(mx_linear.bias.grad, linear_ref.bias.grad)

        # Check gradient SQNR (expect lower due to quantization)
        x_grad_sqnr = compute_error(x_ref.grad, x.grad)
        w_grad_sqnr = compute_error(linear_ref.weight.grad, mx_linear.weight.grad)

        # Lower threshold for gradients due to quantization effects
        self.assertGreaterEqual(x_grad_sqnr, 3.0)
        self.assertGreaterEqual(w_grad_sqnr, 3.0)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_mx_fake_quantized_linear_to_linear(self):
        """Test converting MXFakeQuantizedLinear back to nn.Linear."""
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        K, N = 256, 128

        activation_config = MXFakeQuantizeConfig(block_size=32)
        weight_config = MXFakeQuantizeConfig(block_size=32)

        original_linear = torch.nn.Linear(
            K, N, bias=True, device="cuda", dtype=torch.bfloat16
        )
        mx_linear = MXFakeQuantizedLinear.from_linear(
            original_linear,
            activation_config=activation_config,
            weight_config=weight_config,
        )

        # Convert back to linear
        converted_linear = mx_linear.to_linear()

        self.assertIsInstance(converted_linear, torch.nn.Linear)
        self.assertEqual(converted_linear.in_features, K)
        self.assertEqual(converted_linear.out_features, N)
        self.assertIsNotNone(converted_linear.bias)

        # Weights should be the same
        torch.testing.assert_close(converted_linear.weight, mx_linear.weight)
        torch.testing.assert_close(converted_linear.bias, mx_linear.bias)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_mx_config_error_handling(self):
        """Test error handling for MX config."""
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        with self.assertRaisesRegex(ValueError, "Must specify `weight_config`"):
            MXFakeQuantizedLinear(
                256,
                128,
                bias=True,
                activation_config=MXFakeQuantizeConfig(),
                weight_config=None,
            )

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("bias", [True, False])
    @parametrize("input_shape", [(128, 256), (2, 64, 256)])
    @parametrize(
        "dtype",
        [torch.float4_e2m1fn_x2, torch.float8_e4m3fn],
    )
    def test_mx_weight_only_linear(self, bias, input_shape, dtype):
        """Weight-only MX QAT: activation_config=None keeps the activations
        in high precision; forward is a high precision matmul over the
        weight fake quantized to the MX grid (covers W4A16 and W8A16
        shapes), and backward keeps the STE semantics of the dual-sided
        path."""
        from torchao.prototype.mx_formats.mx_tensor import MXTensor
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        K, N = 256, 128
        weight_config = MXFakeQuantizeConfig(
            dtype=dtype,
            block_size=32,
        )

        linear = torch.nn.Linear(K, N, bias=bias, device="cuda", dtype=torch.bfloat16)
        mx_linear = MXFakeQuantizedLinear.from_linear(
            linear,
            activation_config=None,
            weight_config=weight_config,
        )
        self.assertIsNone(mx_linear.activation_config)

        # forward: the implementation runs the same ops on the same inputs
        # as the reference below, so the outputs are bitwise identical
        x = torch.randn(
            *input_shape, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        y = mx_linear(x)

        # reference: weight on the same MX grid then dequantized, activations
        # untouched, high precision 2-d matmul (same ops as the implementation)
        w_ref = MXTensor.to_mx(
            linear.weight,
            weight_config.dtype,
            block_size=weight_config.block_size,
            scaling_mode=weight_config.scaling_mode,
            kernel_preference=weight_config.kernel_preference,
        ).dequantize(torch.bfloat16)
        x_2d = x.view(-1, x.shape[-1])
        if bias:
            y_ref = torch.addmm(linear.bias, x_2d, w_ref.t()).view(*y.shape)
        else:
            y_ref = torch.mm(x_2d, w_ref.t()).view(*y.shape)

        self.assertEqual(y.shape, y_ref.shape)
        self.assertEqual(y.dtype, y_ref.dtype)
        torch.testing.assert_close(y, y_ref, rtol=0, atol=0)

        # backward: STE semantics - grad_weight flows through the high
        # precision input unchanged, grad_input is computed with the fake
        # quantized weight
        grad_output = torch.randn(*y.shape, device="cuda", dtype=torch.bfloat16)
        y.backward(grad_output)

        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(mx_linear.weight.grad)
        if bias:
            self.assertIsNotNone(mx_linear.bias.grad)

        grad_output_2d = grad_output.view(-1, grad_output.shape[-1])
        grad_input_ref = torch.mm(grad_output_2d, w_ref).view(*x.shape)
        grad_weight_ref = torch.mm(grad_output_2d.t(), x.detach().view(-1, K))
        torch.testing.assert_close(x.grad, grad_input_ref, rtol=0, atol=0)
        torch.testing.assert_close(
            mx_linear.weight.grad, grad_weight_ref, rtol=0, atol=0
        )
        if bias:
            torch.testing.assert_close(
                mx_linear.bias.grad, grad_output_2d.sum(0), rtol=0, atol=0
            )

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize("weight_only", [False, True])
    def test_mx_qat_end_to_end(self, weight_only):
        """MX QAT end to end: prepare swaps in MXFakeQuantizedLinear
        (weight-only when requested, dual-sided otherwise), a training step
        runs, convert swaps the module back to nn.Linear."""
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        M, K, N = 32, 256, 128
        model = torch.nn.Sequential(
            torch.nn.Linear(K, N, bias=True, device="cuda", dtype=torch.bfloat16),
        )

        activation_config = None if weight_only else MXFakeQuantizeConfig()
        quantize_(
            model,
            QATConfig(
                activation_config=activation_config,
                weight_config=MXFakeQuantizeConfig(),
                step="prepare",
            ),
        )
        self.assertIsInstance(model[0], MXFakeQuantizedLinear)
        if weight_only:
            self.assertIsNone(model[0].activation_config)

        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        model(x).sum().backward()
        self.assertIsNotNone(model[0].weight.grad)

        quantize_(model, QATConfig(step="convert"))
        self.assertIsInstance(model[0], torch.nn.Linear)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @parametrize(
        "shapes",
        [
            (128, 64, 256),
            (256, 128, 512),
            (128, 128, 128),
        ],
    )
    def test_mx_matmul_sqnr(self, shapes):
        """Test MX matrix multiplication SQNR."""
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        M, K, N = shapes

        activation_config = MXFakeQuantizeConfig(block_size=32)
        weight_config = MXFakeQuantizeConfig(block_size=32)

        linear = torch.nn.Linear(K, N, bias=False, device="cuda", dtype=torch.bfloat16)
        mx_linear = MXFakeQuantizedLinear.from_linear(
            linear,
            activation_config=activation_config,
            weight_config=weight_config,
        )

        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        y_ref = linear(x)
        y_mx = mx_linear(x)

        sqnr = compute_error(y_ref, y_mx)
        SQNR_THRESHOLD = 5.0  # Lower threshold for MX

        self.assertGreaterEqual(sqnr, SQNR_THRESHOLD)

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    def test_mx_training_simulation(self):
        """Simulate a simple training loop with MX QAT."""
        from torchao.prototype.qat import MXFakeQuantizeConfig, MXFakeQuantizedLinear

        M, K, N = 128, 256, 128
        num_steps = 5

        activation_config = MXFakeQuantizeConfig(block_size=32)
        weight_config = MXFakeQuantizeConfig(block_size=32)

        model = torch.nn.Sequential(
            torch.nn.Linear(K, N, bias=True, device="cuda", dtype=torch.bfloat16),
        )

        # Convert to MX QAT
        mx_model = torch.nn.Sequential(
            MXFakeQuantizedLinear.from_linear(
                model[0],
                activation_config=activation_config,
                weight_config=weight_config,
            ),
        )

        optimizer = torch.optim.SGD(mx_model.parameters(), lr=0.01)

        # Store initial weight for comparison (must be before training loop)
        initial_weight = mx_model[0].weight.clone()

        # Training loop
        for _ in range(num_steps):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            target = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)

            optimizer.zero_grad()
            output = mx_model(x)
            loss = torch.nn.functional.mse_loss(output, target)
            loss.backward()
            optimizer.step()

        # Check that weights have been updated
        self.assertFalse(torch.allclose(mx_model[0].weight, initial_weight))

    @unittest.skipIf(not _CUDA_IS_AVAILABLE, "skipping when cuda is not available")
    @unittest.skipIf(not is_sm_at_least_89(), "Need sm89+")
    @parametrize(
        "dtype",
        [torch.float4_e2m1fn_x2, torch.float8_e4m3fn],
    )
    def test_quantize_api_mx(self, dtype):
        """
        Test the following:
            quantize_(model, QATConfig(MXDynamicActivationMXWeightConfig(), step="prepare"))
            quantize_(model, QATConfig(MXDynamicActivationMXWeightConfig(), step="convert"))

        Compare QAT forward against PTQ forward to ensure they match.
        """
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig

        self._test_quantize_api_against_ptq(
            MXDynamicActivationMXWeightConfig(
                activation_dtype=dtype,
                weight_dtype=dtype,
            ),
            target_prepare_sqnr=float("inf"),
            target_convert_sqnr=float("inf"),
        )


instantiate_parametrized_tests(TestQAT)


if __name__ == "__main__":
    unittest.main()
