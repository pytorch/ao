# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# mypy: ignore-errors
# This test takes a long time to run
import unittest

import torch

from torchao.quantization.granularity import PerRow
from torchao.quantization.quant_primitives import (
    MappingType,
    ZeroPointDomain,
    _choose_qparams_affine_dont_preserve_zero,
    _choose_qparams_affine_tinygemm,
    _choose_qparams_and_quantize_scale_only_sinq,
    _choose_scale_float8,
    _ClampSTE,
    _fake_quantize_affine,
    _fake_quantize_affine_cachemask,
    _maybe_expand_scale_to_tensor_shape,
    _quantize_affine_float8,
    choose_qparams_affine,
    dequantize_affine,
    quantize_affine,
)

# TODO: remove test for utils?
from torchao.quantization.utils import (
    _quantize_activation_per_token_absmax,
    get_block_size,
    get_group_qparams_symmetric,
    groupwise_affine_dequantize_tensor_from_qparams,
    groupwise_affine_quantize_tensor_from_qparams,
)
from torchao.utils import (
    _is_device,
    get_current_accelerator_device,
    is_fbcode,
)

_SEED = 1234
torch.manual_seed(_SEED)


# Helper function to run a function twice
# and verify that the result is the same.
# Adds some verification to avoid side effects.
# NOTE:
# - Does not verify the args and kwargs are unchanged.
# - Assumes the output is a single Tensor
def check_idempotent(self, fn, *args, **kwargs):
    output0 = fn(*args, **kwargs)
    assert torch.is_tensor(output0)
    output1 = fn(*args, **kwargs)
    self.assertTrue(
        torch.equal(output0, output1), f"Expected given function {fn} to be idempotent."
    )
    return output1


# from https://github.com/pytorch/pytorch/blob/7563f61cc8a40a5ba21a498a2d98895b4eec3f39/test/test_scaled_matmul_cuda.py#L100
# with scale modified to be the inverse of the version in PT core
def _tensor_to_scale_block(
    x: torch.Tensor,
    float8_dtype: torch.dtype,
    block_outer: int,
    block_inner: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.unflatten(1, (-1, block_inner)).unflatten(0, (-1, block_outer))
    amax = x.abs().amax(dim=[1, 3], keepdim=True).float()
    scale = amax / torch.finfo(float8_dtype).max
    x = x.div(scale).to(float8_dtype)
    x = x.flatten(2, 3).flatten(0, 1)
    scale = scale.flatten(2, 3).flatten(0, 1)
    return x, scale


# Legacy tinygemm ops
def _get_groupwise_affine_qparams(
    w,
    n_bit=4,
    groupsize=128,
    dtype=torch.bfloat16,
    zero_point_domain=ZeroPointDomain.FLOAT,
    zero_point_dtype=torch.bfloat16,
):
    if groupsize > w.shape[-1]:
        groupsize = w.shape[-1]
    assert groupsize > 1
    assert w.shape[-1] % groupsize == 0
    assert w.dim() == 2

    to_quant = w.reshape(-1, groupsize)
    # assert torch.isnan(to_quant).sum() == 0

    max_val = to_quant.amax(dim=1, keepdim=True)
    min_val = to_quant.amin(dim=1, keepdim=True)
    max_int = 2**n_bit - 1
    quant_min = 0
    quant_max = max_int
    scales = (max_val - min_val).clamp(min=1e-6) / max_int
    if zero_point_domain == ZeroPointDomain.FLOAT:
        zeros = min_val + scales * (2 ** (n_bit - 1))
        zeros = zeros.to(dtype=zero_point_dtype).reshape(w.shape[0], -1)
    else:
        zeros = quant_min - torch.round(min_val / scales)
        zeros = torch.clamp(zeros, quant_min, quant_max)
        zeros = zeros.to(dtype=zero_point_dtype).reshape(w.shape[0], -1)
    scales = scales.to(dtype=dtype).reshape(w.shape[0], -1)
    return scales, zeros


def _groupwise_affine_quantize_tensor_from_qparams(
    w, scales, zeros, n_bit=4, groupsize=128, zero_point_domain=ZeroPointDomain.FLOAT
):
    assert groupsize > 1
    assert n_bit == 4
    # needed for GPTQ single column quantize
    if groupsize > w.shape[-1] and scales.shape[-1] == 1:
        groupsize = w.shape[-1]

    assert w.shape[-1] % groupsize == 0
    assert w.dim() == 2

    to_quant = w.reshape(-1, groupsize)
    # assert torch.isnan(to_quant).sum() == 0

    scales = scales.reshape(-1, 1)
    zeros = zeros.reshape(-1, 1)
    max_int = 2**n_bit - 1
    min_int = 0
    if zero_point_domain == ZeroPointDomain.FLOAT:
        min_val = zeros - scales * (2 ** (n_bit - 1))
        w_int4x8 = (
            to_quant.sub(min_val)
            .div(scales)
            .round()
            .clamp_(min_int, max_int)
            .to(torch.int32)
            .reshape_as(w)
        )
    else:
        w_int4x8 = (
            to_quant.div(scales)
            .round()
            .add(zeros)
            .clamp_(min_int, max_int)
            .to(torch.int32)
            .reshape_as(w)
        )

    if (not (_is_device("cpu", w.device))) and (not (_is_device("xpu", w.device))):
        w_int4x8 = (w_int4x8[::, ::2] << 4 | w_int4x8[::, 1::2]).to(torch.uint8)
    if _is_device("xpu", w.device):
        w_int4x8 = (w_int4x8[::, 1::2] << 4 | w_int4x8[::, ::2]).to(torch.uint8)

    return w_int4x8


def _groupwise_affine_dequantize_tensor_from_qparams(
    w_int4x8,
    scales,
    zeros,
    n_bit=4,
    groupsize=128,
    zero_point_domain=ZeroPointDomain.FLOAT,
):
    assert groupsize > 1
    # needed for GPTQ single column dequantize
    if groupsize > w_int4x8.shape[-1] and scales.shape[-1] == 1:
        groupsize = w_int4x8.shape[-1]
    assert w_int4x8.shape[-1] % groupsize == 0
    assert w_int4x8.dim() == 2

    w_int4x8_grouped = w_int4x8.reshape(-1, groupsize)
    scales = scales.reshape(-1, 1)
    zeros = zeros.reshape(-1, 1)

    if zero_point_domain == ZeroPointDomain.FLOAT:
        w_dq = (
            w_int4x8_grouped.sub(2 ** (n_bit - 1))
            .mul(scales)
            .add(zeros)
            .reshape_as(w_int4x8)
        )
    else:
        w_dq = w_int4x8_grouped.sub(zeros).mul(scales).reshape_as(w_int4x8)
    return w_dq


class TestQuantPrimitives(unittest.TestCase):
    SEED = 123

    def test_get_group_qparams_symmetric(self):
        """
        Test that `get_group_qparams_symmetric` produces the exact same scales as
        `PerChannelMinMaxObserver._calculate_qparams`.
        """
        n_bit = 4
        qmin = -(2 ** (n_bit - 1))
        qmax = 2 ** (n_bit - 1) - 1
        groupsize = 256
        torch.manual_seed(self.SEED)
        weight = torch.randn(100, 256).to(torch.float16)

        # calculate observer scales
        obs = torch.ao.quantization.PerChannelMinMaxObserver(
            ch_axis=0,
            qscheme=torch.per_channel_symmetric,
            quant_min=qmin,
            quant_max=qmax,
            # This is needed to ensure `min_val` and `max_val` are fp16,
            # otherwise they default to fp32 and the qparams will be slightly off
            factory_kwargs={"dtype": torch.float16},
        )
        obs(weight)
        (scale_obs, _) = obs.calculate_qparams()
        scale_obs = scale_obs.reshape(weight.shape[0], -1)

        # assert that scales are identical
        (scale_ao, _) = get_group_qparams_symmetric(
            weight, n_bit, groupsize, precision=torch.float16
        )
        torch.testing.assert_close(scale_obs, scale_ao, rtol=0, atol=0)

    def test_choose_qparams_group_sym(self):
        """Note: groupwise asymmetric quant is using a different way of computing zero_points, so
        we don't include it here. We may just replace it with per block quant
        """
        input = torch.randn(10, 10)
        mapping_type = MappingType.SYMMETRIC
        dtype = torch.int8
        block_size = (1, 2)
        eps = torch.finfo(torch.float32).eps
        precision = torch.float32
        scale, zero_point = choose_qparams_affine(
            input,
            mapping_type,
            block_size,
            dtype,
            eps=eps,
            scale_dtype=precision,
            zero_point_dtype=precision,
        )

        scale_ref, zp_ref = get_group_qparams_symmetric(
            input, n_bit=8, groupsize=2, precision=precision, mapping_type=mapping_type
        )

        self.assertTrue(torch.equal(scale, scale_ref))
        self.assertTrue(torch.equal(zero_point, zp_ref))

    def test_choose_qparams_group_sym_no_clipping_err(self):
        """
        Test the added MappingType.SYMMETRIC_NO_CLIPPING_ERR
        """
        input = torch.randn(10, 10)
        mapping_type = MappingType.SYMMETRIC_NO_CLIPPING_ERR
        dtype = torch.int8
        block_size = (1, 2)
        eps = torch.finfo(torch.float32).eps
        precision = torch.float32
        scale, zero_point = choose_qparams_affine(
            input,
            mapping_type,
            block_size,
            dtype,
            eps=eps,
            scale_dtype=precision,
            zero_point_dtype=precision,
        )

        scale_ref, zp_ref = get_group_qparams_symmetric(
            input, n_bit=8, groupsize=2, precision=precision, mapping_type=mapping_type
        )

        self.assertTrue(torch.equal(scale, scale_ref))
        self.assertTrue(torch.equal(zero_point, zp_ref))

    @unittest.skipIf(is_fbcode(), "broken in fbcode")
    def test_choose_qparams_token_asym(self):
        input = torch.randn(10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (1, 10)
        scale, zero_point = choose_qparams_affine(
            input,
            mapping_type,
            block_size,
            dtype,
            eps=torch.finfo(torch.float32).eps,
            scale_dtype=torch.float64,
            zero_point_dtype=torch.int64,
        )
        scale_ref, zp_ref = (
            torch.ops.quantized_decomposed.choose_qparams_per_token_asymmetric(
                input, dtype
            )
        )
        scale_ref = scale_ref.squeeze()
        zp_ref = zp_ref.squeeze()

        torch.testing.assert_close(scale, scale_ref, atol=10e-3, rtol=10e-3)
        self.assertTrue(torch.equal(zero_point, zp_ref))

    @unittest.skipIf(is_fbcode(), "broken in fbcode")
    def test_choose_qparams_tensor_asym(self):
        input = torch.randn(10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (10, 10)
        eps = torch.finfo(torch.float32).eps
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype, eps=eps
        )

        quant_min = -128
        quant_max = 127
        scale_ref, zp_ref = torch.ops.quantized_decomposed.choose_qparams(
            input, quant_min, quant_max, eps, dtype
        )
        scale_ref = scale_ref.squeeze()
        zp_ref = zp_ref.squeeze()

        self.assertTrue(torch.equal(scale, scale_ref))
        self.assertTrue(torch.equal(zero_point, zp_ref))

    @unittest.skipIf(is_fbcode(), "broken in fbcode")
    def test_choose_qparams_tensor_sym(self):
        input = torch.randn(10, 10)
        mapping_type = MappingType.SYMMETRIC
        dtype = torch.int8
        block_size = (10, 10)
        eps = torch.finfo(torch.float32).eps
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype, eps=eps
        )

        quant_min = -128
        quant_max = 127
        scale_ref, zp_ref = torch.ops.quantized_decomposed.choose_qparams_symmetric(
            input, quant_min, quant_max, eps, dtype
        )
        scale_ref = scale_ref.squeeze()
        zp_ref = zp_ref.squeeze()

        self.assertTrue(torch.equal(scale, scale_ref))
        self.assertTrue(torch.equal(zero_point, zp_ref))

    def test_quantize_activation_per_token_abs_max(self):
        input = torch.randn(10, 10)
        quantized_ref, scale_ref = _quantize_activation_per_token_absmax(input)

        mapping_type = MappingType.SYMMETRIC
        block_size = list(input.shape)
        for i in range(len(block_size) - 1):
            block_size[i] = 1
        dtype = torch.int8
        eps = 1e-5
        quant_min = -127
        quant_max = 127
        scale, zero_point = choose_qparams_affine(
            input,
            mapping_type,
            block_size,
            dtype,
            quant_min,
            quant_max,
            eps=eps,
            scale_dtype=torch.float,
        )

        quantized = quantize_affine(
            input, block_size, scale, zero_point, dtype, quant_min, quant_max
        )

        self.assertTrue(torch.equal(quantized, quantized_ref))
        self.assertTrue(torch.equal(scale, scale_ref))

    def test_quantize_activation_per_token_abs_max_zero_input(self):
        input = torch.zeros(10, 10)
        # make sure it still works
        quantized_ref, scale_ref = _quantize_activation_per_token_absmax(input)

    def test_quantize_activation_per_token_abs_max_dtype(self):
        input = torch.zeros(10, 10, dtype=torch.bfloat16)
        quantized_ref, scale_ref = _quantize_activation_per_token_absmax(input)
        self.assertTrue(scale_ref.dtype, torch.bfloat16)

        input = torch.zeros(10, 10, dtype=torch.float32)
        quantized_ref, scale_ref = _quantize_activation_per_token_absmax(input)
        self.assertTrue(scale_ref.dtype, torch.float32)

        input = torch.zeros(10, 10, dtype=torch.float16)
        quantized_ref, scale_ref = _quantize_activation_per_token_absmax(input)
        self.assertTrue(scale_ref.dtype, torch.float32)

    @unittest.skipIf(is_fbcode(), "broken in fbcode")
    def test_quantize_dequantize_group_sym(self):
        input = torch.randn(10, 10)
        mapping_type = MappingType.SYMMETRIC
        dtype = torch.int8
        block_size = (1, 2)
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype, eps=torch.finfo(torch.float32).eps
        )

        quantized = quantize_affine(input, block_size, scale, zero_point, dtype)
        dequantized = check_idempotent(
            self,
            dequantize_affine,
            quantized,
            block_size,
            scale,
            zero_point,
            dtype,
            output_dtype=torch.float32,
        )

        group_size = 2
        quant_min = -128
        quant_max = 127
        quantized_ref = torch.ops.quantized_decomposed.quantize_per_channel_group(
            input, scale, zero_point, quant_min, quant_max, torch.int8, group_size
        )
        dequantized_ref = torch.ops.quantized_decomposed.dequantize_per_channel_group(
            quantized_ref,
            scale,
            zero_point,
            quant_min,
            quant_max,
            torch.int8,
            group_size,
            output_dtype=torch.float32,
        )

        self.assertTrue(torch.equal(quantized, quantized_ref))
        self.assertTrue(torch.equal(dequantized, dequantized_ref))

    @unittest.skipIf(is_fbcode(), "broken in fbcode")
    def test_quantize_dequantize_channel_asym(self):
        input = torch.randn(10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (10, 1)
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype, eps=torch.finfo(torch.float32).eps
        )
        output_dtype = torch.float32
        quantized = quantize_affine(input, block_size, scale, zero_point, dtype)
        dequantized = check_idempotent(
            self,
            dequantize_affine,
            quantized,
            block_size,
            scale,
            zero_point,
            dtype,
            output_dtype=output_dtype,
        )

        axis = 1
        quant_min = -128
        quant_max = 127
        quantized_ref = torch.ops.quantized_decomposed.quantize_per_channel(
            input, scale, zero_point, axis, quant_min, quant_max, torch.int8
        )
        dequantized_ref = torch.ops.quantized_decomposed.dequantize_per_channel(
            quantized_ref,
            scale,
            zero_point,
            axis,
            quant_min,
            quant_max,
            torch.int8,
            out_dtype=output_dtype,
        )
        self.assertTrue(torch.equal(quantized, quantized_ref))
        self.assertTrue(torch.equal(dequantized, dequantized_ref))

    @unittest.skipIf(is_fbcode(), "broken in fbcode")
    def test_quantize_dequantize_tensor_asym(self):
        input = torch.randn(10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (10, 10)
        output_dtype = torch.float32
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype, eps=torch.finfo(torch.float32).eps
        )
        quantized = quantize_affine(input, block_size, scale, zero_point, dtype)
        dequantized = check_idempotent(
            self,
            dequantize_affine,
            quantized,
            block_size,
            scale,
            zero_point,
            dtype,
            output_dtype=output_dtype,
        )

        quant_min = -128
        quant_max = 127
        quantized_ref = torch.ops.quantized_decomposed.quantize_per_tensor(
            input, scale, zero_point, quant_min, quant_max, torch.int8
        )
        dequantized_ref = torch.ops.quantized_decomposed.dequantize_per_tensor(
            quantized_ref,
            scale,
            zero_point,
            quant_min,
            quant_max,
            torch.int8,
            out_dtype=output_dtype,
        )
        self.assertTrue(torch.equal(quantized, quantized_ref))
        self.assertTrue(torch.equal(dequantized, dequantized_ref))

    def test_quantize_affine_zero_point_none(self):
        # zero_point=None means a zero point of 0, as in dequantize_affine
        input = torch.randn(4, 8)
        block_size = (1, 8)
        scale = input.abs().amax(dim=-1) / 127
        zero_point = torch.zeros_like(scale, dtype=torch.int32)
        quantized = quantize_affine(input, block_size, scale, None, torch.int8)
        quantized_ref = quantize_affine(
            input, block_size, scale, zero_point, torch.int8
        )
        self.assertTrue(torch.equal(quantized, quantized_ref))
        dequantized = dequantize_affine(quantized, block_size, scale, None, torch.int8)
        dequantized_ref = dequantize_affine(
            quantized_ref, block_size, scale, zero_point, torch.int8
        )
        self.assertTrue(torch.equal(dequantized, dequantized_ref))

    def test_quantize_dequantize_tensor_asym_uint16(self):
        input = torch.randn(10, 10)
        block_size = (10, 10)
        scale, zero_point = choose_qparams_affine(
            input,
            MappingType.ASYMMETRIC,
            block_size,
            torch.uint16,
            eps=torch.finfo(torch.float32).eps,
        )
        quantized = quantize_affine(input, block_size, scale, zero_point, torch.uint16)
        dequantized = dequantize_affine(
            quantized, block_size, scale, zero_point, torch.uint16
        )

        quantized_ref = torch.ops.quantized_decomposed.quantize_per_tensor(
            input, scale, zero_point, 0, 2**16 - 1, torch.uint16
        )
        dequantized_ref = torch.ops.quantized_decomposed.dequantize_per_tensor(
            quantized_ref, scale, zero_point, 0, 2**16 - 1, torch.uint16
        )
        self.assertEqual(quantized.dtype, torch.uint16)
        self.assertTrue(
            torch.equal(quantized.to(torch.int32), quantized_ref.to(torch.int32))
        )
        self.assertTrue(torch.equal(dequantized, dequantized_ref))

    @unittest.skipIf(is_fbcode(), "broken in fbcode")
    def test_quantize_dequantize_channel_asym_4d(self):
        input = torch.randn(3, 3, 10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (3, 3, 1, 10)
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype, eps=torch.finfo(torch.float32).eps
        )
        quantized = quantize_affine(input, block_size, scale, zero_point, dtype)
        dequantized = check_idempotent(
            self,
            dequantize_affine,
            quantized,
            block_size,
            scale,
            zero_point,
            dtype,
            output_dtype=torch.float32,
        )

        axis = 2
        quant_min = -128
        quant_max = 127
        quantized_ref = torch.ops.quantized_decomposed.quantize_per_channel(
            input, scale, zero_point, axis, quant_min, quant_max, torch.int8
        )
        dequantized_ref = torch.ops.quantized_decomposed.dequantize_per_channel(
            quantized_ref,
            scale,
            zero_point,
            axis,
            quant_min,
            quant_max,
            torch.int8,
            out_dtype=torch.float32,
        )
        self.assertTrue(torch.equal(quantized, quantized_ref))
        self.assertTrue(torch.equal(dequantized, dequantized_ref))

    def test_quantize_dequantize_channel_asym_4d_multi_dim_reduction(self):
        input = torch.randn(3, 3, 10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (3, 3, 2, 2)
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype, eps=torch.finfo(torch.float32).eps
        )
        quantized = quantize_affine(input, block_size, scale, zero_point, dtype)
        dequantized = check_idempotent(
            self,
            dequantize_affine,
            quantized,
            block_size,
            scale,
            zero_point,
            dtype,
            output_dtype=torch.float32,
        )
        # we don't have corresponding ops in existing primitives, so just make sure it runs and it's close to float
        torch.testing.assert_close(dequantized, input, rtol=2, atol=0.02)

    def test_choose_qparams_tensor_asym_eps(self):
        input = torch.zeros(10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (10, 10)
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype
        )
        eps = torch.finfo(torch.float32).smallest_normal
        self.assertEqual(scale, eps)

    @unittest.skipIf(
        not torch.accelerator.is_available(), "skipping when gpu is not available"
    )
    def test_get_group_qparams_symmetric_memory(self):
        """Check the memory usage of the op"""
        device = get_current_accelerator_device()
        weight = torch.randn(1024, 1024).to(device=device)
        device_module = torch.get_device_module(device)
        original_mem_use = device_module.memory_allocated()
        n_bit = 4
        groupsize = 128
        (scale_ao, _) = get_group_qparams_symmetric(weight, n_bit, groupsize)
        after_choose_qparams_mem_use = device_module.memory_allocated()
        self.assertTrue(after_choose_qparams_mem_use < 1.2 * original_mem_use)

    def test_raises(self):
        """Make sure some errors are raised when user requested an unsupported type of quantization"""
        input = torch.randn(10, 10)
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (10, 10)
        scale, zero_point = choose_qparams_affine(
            input, mapping_type, block_size, dtype
        )

        # make sure we can't quantize int32 tensors:
        with self.assertRaisesRegex(AssertionError, "Unsupported input dtype:"):
            _ = quantize_affine(
                input.to(torch.int32), block_size, scale, zero_point, dtype
            )

        # block_size and scale/zero_point shape mismatch
        block_size = (1, 1)
        with self.assertRaisesRegex(RuntimeError, "is invalid for input of size 1"):
            _ = quantize_affine(input, block_size, scale, zero_point, dtype)

    def test_choose_qparams_affine_all_ones_block_size(self):
        """Regression test for https://github.com/pytorch/ao/issues/3458.

        A ``block_size`` of all 1s (e.g. ``PerGroup(1)``) means every element is
        its own block, so ``_get_reduction_params`` returns an empty
        ``reduction_dims``. ``torch.amin``/``amax`` treat an empty ``dim`` the
        same as ``dim=None`` -- reducing over *all* dims -- which collapses the
        per-element min/max to a single scalar shared by the whole tensor, so
        the returned scale/zero_point have one element instead of one per input
        element and quantizing then raises a shape-mismatch ``RuntimeError``.

        ``_choose_qparams_affine`` was fixed for this; the two specialized
        variants exercised here (used by the tinygemm / ``preserve_zero=False``
        paths) had the identical bug.
        """
        torch.manual_seed(0)
        input = torch.randn(3, 4)
        block_size = (1, 1)
        for fn in (
            _choose_qparams_affine_tinygemm,
            _choose_qparams_affine_dont_preserve_zero,
        ):
            scale, zero_point = fn(
                input,
                MappingType.ASYMMETRIC,
                block_size,
                torch.int32,
                quant_min=0,
                quant_max=15,
            )
            # one scale/zero_point per input element, not a single shared scalar
            self.assertEqual(scale.numel(), input.numel())
            self.assertEqual(zero_point.numel(), input.numel())

            # each element's qparams must equal computing that element on its
            # own as a 1x1 block -- a formula-independent oracle for what an
            # all-ones block_size means ("every element is its own block")
            scale = scale.reshape(input.shape)
            zero_point = zero_point.reshape(input.shape)
            for i in range(input.shape[0]):
                for j in range(input.shape[1]):
                    s_ij, z_ij = fn(
                        input[i : i + 1, j : j + 1],
                        MappingType.ASYMMETRIC,
                        block_size,
                        torch.int32,
                        quant_min=0,
                        quant_max=15,
                    )
                    self.assertTrue(torch.allclose(scale[i, j], s_ij.reshape(())))
                    self.assertTrue(
                        torch.allclose(
                            zero_point[i, j].float(), z_ij.reshape(()).float()
                        )
                    )

            # end to end: quantizing with these qparams must not raise the
            # shape-mismatch RuntimeError reported in the issue
            _ = quantize_affine(
                input,
                block_size,
                scale.reshape(-1),
                zero_point.reshape(-1),
                torch.int32,
                quant_min=0,
                quant_max=15,
            )

    def test_get_groupwise_affine_qparams(self):
        input = torch.randn(10, 256)
        n_bit = 4

        zero_point_domains = [ZeroPointDomain.FLOAT, ZeroPointDomain.INT]
        zero_point_dtypes = [torch.bfloat16, torch.int32]
        mapping_type = MappingType.ASYMMETRIC
        dtype = torch.int8
        block_size = (1, 128)
        quant_min = 0
        quant_max = 2**n_bit - 1
        eps = 1e-6
        scale_dtype = torch.bfloat16
        for zero_point_domain, zero_point_dtype in zip(
            zero_point_domains, zero_point_dtypes
        ):
            scale_ref, zero_point_ref = _get_groupwise_affine_qparams(
                input,
                n_bit=n_bit,
                groupsize=128,
                dtype=torch.bfloat16,
                zero_point_domain=zero_point_domain,
            )
            if zero_point_domain == ZeroPointDomain.FLOAT:
                scale, zero_point = _choose_qparams_affine_tinygemm(
                    input,
                    mapping_type,
                    block_size,
                    dtype,
                    quant_min,
                    quant_max,
                    eps,
                    scale_dtype=scale_dtype,
                    zero_point_dtype=zero_point_dtype,
                )
            else:
                scale, zero_point = choose_qparams_affine(
                    input,
                    mapping_type,
                    block_size,
                    dtype,
                    quant_min,
                    quant_max,
                    eps,
                    scale_dtype=scale_dtype,
                    zero_point_dtype=zero_point_dtype,
                )

            self.assertTrue(torch.equal(scale, scale_ref))
            self.assertTrue(torch.equal(zero_point, zero_point_ref))

    def test_groupwise_affine_quantize_tensor_from_qparams(self):
        input = torch.randn(10, 256)
        scales = torch.randn(10, 2)
        zeros = torch.randn(10, 2)
        n_bit = 4
        groupsize = 128

        for zero_point_domain in [ZeroPointDomain.FLOAT, ZeroPointDomain.INT]:
            w_int4x8 = groupwise_affine_quantize_tensor_from_qparams(
                input, scales, zeros, n_bit, groupsize, zero_point_domain
            )
            w_int4x8_ref = _groupwise_affine_quantize_tensor_from_qparams(
                input, scales, zeros, n_bit, groupsize, zero_point_domain
            )

            self.assertTrue(torch.equal(w_int4x8, w_int4x8_ref))

    def test_groupwise_affine_quantize_tensor_from_qparams_zero_point_none(self):
        # the local reference above only covers FLOAT and INT, so check
        # ZeroPointDomain.NONE against a plain scale only quantize and a round
        # trip through the dequantize helper. Both helpers need zeros=None here.
        input = torch.randn(10, 256).bfloat16()
        scales = torch.randn(10, 2).abs().clamp(min=1e-2).bfloat16()
        n_bit = 4
        groupsize = 128
        quant_max = 2**n_bit - 1

        w_int4x8 = groupwise_affine_quantize_tensor_from_qparams(
            input, scales, None, n_bit, groupsize, ZeroPointDomain.NONE
        )

        grouped = input.reshape(input.shape[0], -1, groupsize)
        grouped_scales = scales.reshape(scales.shape[0], -1, 1)
        int_ref = (
            torch.round(grouped * (1.0 / grouped_scales))
            .clamp(0, quant_max)
            .reshape_as(input)
            .to(torch.int32)
        )
        w_int4x8_ref = int_ref
        if (not (_is_device("cpu", input.device))) and (
            not (_is_device("xpu", input.device))
        ):
            w_int4x8_ref = (int_ref[::, ::2] << 4 | int_ref[::, 1::2]).to(torch.uint8)
        if _is_device("xpu", input.device):
            w_int4x8_ref = (int_ref[::, 1::2] << 4 | int_ref[::, ::2]).to(torch.uint8)

        self.assertTrue(torch.equal(w_int4x8, w_int4x8_ref))

        w_bf16 = groupwise_affine_dequantize_tensor_from_qparams(
            w_int4x8, scales, None, n_bit, groupsize, ZeroPointDomain.NONE
        )
        w_bf16_ref = (
            int_ref.reshape(input.shape[0], -1, groupsize).bfloat16() * grouped_scales
        ).reshape_as(input)

        self.assertTrue(torch.equal(w_bf16, w_bf16_ref))

    def test_groupwise_affine_dequantize_tensor_from_qparams(self):
        input = torch.randint(0, 15, (10, 256), dtype=torch.int32)
        scales = torch.randn(10, 2).bfloat16()
        zeros = torch.randn(10, 2).bfloat16()
        n_bit = 4
        groupsize = 128

        for zero_point_domain in [ZeroPointDomain.FLOAT, ZeroPointDomain.INT]:
            if zero_point_domain == ZeroPointDomain.INT:
                zeros = torch.randint(0, 15, (10, 2), dtype=torch.int32)
            input_tmp = input
            if (not (_is_device("cpu", input.device))) and (
                not (_is_device("xpu", input.device))
            ):
                input_tmp = (input[::, ::2] << 4 | input[::, 1::2]).to(torch.uint8)
            if _is_device("xpu", input.device):
                input_tmp = (input[::, 1::2] << 4 | input[::, ::2]).to(torch.uint8)
            w_bf16 = groupwise_affine_dequantize_tensor_from_qparams(
                input_tmp, scales, zeros, n_bit, groupsize, zero_point_domain
            )
            w_bf16_ref = _groupwise_affine_dequantize_tensor_from_qparams(
                input, scales, zeros, n_bit, groupsize, zero_point_domain
            )

        self.assertTrue(torch.equal(w_bf16, w_bf16_ref))

    def test_fake_quantize_affine(self):
        input = torch.randn(10, 10)

        mapping_type = MappingType.SYMMETRIC
        block_size = list(input.shape)
        for i in range(len(block_size) - 1):
            block_size[i] = 1
        dtype = torch.int8
        eps = 1e-5
        quant_min = -127
        quant_max = 127
        scale, zero_point = choose_qparams_affine(
            input,
            mapping_type,
            block_size,
            dtype,
            quant_min,
            quant_max,
            eps=eps,
            scale_dtype=torch.float,
        )

        quantized = quantize_affine(
            input, block_size, scale, zero_point, dtype, quant_min, quant_max
        )
        dequantized = dequantize_affine(
            quantized, block_size, scale, zero_point, dtype, quant_min, quant_max
        )
        fake_quantized = _fake_quantize_affine(
            input, block_size, scale, zero_point, dtype, quant_min, quant_max
        )
        torch.testing.assert_close(dequantized, fake_quantized)

    def test_fake_quantize_affine_cachemask(self):
        input = torch.randn(10, 10)

        mapping_type = MappingType.SYMMETRIC
        block_size = list(input.shape)
        for i in range(len(block_size) - 1):
            block_size[i] = 1
        dtype = torch.int8
        eps = 1e-5
        quant_min = -127
        quant_max = 127
        scale, zero_point = choose_qparams_affine(
            input,
            mapping_type,
            block_size,
            dtype,
            quant_min,
            quant_max,
            eps=eps,
            scale_dtype=torch.float,
        )

        quantized = quantize_affine(
            input, block_size, scale, zero_point, dtype, quant_min, quant_max
        )
        dequantized = dequantize_affine(
            quantized, block_size, scale, zero_point, dtype, quant_min, quant_max
        )
        (fake_quantized, mask) = _fake_quantize_affine_cachemask(
            input,
            block_size,
            scale,
            zero_point,
            dtype,
            quant_min,
            quant_max,
        )
        expected_mask = torch.full(input.shape, True)
        torch.testing.assert_close(dequantized, fake_quantized)
        torch.testing.assert_close(expected_mask, mask)

    def test_clamp_ste(self):
        # Fake quantization clamps rounded values against integer bounds, so
        # every saturated element sits exactly on quant_min/quant_max. The STE
        # must keep passing the gradient through there.
        lo, hi = -8.0, 7.0
        values = [-9.0, -8.0, 0.0, 7.0, 8.0]

        x = torch.tensor(values)
        torch.testing.assert_close(_ClampSTE.apply(x, lo, hi), torch.clamp(x, lo, hi))

        x = torch.tensor(values, requires_grad=True)
        _ClampSTE.apply(x, lo, hi).sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))

    def test_clamp_ste_nonfinite(self):
        # Backward selects with `torch.where`, so an out-of-range position is
        # replaced by exactly 0 even when the incoming gradient is NaN/Inf
        # there. A multiplicative mask would leak NaN (0 * nan == nan). This
        # matches aten::clamp, which selects with `where` as well.
        lo, hi = -8.0, 7.0
        x = torch.tensor([-9.0, -8.0, 0.0, 7.0, 8.0], requires_grad=True)
        gy = torch.tensor([float("nan"), 1.0, 1.0, 1.0, float("inf")])
        _ClampSTE.apply(x, lo, hi).backward(gy)
        torch.testing.assert_close(x.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))

        # A NaN input compares false against both bounds, so it gets no
        # gradient -- also matching aten::clamp.
        x = torch.tensor([float("nan"), 0.0], requires_grad=True)
        _ClampSTE.apply(x, lo, hi).sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([0.0, 1.0]))

    def test_maybe_expand_scale_to_tensor_shape(self):
        # rowwise quantization: if all dimensions match except for the last one,
        # and the last dimension is 1, then just return the scale as is
        scale = torch.randn([3, 2, 1])
        target_shape = torch.Size([3, 2, 8])
        new_scale = _maybe_expand_scale_to_tensor_shape(scale, target_shape)
        self.assertIs(scale, new_scale)
        # other broadcastable shapes
        scale1 = torch.randn([3, 1, 1])
        scale2 = torch.randn([1, 2, 1])
        scale3 = torch.randn([1, 1, 8])
        scale4 = torch.randn([1, 1, 1])
        new_scale1 = _maybe_expand_scale_to_tensor_shape(scale1, target_shape)
        new_scale2 = _maybe_expand_scale_to_tensor_shape(scale2, target_shape)
        new_scale3 = _maybe_expand_scale_to_tensor_shape(scale3, target_shape)
        new_scale4 = _maybe_expand_scale_to_tensor_shape(scale4, target_shape)
        self.assertIs(scale1, new_scale1)
        self.assertIs(scale2, new_scale2)
        self.assertIs(scale3, new_scale3)
        self.assertIs(scale4, new_scale4)
        # blockwise quantization: scales are repeated to fit target_shape
        scale5 = torch.randn([3, 2, 2])
        new_scale5 = _maybe_expand_scale_to_tensor_shape(scale5, target_shape)
        self.assertEqual(new_scale5.shape, torch.Size([3, 2, 8]))
        self.assertEqual(new_scale5.unique(dim=-1).shape, torch.Size([3, 2, 2]))

    def test_choose_qparams_and_quantize_scale_only_sinq(self):
        """Test SINQ quantization produces valid outputs and accuracy."""
        torch.manual_seed(self.SEED)
        input = torch.randn(128, 256, dtype=torch.float32)
        group_size = 64
        qmin = -(2 ** (4 - 1))
        qmax = 2 ** (4 - 1) - 1

        # Run SINQ
        qdata, scale_row, scale_col = _choose_qparams_and_quantize_scale_only_sinq(
            input,
            group_size=group_size,
            qmin=qmin,
            qmax=qmax,
            niter=20,
        )

        # Check quantized weight is producible
        self.assertEqual(qdata.dtype, torch.int8)
        self.assertEqual(qdata.shape, input.shape)
        self.assertTrue((qdata >= qmin).all() and (qdata <= qmax).all())

        # Check scale factors are producible
        num_groups = input.shape[1] // group_size
        self.assertEqual(scale_row.shape, (input.shape[0], num_groups))
        self.assertEqual(scale_col.shape, (input.shape[1],))
        self.assertTrue((scale_row > 0).all() and (scale_col > 0).all())

        # Check weight transform with 2-scale factor is applicable
        qdata_fp32 = qdata.to(torch.float32)
        qdata_reshaped = qdata_fp32.reshape(-1, group_size)
        scale_row_expanded = scale_row.reshape(-1, 1)
        scale_col_reshaped = scale_col.reshape(num_groups, group_size)
        scale_col_expanded = scale_col_reshaped.repeat(input.shape[0], 1)
        reconstructed = (
            qdata_reshaped * scale_row_expanded * scale_col_expanded
        ).reshape(input.shape)
        self.assertFalse(torch.isnan(reconstructed).any())

    def test_float8_blockwise_scaling(self):
        M, K = 512, 1024
        hp_tensor = torch.randn(M, K, dtype=torch.float)
        # make the scales from some of the blocks obviously different
        hp_tensor[0:128, 0:128] *= 3.0
        hp_tensor[0:128, 128:256] *= 7.0
        hp_tensor[128:256, 0:128] *= 2.0
        hp_tensor[128:256, 128:256] *= 100.0

        block_size = (128, 128)

        scale = _choose_scale_float8(
            hp_tensor,
            float8_dtype=torch.float8_e4m3fn,
            block_size=block_size,
            hp_value_lb=None,
            hp_value_ub=None,
        )
        data = _quantize_affine_float8(hp_tensor, scale, torch.float8_e4m3fn)

        ref_data, ref_scale = _tensor_to_scale_block(
            hp_tensor, torch.float8_e4m3fn, 128, 128
        )

        torch.testing.assert_close(scale, ref_scale, atol=0, rtol=0)
        torch.testing.assert_close(data.float(), ref_data.float(), atol=0, rtol=0)

    def test_float8_rowwise_scaling_3d_weight_axis_1(self):
        """
        Test scaling a weight with shape (B, K, N) and row-major memory layout
        across the K dimension.
        """

        B, K, N = 8, 16, 32
        hp_tensor = torch.randn(B, K, N, dtype=torch.float)

        granularity = PerRow(1)
        block_size = get_block_size(hp_tensor.shape, granularity)
        scale = _choose_scale_float8(
            hp_tensor,
            float8_dtype=torch.float8_e4m3fn,
            block_size=block_size,
            hp_value_lb=None,
            hp_value_ub=None,
        )
        data = _quantize_affine_float8(hp_tensor, scale, torch.float8_e4m3fn)

        assert scale.shape == (B, 1, N)
        assert data.shape == (B, K, N)


if __name__ == "__main__":
    unittest.main()
