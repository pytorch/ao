# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# mypy: ignore-errors

import unittest

import torch
import torch.nn as nn
from torch.testing._internal.common_utils import TestCase

from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    Float8Tensor,
    Float8WeightOnlyConfig,
    Int8Tensor,
    dequantize_weight_,
    quantize_,
)
from torchao.quantization.granularity import PerRow, PerTensor
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
from torchao.utils import is_sm_at_least_89


class TestDequantizeWeightFloat8(TestCase):
    """Tests for ``dequantize_weight_`` on Float8Tensor wrapped weights."""

    def _make_wrapped_module(
        self, granularity, requires_grad=False, shape=(32, 16), seed=0
    ):
        in_features, out_features = shape
        torch.manual_seed(seed)
        m = nn.Linear(in_features, out_features, dtype=torch.bfloat16)
        original_weight = m.weight.data.clone()
        wrapped = Float8Tensor.from_hp(original_weight, granularity=granularity)
        m.weight = torch.nn.Parameter(wrapped, requires_grad=requires_grad)
        return m, original_weight

    def test_revert_restores_plain_tensor_per_row(self):
        m, _ = self._make_wrapped_module(PerRow())
        self.assertIsInstance(m.weight, Float8Tensor)
        dequantize_weight_(m)
        self.assertNotIsInstance(m.weight, Float8Tensor)
        self.assertIsInstance(m.weight, torch.nn.Parameter)
        self.assertEqual(m.weight.dtype, torch.bfloat16)

    def test_revert_restores_plain_tensor_per_tensor(self):
        m, _ = self._make_wrapped_module(PerTensor())
        self.assertIsInstance(m.weight, Float8Tensor)
        dequantize_weight_(m)
        self.assertNotIsInstance(m.weight, Float8Tensor)
        self.assertEqual(m.weight.dtype, torch.bfloat16)

    def test_revert_round_trip_numerical_equality_per_row(self):
        # Bitwise fixed point, by guarantee: the scale derives deterministically
        # from the amax, the amax element quantizes to the fp8 max so dequantize
        # recovers the exact amax (same scale), and other elements only take a
        # single bf16 rounding (<= 2^-8 relative) vs the e4m3 rounding bucket
        # (half ulp 2^-4), so every fp8 value is reproduced exactly.
        for seed, shape in [(1, (32, 16)), (2, (64, 32)), (3, (96, 24))]:
            with self.subTest(seed=seed, shape=shape):
                in_features, out_features = shape
                torch.manual_seed(seed)
                x = torch.randn(4, in_features, dtype=torch.bfloat16)
                m, _ = self._make_wrapped_module(PerRow(), shape=shape, seed=seed)
                out_first = torch.nn.functional.linear(x, m.weight)
                qdata_first, scale_first = (
                    m.weight.qdata.clone(),
                    m.weight.scale.clone(),
                )

                dequantize_weight_(m)
                self.assertNotIsInstance(m.weight, Float8Tensor)
                requantized = Float8Tensor.from_hp(m.weight.data, granularity=PerRow())
                m.weight = torch.nn.Parameter(requantized, requires_grad=False)
                out_second = torch.nn.functional.linear(x, m.weight)

                self.assertTrue(torch.equal(m.weight.qdata, qdata_first))
                self.assertTrue(torch.equal(m.weight.scale, scale_first))
                self.assertTrue(torch.equal(out_first, out_second))

    def test_revert_fwd_bwd_matches_plain_eager_reference(self):
        # fwd/bwd must bitwise-match a plain eager module built from the same
        # dequantized weights
        torch.manual_seed(2)
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        m, _ = self._make_wrapped_module(PerRow(), requires_grad=True)
        self.assertTrue(m.weight.requires_grad)
        dequantize_weight_(m)
        self.assertNotIsInstance(m.weight, Float8Tensor)
        self.assertTrue(m.weight.requires_grad)

        reference = nn.Linear(32, 16, dtype=torch.bfloat16)
        reference.weight = torch.nn.Parameter(m.weight.data.clone(), requires_grad=True)
        reference.bias = torch.nn.Parameter(m.bias.data.clone(), requires_grad=True)

        x_m = x.clone().requires_grad_(True)
        x_ref = x.clone().requires_grad_(True)
        out_m = m(x_m)
        out_ref = reference(x_ref)
        self.assertTrue(torch.equal(out_m, out_ref))

        out_m.sum().backward()
        out_ref.sum().backward()
        self.assertTrue(torch.equal(x_m.grad, x_ref.grad))
        self.assertTrue(torch.equal(m.weight.grad, reference.weight.grad))

    def test_revert_preserves_state_dict_keys_and_grad_flag(self):
        torch.manual_seed(3)
        m, _ = self._make_wrapped_module(PerRow(), requires_grad=True)
        keys_before = list(m.state_dict())
        dequantize_weight_(m)
        self.assertEqual(list(m.state_dict()), keys_before)
        self.assertTrue(m.weight.requires_grad)

        m2, _ = self._make_wrapped_module(PerRow(), requires_grad=False)
        dequantize_weight_(m2)
        self.assertFalse(m2.weight.requires_grad)

    def test_revert_is_idempotent_no_op_on_plain_weight(self):
        m, _ = self._make_wrapped_module(PerRow())
        dequantize_weight_(m)
        weight_after_first = m.weight
        dequantize_weight_(m)  # second call: weight is already plain -> no-op
        self.assertIs(m.weight, weight_after_first)

        plain_module = nn.Linear(8, 8, dtype=torch.bfloat16)
        weight_before = plain_module.weight
        dequantize_weight_(plain_module)
        self.assertIs(plain_module.weight, weight_before)

    def test_revert_non_default_parameter_name(self):
        torch.manual_seed(6)
        m = nn.Linear(32, 16, dtype=torch.bfloat16)
        wrapped = Float8Tensor.from_hp(m.weight.data.clone(), granularity=PerRow())
        m.gamma = torch.nn.Parameter(wrapped, requires_grad=False)
        weight_before = m.weight

        dequantize_weight_(m, "gamma")
        self.assertNotIsInstance(m.gamma, Float8Tensor)
        self.assertIsInstance(m.gamma, torch.nn.Parameter)
        self.assertEqual(m.gamma.dtype, torch.bfloat16)
        self.assertIs(m.weight, weight_before)

    def test_revert_output_dtype_float32(self):
        torch.manual_seed(7)
        m, _ = self._make_wrapped_module(PerRow())
        expected = m.weight.dequantize(torch.float32)

        dequantize_weight_(m, output_dtype=torch.float32)
        self.assertEqual(m.weight.dtype, torch.float32)
        self.assertEqual(m.weight, expected)


class TestDequantizeWeightMX(TestCase):
    def _make_wrapped_module(self, requires_grad=False, shape=(32, 16), seed=0):
        in_features, out_features = shape
        torch.manual_seed(seed)
        m = nn.Linear(in_features, out_features, dtype=torch.bfloat16)
        original_weight = m.weight.data.clone()
        wrapped = MXTensor.to_mx(
            original_weight,
            torch.float8_e4m3fn,
            32,
            kernel_preference=KernelPreference.EMULATED,
        )
        m.weight = torch.nn.Parameter(wrapped, requires_grad=requires_grad)
        return m, original_weight

    def test_revert_restores_plain_tensor(self):
        m, _ = self._make_wrapped_module()
        self.assertIsInstance(m.weight, MXTensor)
        dequantize_weight_(m)
        self.assertNotIsInstance(m.weight, MXTensor)
        self.assertIsInstance(m.weight, torch.nn.Parameter)
        self.assertEqual(m.weight.dtype, torch.bfloat16)

    def test_revert_round_trip_numerical_equality(self):
        # Bitwise fixed point: E8M0 scales are powers of two, so dequantize
        # (fp8 value * 2^e) is exact in bf16, and the rceil exponent derivation
        # and quantization are deterministic on those exact values.
        # (MX weight-only linear is not yet supported upstream: no forward here.)
        for seed, shape in [(1, (32, 16)), (2, (64, 32)), (3, (96, 24))]:
            with self.subTest(seed=seed, shape=shape):
                m, _ = self._make_wrapped_module(shape=shape, seed=seed)
                qdata_first, scale_first = (
                    m.weight.qdata.clone(),
                    m.weight.scale.clone(),
                )

                dequantize_weight_(m)
                self.assertNotIsInstance(m.weight, MXTensor)
                requantized = MXTensor.to_mx(
                    m.weight.data,
                    torch.float8_e4m3fn,
                    32,
                    kernel_preference=KernelPreference.EMULATED,
                )
                m.weight = torch.nn.Parameter(requantized, requires_grad=False)

                self.assertTrue(torch.equal(m.weight.qdata, qdata_first))
                self.assertTrue(torch.equal(m.weight.scale, scale_first))

    def test_revert_fwd_matches_plain_eager_reference(self):
        torch.manual_seed(2)
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        m, _ = self._make_wrapped_module(requires_grad=True)
        dequantize_weight_(m)
        self.assertNotIsInstance(m.weight, MXTensor)

        reference = nn.Linear(32, 16, dtype=torch.bfloat16)
        reference.weight = torch.nn.Parameter(m.weight.data.clone(), requires_grad=True)
        reference.bias = torch.nn.Parameter(m.bias.data.clone(), requires_grad=True)
        x_m = x.clone().requires_grad_(True)
        x_ref = x.clone().requires_grad_(True)
        out_m = m(x_m)
        out_ref = reference(x_ref)
        self.assertTrue(torch.equal(out_m, out_ref))

        out_m.sum().backward()
        out_ref.sum().backward()
        self.assertTrue(torch.equal(x_m.grad, x_ref.grad))
        self.assertTrue(torch.equal(m.weight.grad, reference.weight.grad))


class TestDequantizeWeightUnsupported(TestCase):
    def test_revert_raises_for_unsupported_subclass(self):
        torch.manual_seed(9)
        m = nn.Linear(32, 16, dtype=torch.bfloat16)
        wrapped = Int8Tensor.from_hp(m.weight.data.clone(), granularity=PerRow())
        m.weight = torch.nn.Parameter(wrapped, requires_grad=False)

        with self.assertRaises(NotImplementedError):
            dequantize_weight_(m)
        # the failed revert leaves the weight untouched
        self.assertIsInstance(m.weight, Int8Tensor)


class TestDequantizeWeightConfigEndToEnd(TestCase):
    def test_float8_weight_only_config_round_trip(self):
        torch.manual_seed(4)
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        m = nn.Linear(32, 16, dtype=torch.bfloat16)
        quantize_(m, Float8WeightOnlyConfig())
        self.assertIsInstance(m.weight, Float8Tensor)
        out_first = m(x).clone()

        dequantize_weight_(m)
        self.assertNotIsInstance(m.weight, Float8Tensor)
        quantize_(m, Float8WeightOnlyConfig())
        self.assertIsInstance(m.weight, Float8Tensor)
        self.assertTrue(torch.equal(m(x), out_first))

    def test_revert_restores_stock_module_repr(self):
        # quantize_ patches extra_repr on the instance; the revert must drop the
        # patch so repr returns to the stock nn.Linear one and does not stack
        m = nn.Linear(32, 16, dtype=torch.bfloat16)
        quantize_(m, Float8WeightOnlyConfig())
        self.assertEqual(repr(m).count("weight="), 1)

        dequantize_weight_(m)
        self.assertEqual(repr(m), repr(nn.Linear(32, 16, dtype=torch.bfloat16)))

        quantize_(m, Float8WeightOnlyConfig())
        self.assertEqual(repr(m).count("weight="), 1)

    @unittest.skipIf(not torch.accelerator.is_available(), "Need GPU available")
    @unittest.skipIf(not is_sm_at_least_89(), "Need SM 8.9+")
    def test_float8_dynamic_activation_config_round_trip(self):
        torch.manual_seed(8)
        device = "cuda"
        x = torch.randn(4, 32, dtype=torch.bfloat16, device=device)
        m = nn.Linear(32, 16, dtype=torch.bfloat16, device=device)
        quantize_(m, Float8DynamicActivationFloat8WeightConfig())
        self.assertIsInstance(m.weight, Float8Tensor)
        out_first = m(x).clone()

        dequantize_weight_(m)
        self.assertNotIsInstance(m.weight, Float8Tensor)
        quantize_(m, Float8DynamicActivationFloat8WeightConfig())
        self.assertIsInstance(m.weight, Float8Tensor)
        self.assertTrue(torch.equal(m(x), out_first))


if __name__ == "__main__":
    unittest.main()
