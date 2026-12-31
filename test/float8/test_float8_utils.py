# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
import unittest

import pytest
import torch

from torchao.float8.float8_utils import (
    EPS,
    FP8_TYPES,
    _round_scale_down_to_power_of_2,
    amax_to_scale,
)
from torchao.testing.utils import skip_if_rocm


# source for notable single-precision cases:
# https://en.wikipedia.org/wiki/Single-precision_floating-point_format
@unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
@pytest.mark.parametrize(
    "test_case",
    [
        # ("test_case_name", input, expected result)
        ("one", 1.0, 1.0),
        ("inf", float("inf"), float("inf")),
        ("nan", float("nan"), float("nan")),
        ("smallest positive subnormal number", 2**-126 * 2**-23, 2**-126 * 2**-23),
        ("largest normal number", 2**127 * (2 - 2**-23), float("inf")),
        ("smallest positive normal number", 2**-126, 2**-126),
        ("largest number less than one", 1.0 - 2**-24, 0.5),
        ("smallest number larger than one", 1.0 + 2**-23, 1.0),
        # TODO(danielvegamyhre): debug why creating a tensor with largest
        # subnormal value in CI env for pytorch 2.5.1 truncates the value to 0.
        # ("largest subnormal number", [2**-126 * (1 - 2**-23), 1.1754943508222875e-38]),
    ],
)
@skip_if_rocm("ROCm enablement in progress")
def test_round_scale_down_to_power_of_2_valid_inputs(
    test_case: dict,
):
    test_case_name, input, expected_result = test_case
    input_tensor, expected_tensor = (
        torch.tensor(input, dtype=torch.float32).cuda(),
        torch.tensor(expected_result, dtype=torch.float32).cuda(),
    )
    result = _round_scale_down_to_power_of_2(input_tensor)

    assert torch.equal(result, expected_tensor) or (
        result.isnan() and expected_tensor.isnan()
    ), (
        f"test: {test_case_name}, input: {input_tensor}, expected {expected_tensor}, but got {result}"
    )


@pytest.mark.parametrize(
    "invalid_dtype",
    [
        torch.bfloat16,
        torch.float16,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int32,
        torch.uint32,
        torch.int64,
    ],
)
def test_non_float32_input(invalid_dtype: torch.dtype):
    non_float32_tensor = torch.tensor([3.0], dtype=invalid_dtype)
    with pytest.raises(AssertionError, match="scale must be float32 tensor"):
        _round_scale_down_to_power_of_2(non_float32_tensor)


def _amax_sweep(device, num_random: int, exhaustive_mantissas: bool):
    """float32 amax values: random bit patterns over a wide exponent range,
    every mantissa in [1, 2) if requested, and special values."""
    g = torch.Generator(device=device).manual_seed(0)
    mantissa_bits = torch.randint(
        0, 1 << 23, (num_random,), device=device, generator=g, dtype=torch.int32
    )
    exponent_bits = torch.randint(
        127 - 45, 127 + 45, (num_random,), device=device, generator=g, dtype=torch.int32
    )
    parts = [((exponent_bits << 23) | mantissa_bits).view(torch.float32)]
    if exhaustive_mantissas:
        all_mantissas = torch.arange(1 << 23, device=device, dtype=torch.int32)
        parts.append((all_mantissas | (127 << 23)).view(torch.float32))
    special = [0.0, 2**-149, EPS / 2, EPS, 1.0, 1.75, 448.0, 57344.0]
    special += [torch.finfo(torch.float32).max, float("inf"), float("nan")]
    parts.append(torch.tensor(special, device=device))
    return torch.cat(parts)


@pytest.mark.parametrize("float8_dtype", sorted(FP8_TYPES, key=str))
def test_amax_to_power_of_2_scale_is_exact(float8_dtype: torch.dtype):
    amax = _amax_sweep("cpu", 1 << 16, exhaustive_mantissas=False)
    scale = amax_to_scale(amax, float8_dtype, round_scales_to_power_of_2=True)
    assert scale.dtype == torch.float32

    finite = amax.isfinite()
    assert torch.equal(scale[amax.isinf()], torch.zeros_like(scale[amax.isinf()]))
    assert scale[amax.isnan()].isnan().all()

    # scale is the largest power of 2 with scale * amax <= max_fp8 (both
    # products are exact in float64)
    s = scale[finite].double()
    a = torch.clamp(amax[finite], min=EPS).double()
    fp8_max = torch.finfo(float8_dtype).max
    mantissa, _ = torch.frexp(s)
    assert (mantissa == 0.5).all()
    assert (s * a <= fp8_max).all()
    assert (2 * s * a > fp8_max).all()


@pytest.mark.parametrize("float8_dtype", sorted(FP8_TYPES, key=str))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_amax_to_power_of_2_scale_matches_float64_rounding(
    float8_dtype: torch.dtype, dtype: torch.dtype
):
    # bf16 and fp16 amax values are far from the float32 rounding boundaries
    # of max_fp8 / amax, so the exact scale equals the previous float64
    # division followed by _round_scale_down_to_power_of_2.
    amax = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(dtype).abs()
    amax = amax[amax.isfinite()]
    expected = _round_scale_down_to_power_of_2(
        amax_to_scale(amax, float8_dtype, round_scales_to_power_of_2=False)
    )
    actual = amax_to_scale(amax, float8_dtype, round_scales_to_power_of_2=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
@pytest.mark.parametrize("round_scales_to_power_of_2", [True, False])
def test_amax_to_scale_eager_compile_bitwise_parity(round_scales_to_power_of_2: bool):
    from torch._inductor.utils import run_and_get_code

    amax = _amax_sweep("cuda", 1 << 22, exhaustive_mantissas=True)
    float8_dtype = torch.float8_e4m3fn

    def fn(amax):
        return amax_to_scale(amax, float8_dtype, round_scales_to_power_of_2)

    eager = fn(amax)
    torch._dynamo.reset()
    compiled, code = run_and_get_code(torch.compile(fn), amax)
    # bitwise equal, except that NaN payloads may differ
    nan = eager.isnan()
    assert torch.equal(nan, compiled.isnan())
    eager_bits = eager[~nan].view(torch.int32)
    compiled_bits = compiled[~nan].view(torch.int32)
    assert torch.equal(eager_bits, compiled_bits), (
        f"{(eager_bits != compiled_bits).sum()} mismatches"
    )
    if round_scales_to_power_of_2:
        assert not any("tl.float64" in c for c in code)
