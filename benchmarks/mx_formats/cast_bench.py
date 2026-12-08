# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

from typing import Tuple

import fire
import torch
import triton
from triton.testing import do_bench

from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.prototype.mx_formats.kernels import (
    triton_mxfp4_dequant_dim0,
    triton_to_mxfp4_dim0,
    triton_to_mxfp8_dim0,
    triton_to_mxfp8_dim1,
)
from torchao.prototype.mx_formats.mx_tensor import to_dtype, to_mx
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

torch.manual_seed(0)

bytes_per_el_bf16 = 2
bytes_per_el_fp8 = 1


def scale_dim0_reference(x_hp, block_size) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x_hp.is_contiguous()
    x_hp_d0_block = x_hp.reshape(-1, block_size)
    x_hp_d0_block_abs = x_hp_d0_block.abs()
    amax_dim0 = torch.amax(x_hp_d0_block_abs, dim=1).unsqueeze(1)
    x_hp_d0_block_normalized = x_hp_d0_block / amax_dim0
    x_hp_d0_normalized = x_hp_d0_block_normalized.reshape(x_hp.shape)
    return x_hp_d0_normalized, amax_dim0


def scale_dim1_reference(x_hp, block_size) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x_hp.is_contiguous()
    x_hp_d1 = x_hp.t().contiguous()
    x_hp_d1_block = x_hp_d1.reshape(-1, block_size)
    x_hp_d1_block_abs = x_hp_d1_block.abs()
    amax_dim1 = torch.amax(x_hp_d1_block_abs, dim=1).unsqueeze(1)
    x_hp_d1_block_normalized = x_hp_d1_block / amax_dim1
    x_hp_d1_normalized = x_hp_d1_block_normalized.reshape(x_hp_d1.shape)
    return x_hp_d1_normalized, amax_dim1


def scale_dim0_dim1_reference(
    x_hp: torch.Tensor, block_size
) -> Tuple[torch.Tensor, torch.Tensor]:
    # normalize across dim0
    x_hp_d0_normalized, amax_dim0 = scale_dim0_reference(x_hp, block_size)
    # normalize across dim1
    x_hp_d1_normalized, amax_dim1 = scale_dim1_reference(x_hp, block_size)
    return x_hp_d0_normalized, x_hp_d1_normalized.t(), amax_dim0, amax_dim1


def to_mx_dim0_reference(
    x_hp,
    block_size,
    scaling_mode=ScaleCalculationMode.FLOOR,
    target_dtype=torch.float8_e4m3fn,
):
    scale_d0, data_d0 = to_mx(x_hp, target_dtype, block_size, scaling_mode=scaling_mode)
    return data_d0, scale_d0


def to_mx_dim1_reference(
    x_hp,
    block_size,
    scaling_mode=ScaleCalculationMode.FLOOR,
    target_dtype=torch.float8_e4m3fn,
):
    x_hp = x_hp.t().contiguous()
    scale_d1, data_d1 = to_mx(x_hp, target_dtype, block_size, scaling_mode=scaling_mode)
    return data_d1.t(), scale_d1


def to_nvfp4_reference(x_hp):
    nvfp4_tensor = NVFP4Tensor.to_nvfp4(x_hp, use_triton_kernel=False)
    return nvfp4_tensor.qdata, nvfp4_tensor.scale


def to_nvfp4_reference_triton_swizzle(x_hp):
    per_tensor_scale = torch.tensor(1.0, dtype=torch.float32, device=x_hp.device)
    nvfp4_tensor = NVFP4Tensor.to_nvfp4(
        x_hp,
        per_tensor_scale=per_tensor_scale,
        use_triton_kernel=True,
        is_swizzled_scales=True,
    )
    return nvfp4_tensor.qdata, nvfp4_tensor.scale


def benchmark_cuda_function_in_microseconds(f, *args):
    return do_bench(lambda: f(*args), return_mode="median") * 1e3


def run(
    M: int = 16384,
    K: int = 16384,
    BLOCK_SIZE: int = 32,
    mode: str = "dim0",
):
    print(f"M {M} K {K} BLOCK_SIZE {BLOCK_SIZE}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch version: {torch.__version__}")
    print(f"triton version: {triton.__version__}")
    print(f"mode: {mode}")
    assert mode in (
        "memcpy",
        "dim0",
        "dim1",
        "dim0_dim1",
        "dim0_mxfp8_floor",
        "dim0_mxfp4_floor",
        "dim0_mxfp4_rceil",
        "dim0_mxfp4_triton_floor",
        "dim0_mxfp4_triton_rceil",
        "dim0_mxfp4_dequant",
        "dim0_mxfp4_triton_dequant",
        "dim0_mxfp8_rceil",
        "dim0_mxfp8_triton_floor",
        "dim0_mxfp8_triton_rceil",
        "dim0_nvfp4",
        "dim0_nvfp4_triton_swizzle",
        "dim1_mxfp8_floor",
        "dim1_mxfp8_rceil",
        "dim1_mxfp8_triton_floor",
        "dim1_mxfp8_triton_rceil",
        "dim1_mxfp8_cuda_floor",
        "dim1_mxfp8_cuda_rceil",
        "dim0_mxfp8_cutedsl_2d_floor",
        "dim0_mxfp8_cutedsl_2d_rceil",
        "dim1_mxfp8_cutedsl_2d_floor",
        "dim1_mxfp8_cutedsl_2d_rceil",
    )

    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 1000

    if mode == "memcpy":
        # Baseline memcpy benchmark to establish max achievable bandwidth
        y = torch.randn_like(x)

        # Warmup
        for _ in range(2):
            y.copy_(x)

        time_us = benchmark_cuda_function_in_microseconds(
            lambda src, dst: dst.copy_(src),
            x,
            y,
        )

        # bytes_read + bytes_written
        bytes_rw = 2 * x.numel() * bytes_per_el_bf16
        bps = bytes_rw / (time_us / 1e6)

    elif mode == "dim0":
        scale_dim0_reference_c = torch.compile(scale_dim0_reference)
        y_d0, s_d0 = scale_dim0_reference_c(x, BLOCK_SIZE)

        for _ in range(2):
            __ = scale_dim0_reference_c(x, BLOCK_SIZE)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: scale_dim0_reference_c(x, BLOCK_SIZE),
            x,
            BLOCK_SIZE,
        )

        assert y_d0.dtype == torch.bfloat16
        assert s_d0.dtype == torch.bfloat16
        bytes_rw = sum(t.numel() for t in [x, y_d0, s_d0]) * bytes_per_el_bf16
        bps = bytes_rw / (time_us / 1e6)

    elif mode == "dim1":
        scale_dim1_reference_c = torch.compile(scale_dim1_reference)
        y_d1, s_d1 = scale_dim1_reference_c(x, BLOCK_SIZE)

        for _ in range(2):
            __ = scale_dim1_reference_c(x, BLOCK_SIZE)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: scale_dim1_reference_c(x, BLOCK_SIZE),
            x,
            BLOCK_SIZE,
        )

        assert y_d1.dtype == torch.bfloat16
        assert s_d1.dtype == torch.bfloat16
        bytes_rw = sum(t.numel() for t in [x, y_d1, s_d1]) * bytes_per_el_bf16
        bps = bytes_rw / (time_us / 1e6)

    elif mode == "dim0_dim1":
        scale_dim0_dim1_reference_c = torch.compile(scale_dim0_dim1_reference)
        y_d0, y_d1, s_d0, s_d1 = scale_dim0_dim1_reference_c(x, BLOCK_SIZE)

        for _ in range(2):
            __ = scale_dim0_dim1_reference_c(x, BLOCK_SIZE)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: scale_dim0_dim1_reference_c(x, BLOCK_SIZE),
            x,
            BLOCK_SIZE,
        )

        assert y_d0.dtype == torch.bfloat16
        assert s_d0.dtype == torch.bfloat16
        assert y_d1.dtype == torch.bfloat16
        assert s_d1.dtype == torch.bfloat16
        bytes_rw = (
            sum(t.numel() for t in [x, y_d0, y_d1, s_d0, s_d1]) * bytes_per_el_bf16
        )
        bps = bytes_rw / (time_us / 1e6)

    elif mode == "dim0_mxfp8_floor":
        to_mx_dim0_reference_c = torch.compile(to_mx_dim0_reference)
        y_d0, s_d0 = to_mx_dim0_reference_c(x, BLOCK_SIZE)

        for _ in range(2):
            __ = to_mx_dim0_reference_c(x, BLOCK_SIZE)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: to_mx_dim0_reference_c(x, BLOCK_SIZE),
            x,
            BLOCK_SIZE,
        )

        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp4_floor":
        to_mx_dim0_reference_c = torch.compile(to_mx_dim0_reference)
        y_d0, s_d0 = to_mx_dim0_reference_c(
            x, BLOCK_SIZE, target_dtype=torch.float4_e2m1fn_x2
        )

        for _ in range(2):
            __ = to_mx_dim0_reference_c(
                x, BLOCK_SIZE, target_dtype=torch.float4_e2m1fn_x2
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: to_mx_dim0_reference_c(
                x, BLOCK_SIZE, target_dtype=torch.float4_e2m1fn_x2
            ),
            x,
            BLOCK_SIZE,
        )

        # TODO(future PR): make to_mx return float4 directly
        assert y_d0.dtype == torch.uint8
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp4_rceil":
        to_mx_dim0_reference_c = torch.compile(to_mx_dim0_reference)
        y_d0, s_d0 = to_mx_dim0_reference_c(
            x,
            BLOCK_SIZE,
            scaling_mode=ScaleCalculationMode.RCEIL,
            target_dtype=torch.float4_e2m1fn_x2,
        )

        for _ in range(2):
            __ = to_mx_dim0_reference_c(
                x,
                BLOCK_SIZE,
                scaling_mode=ScaleCalculationMode.RCEIL,
                target_dtype=torch.float4_e2m1fn_x2,
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: to_mx_dim0_reference_c(
                x,
                b,
                scaling_mode=ScaleCalculationMode.RCEIL,
                target_dtype=torch.float4_e2m1fn_x2,
            ),
            x,
            BLOCK_SIZE,
        )

        assert y_d0.dtype == torch.uint8
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp4_triton_floor":
        y_d0, s_d0 = triton_to_mxfp4_dim0(
            x, inner_block_size=BLOCK_SIZE, scaling_mode="floor"
        )

        for _ in range(2):
            __ = triton_to_mxfp4_dim0(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="floor"
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: triton_to_mxfp4_dim0(
                x, inner_block_size=b, scaling_mode="floor"
            ),
            x,
            BLOCK_SIZE,
        )
        assert y_d0.dtype == torch.uint8
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp4_triton_rceil":
        y_d0, s_d0 = triton_to_mxfp4_dim0(
            x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
        )

        for _ in range(2):
            __ = triton_to_mxfp4_dim0(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: triton_to_mxfp4_dim0(
                x, inner_block_size=b, scaling_mode="rceil"
            ),
            x,
            BLOCK_SIZE,
        )
        assert y_d0.dtype == torch.uint8
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp4_dequant":
        y_d0, s_d0 = triton_to_mxfp4_dim0(
            x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
        )
        to_dtype_c = torch.compile(to_dtype)
        out_hp = to_dtype_c(
            y_d0, s_d0, torch.float4_e2m1fn_x2, BLOCK_SIZE, torch.bfloat16
        )

        for _ in range(2):
            __ = to_dtype_c(
                y_d0, s_d0, torch.float4_e2m1fn_x2, BLOCK_SIZE, torch.bfloat16
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda q, s, b: to_dtype_c(q, s, torch.float4_e2m1fn_x2, b, torch.bfloat16),
            y_d0,
            s_d0,
            BLOCK_SIZE,
        )
        assert out_hp.dtype == torch.bfloat16
        bytes_r = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bytes_w = out_hp.numel() * bytes_per_el_bf16
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp4_triton_dequant":
        y_d0, s_d0 = triton_to_mxfp4_dim0(
            x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
        )
        out_hp = triton_mxfp4_dequant_dim0(
            y_d0, s_d0, torch.bfloat16, scale_block_size=BLOCK_SIZE
        )

        for _ in range(2):
            __ = triton_mxfp4_dequant_dim0(
                y_d0, s_d0, torch.bfloat16, scale_block_size=BLOCK_SIZE
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda q, s, b: triton_mxfp4_dequant_dim0(
                q, s, torch.bfloat16, scale_block_size=b
            ),
            y_d0,
            s_d0,
            BLOCK_SIZE,
        )
        assert out_hp.dtype == torch.bfloat16
        bytes_r = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bytes_w = out_hp.numel() * bytes_per_el_bf16
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp8_rceil":
        to_mx_dim0_reference_c = torch.compile(to_mx_dim0_reference)
        y_d0, s_d0 = to_mx_dim0_reference_c(x, BLOCK_SIZE, ScaleCalculationMode.RCEIL)

        for _ in range(2):
            __ = to_mx_dim0_reference_c(x, BLOCK_SIZE, ScaleCalculationMode.RCEIL)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: to_mx_dim0_reference_c(
                x, BLOCK_SIZE, ScaleCalculationMode.RCEIL
            ),
            x,
            BLOCK_SIZE,
        )

        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp8_triton_floor":
        y_d0, s_d0 = triton_to_mxfp8_dim0(x, inner_block_size=BLOCK_SIZE)

        for _ in range(2):
            __ = triton_to_mxfp8_dim0(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="floor"
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: triton_to_mxfp8_dim0(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="floor"
            ),
            x,
            BLOCK_SIZE,
        )
        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp8_triton_rceil":
        y_d0, s_d0 = triton_to_mxfp8_dim0(x, inner_block_size=BLOCK_SIZE)

        for _ in range(2):
            __ = triton_to_mxfp8_dim0(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: triton_to_mxfp8_dim0(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
            ),
            x,
            BLOCK_SIZE,
        )
        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_nvfp4":
        to_nvfp4_reference_c = torch.compile(to_nvfp4_reference)
        y_d0, s_d0 = to_nvfp4_reference_c(x, use_triton_kernel=False)

        for _ in range(2):
            __ = to_nvfp4_reference_c(x, use_triton_kernel=False)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: to_nvfp4_reference_c(x, use_triton_kernel=False),
            x,
        )
        assert y_d0.dtype == torch.uint8
        assert s_d0.dtype == torch.float8_e4m3fn
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_nvfp4_triton_swizzle":
        y_d0, s_d0 = to_nvfp4_reference_triton_swizzle(x)

        for _ in range(2):
            __ = to_nvfp4_reference_triton_swizzle(x)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: to_nvfp4_reference_triton_swizzle(x),
            x,
        )
        assert y_d0.dtype == torch.uint8
        assert s_d0.dtype == torch.float8_e4m3fn
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim1_mxfp8_floor":
        to_mx_dim1_reference_c = torch.compile(to_mx_dim1_reference)
        y_d1, s_d1 = to_mx_dim1_reference_c(x, BLOCK_SIZE)

        for _ in range(2):
            __ = to_mx_dim1_reference_c(x, BLOCK_SIZE)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: to_mx_dim1_reference_c(x, BLOCK_SIZE),
            x,
            BLOCK_SIZE,
        )

        assert y_d1.dtype == torch.float8_e4m3fn
        assert s_d1.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d1.numel() + s_d1.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim1_mxfp8_rceil":
        to_mx_dim1_reference_c = torch.compile(to_mx_dim1_reference)
        y_d1, s_d1 = to_mx_dim1_reference_c(x, BLOCK_SIZE, ScaleCalculationMode.RCEIL)

        for _ in range(2):
            __ = to_mx_dim1_reference_c(x, BLOCK_SIZE)
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: to_mx_dim1_reference_c(x, BLOCK_SIZE),
            x,
            BLOCK_SIZE,
        )

        assert y_d1.dtype == torch.float8_e4m3fn
        assert s_d1.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d1.numel() + s_d1.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim1_mxfp8_triton_floor":
        y_d1, s_d1 = triton_to_mxfp8_dim1(
            x, inner_block_size=BLOCK_SIZE, scaling_mode="floor"
        )

        for _ in range(2):
            __ = triton_to_mxfp8_dim1(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="floor"
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: triton_to_mxfp8_dim1(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="floor"
            ),
            x,
            BLOCK_SIZE,
        )

        assert y_d1.dtype == torch.float8_e4m3fn
        assert s_d1.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d1.numel() + s_d1.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim1_mxfp8_triton_rceil":
        y_d1, s_d1 = triton_to_mxfp8_dim1(
            x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
        )

        for _ in range(2):
            __ = triton_to_mxfp8_dim1(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
            )
        time_us = benchmark_cuda_function_in_microseconds(
            lambda x, b: triton_to_mxfp8_dim1(
                x, inner_block_size=BLOCK_SIZE, scaling_mode="rceil"
            ),
            x,
            BLOCK_SIZE,
        )

        assert y_d1.dtype == torch.float8_e4m3fn
        assert s_d1.dtype == torch.float8_e8m0fnu
        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d1.numel() + s_d1.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim1_mxfp8_cuda_floor":
        from torchao.prototype.mx_formats.kernels import mxfp8_quantize_cuda

        _, y_d1, _, s_d1 = mxfp8_quantize_cuda(
            x, rowwise=False, colwise=True, scaling_mode="floor"
        )

        for _ in range(2):
            __ = mxfp8_quantize_cuda(
                x, rowwise=False, colwise=True, scaling_mode="floor"
            )

        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: mxfp8_quantize_cuda(
                x, rowwise=False, colwise=True, scaling_mode="floor"
            ),
            x,
        )

        assert y_d1.dtype == torch.float8_e4m3fn
        assert s_d1.dtype == torch.float8_e8m0fnu

        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d1.numel() + s_d1.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim1_mxfp8_cuda_rceil":
        from torchao.prototype.mx_formats.kernels import mxfp8_quantize_cuda

        _, y_d1, _, s_d1 = mxfp8_quantize_cuda(
            x, rowwise=False, colwise=True, scaling_mode="rceil"
        )

        for _ in range(2):
            __ = mxfp8_quantize_cuda(
                x, rowwise=False, colwise=True, scaling_mode="rceil"
            )

        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: mxfp8_quantize_cuda(
                x, rowwise=False, colwise=True, scaling_mode="rceil"
            ),
            x,
        )

        assert y_d1.dtype == torch.float8_e4m3fn
        assert s_d1.dtype == torch.float8_e8m0fnu

        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d1.numel() + s_d1.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp8_cutedsl_2d_floor":
        from torchao.prototype.moe_training.kernels.mxfp8 import (
            mxfp8_quantize_2d_1x32_cutedsl,
        )

        y_d0, s_d0 = mxfp8_quantize_2d_1x32_cutedsl(
            x, block_size=BLOCK_SIZE, scaling_mode="floor"
        )

        for _ in range(2):
            __ = mxfp8_quantize_2d_1x32_cutedsl(
                x, block_size=BLOCK_SIZE, scaling_mode="floor"
            )

        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: mxfp8_quantize_2d_1x32_cutedsl(
                x, block_size=BLOCK_SIZE, scaling_mode="floor"
            ),
            x,
        )

        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu

        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim0_mxfp8_cutedsl_2d_rceil":
        from torchao.prototype.moe_training.kernels.mxfp8 import (
            mxfp8_quantize_2d_1x32_cutedsl,
        )

        y_d0, s_d0 = mxfp8_quantize_2d_1x32_cutedsl(
            x, block_size=BLOCK_SIZE, scaling_mode="rceil"
        )

        for _ in range(2):
            __ = mxfp8_quantize_2d_1x32_cutedsl(
                x, block_size=BLOCK_SIZE, scaling_mode="rceil"
            )

        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: mxfp8_quantize_2d_1x32_cutedsl(
                x, block_size=BLOCK_SIZE, scaling_mode="rceil"
            ),
            x,
        )

        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu

        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)
    elif mode == "dim1_mxfp8_cutedsl_2d_floor":
        from torchao.prototype.moe_training.kernels.mxfp8 import (
            mxfp8_quantize_2d_32x1_cutedsl,
        )

        y_d0, s_d0 = mxfp8_quantize_2d_32x1_cutedsl(
            x, block_size=BLOCK_SIZE, scaling_mode="floor", blocked_scale_output=True
        )

        for _ in range(2):
            __ = mxfp8_quantize_2d_32x1_cutedsl(
                x,
                block_size=BLOCK_SIZE,
                scaling_mode="floor",
                blocked_scale_output=True,
            )

        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: mxfp8_quantize_2d_32x1_cutedsl(
                x,
                block_size=BLOCK_SIZE,
                scaling_mode="floor",
                blocked_scale_output=True,
            ),
            x,
        )

        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu

        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)

    elif mode == "dim1_mxfp8_cutedsl_2d_rceil":
        from torchao.prototype.moe_training.kernels.mxfp8 import (
            mxfp8_quantize_2d_32x1_cutedsl,
        )

        y_d0, s_d0 = mxfp8_quantize_2d_32x1_cutedsl(
            x, block_size=BLOCK_SIZE, scaling_mode="rceil", blocked_scale_output=True
        )

        for _ in range(2):
            __ = mxfp8_quantize_2d_32x1_cutedsl(
                x,
                block_size=BLOCK_SIZE,
                scaling_mode="rceil",
                blocked_scale_output=True,
            )

        time_us = benchmark_cuda_function_in_microseconds(
            lambda x: mxfp8_quantize_2d_32x1_cutedsl(
                x,
                block_size=BLOCK_SIZE,
                scaling_mode="rceil",
                blocked_scale_output=True,
            ),
            x,
        )

        assert y_d0.dtype == torch.float8_e4m3fn
        assert s_d0.dtype == torch.float8_e8m0fnu

        bytes_r = x.numel() * bytes_per_el_bf16
        bytes_w = (y_d0.numel() + s_d0.numel()) * bytes_per_el_fp8
        bps = (bytes_r + bytes_w) / (time_us / 1e6)
    else:
        raise AssertionError(f"unknown mode {mode}")

    print("time_us", time_us)
    print("mem_bw_gbps", bps / 1e9)


if __name__ == "__main__":
    fire.Fire(run)
