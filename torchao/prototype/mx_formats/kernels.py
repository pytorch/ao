# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import logging
from typing import Optional, Tuple

import numpy as np
import torch
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.experimental import register_sharding
from torch.utils._triton import has_triton, has_triton_package

from torchao.prototype.custom_fp_utils import (
    _f32_to_floatx_unpacked,
    _floatx_unpacked_to_f32,
)
from torchao.prototype.mx_formats.config import ScaleCalculationMode
from torchao.utils import (
    _is_cuda_build_at_least,
    _lazy_device_check,
    is_cuda_version_at_least,
    is_MI350,
    is_mslk_version_at_least,
    is_ROCM,
    is_sm_at_least_100,
)

logger = logging.getLogger(__name__)


def get_bits(x: torch.Tensor) -> str:
    bits_per_byte = 8
    # Numpy has a nice function to get the string representation of binary.
    # Since we are using ints as views of floats, need to specify the width
    # to avoid numpy from using two's complement for negative numbers.
    return np.binary_repr(x.cpu().numpy(), width=x.element_size() * bits_per_byte)  # noqa: E501


EBITS_F32, MBITS_F32 = 8, 23
EBITS_F4_E2M1, MBITS_F4_E2M1 = 2, 1
EBITS_F6_E2M3, MBITS_F6_E2M3 = 2, 3
EBITS_F6_E3M2, MBITS_F6_E3M2 = 3, 2

SIGN_MASK_F4 = 0x8  # 1000
MANTISSA_MASK_F4 = 0x1  # 0001

SIGN_MASK_F6_E2M3 = 0x20  # 100000
MANTISSA_MASK_F6_E2M3 = 0x7  # 000111

SIGN_MASK_F6_E3M2 = 0x20  # 100000
MANTISSA_MASK_F6_E3M2 = 0x3  # 000011

ZERO_BITS_F32 = 0x0
ZERO_POINT_FIVE_BITS_F32 = 0x3F000000


def f32_to_f4_unpacked(x):
    """
    Input: torch.Tensor of dtype torch.float
    Output: torch.Tensor of dtype torch.uint8, with bits 0-3 empty and
      bits 4-7 in fp4_e2m1
    """
    return _f32_to_floatx_unpacked(x, EBITS_F4_E2M1, MBITS_F4_E2M1)


def f32_to_f6_e2m3_unpacked(x):
    """
    Input: torch.Tensor of dtype torch.float
    Output: torch.Tensor of dtype torch.uint8, with bits 0-1 empty and
      bits 2-7 in fp6_e2m3
    """
    return _f32_to_floatx_unpacked(x, EBITS_F6_E2M3, MBITS_F6_E2M3)


def f32_to_f6_e3m2_unpacked(x):
    """
    Input: torch.Tensor of dtype torch.float
    Output: torch.Tensor of dtype torch.uint8, with bits 0-1 empty and
      bits 2-7 in fp6_e3m2
    """
    return _f32_to_floatx_unpacked(x, EBITS_F6_E3M2, MBITS_F6_E3M2)


def f4_unpacked_to_f32(x: torch.Tensor):
    """
    Input: torch.Tensor of dtype uint8, with bits 0-3 empty and bits 4-7
      containing an fp4_e2m1 encoding
    Output: torch.Tensor of dtype fp32 with the dequantized value
    """
    return _floatx_unpacked_to_f32(x, EBITS_F4_E2M1, MBITS_F4_E2M1)


def f6_e2m3_unpacked_to_f32(x: torch.Tensor):
    """
    Input: torch.Tensor of dtype uint8, with bits 0-1 empty and bits 2-7
      containing an fp6_e3m2 encoding
    Output: torch.Tensor of dtype fp32 with the dequantized value
    """
    return _floatx_unpacked_to_f32(x, EBITS_F6_E2M3, MBITS_F6_E2M3)


def f6_e3m2_unpacked_to_f32(x: torch.Tensor):
    """
    Input: torch.Tensor of dtype uint8, with bits 0-1 empty and bits 2-7
      containing an fp6_e3m2 encoding
    Output: torch.Tensor of dtype fp32 with the dequantized value
    """
    return _floatx_unpacked_to_f32(x, EBITS_F6_E3M2, MBITS_F6_E3M2)


def down_size(size):
    assert size[-1] % 2 == 0, f"{size} last dim not divisible by two"
    return (*size[:-1], size[-1] // 2)


def up_size(size):
    return (*size[:-1], size[-1] * 2)


def unpack_uint4(uint8_data) -> torch.Tensor:
    """Get the original weight from the normalized float weight format"""
    assert uint8_data.is_contiguous()

    shape = uint8_data.shape

    # since we are using uint8 we will decode 2 entries per byte
    # Shift elements down 4 and select out the bottom 4 bits
    #
    # Note: known slow with triton
    # * currently generates two kernels with a cat in between
    # * after https://github.com/pytorch/pytorch/pull/123278 lands I
    #   verified that we get a single triton kernel, but that is even slower
    #   than the two kernels before this PR
    # * TODO add a microbenchmark of just the cast and profile this
    first_elements = (uint8_data & 0b1111).to(torch.uint8)
    second_elements = (uint8_data >> 4).to(torch.uint8)
    unpacked = torch.stack([first_elements, second_elements], dim=-1).view(
        up_size(shape)
    )

    # trying Bert Maher's suggestion
    # 2024-04-04: this works in unit tests but is broken on LLaMa 7B FFN with
    #   ptxas /tmp/tmp84wp7lea.ptx, line 227; error   : Unexpected instruction types specified for 'sub'  # noqa: E501
    # which seems to be the same issue as https://github.com/pytorch/pytorch/issues/118589  # noqa: E501
    # TODO(later): try removing subtractions from our cast to see if we can work around  # noqa: E501
    # shift_tensor = torch.tensor([4, 0], dtype=torch.uint8, device=uint8_data.device)  # noqa: E501
    # unpacked = (uint8_data.reshape(-1)[::, None] >> shift_tensor) & 0b1111
    # unpacked = unpacked.view(up_size(shape))

    return unpacked


def pack_uint4(uint8_data: torch.Tensor) -> torch.Tensor:
    # converting to uint8 for operations
    shape = uint8_data.shape
    assert shape[-1] % 2 == 0
    uint8_data = uint8_data.contiguous().view(-1)
    return (uint8_data[::2] | uint8_data[1::2] << 4).view(down_size(shape))


if has_triton_package():
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    def triton_to_mxfp8_dim1_reference(
        x_hp: torch.Tensor,
        block_size: int = 32,
        scaling_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        A reference version of `to_mxfp8_dim1`.
        """
        from torchao.prototype.mx_formats.mx_tensor import to_mx

        # cast across dim1
        x_hp_d1 = x_hp.t().contiguous()
        scale_e8m0_dim1, x_hp_d1_normalized = to_mx(
            x_hp_d1,
            torch.float8_e4m3fn,
            block_size,
            scaling_mode=scaling_mode,
        )
        scale_e8m0_dim1 = scale_e8m0_dim1.view(torch.float8_e8m0fnu)
        return (
            x_hp_d1_normalized.t(),
            scale_e8m0_dim1,
        )

    @triton_op("torchao::triton_mxfp8_dequant_dim0", mutates_args={})
    def triton_mxfp8_dequant_dim0(
        e4m3_data: torch.Tensor,
        e8m0_scales: torch.Tensor,
        out_dtype: torch.dtype,
        scale_block_size: int = 32,
    ) -> torch.Tensor:
        assert scale_block_size == 32, "scale_block_size must be 32 for now"
        assert out_dtype in (
            torch.bfloat16,
            torch.float32,
        ), "out_dtype must be bf16 or fp32"

        # Input shape must be 2D.
        orig_shape = e4m3_data.shape
        e4m3_data = e4m3_data.reshape(-1, orig_shape[-1])
        out_buffer = torch.empty_like(e4m3_data, dtype=out_dtype)
        out_dtype_tl = tl.bfloat16 if out_dtype == torch.bfloat16 else tl.float32

        grid = lambda META: (
            triton.cdiv(e4m3_data.shape[0], META["ROW_TILE_SIZE"]),
            triton.cdiv(e4m3_data.shape[1], META["COL_TILE_SIZE"]),
        )
        wrap_triton(_dequant_mxfp8_kernel)[grid](
            e4m3_data,
            e8m0_scales.to(torch.uint8),
            out_buffer,
            e4m3_data.size(0),
            e4m3_data.size(1),
            e8m0_scales.size(0),
            e8m0_scales.size(1),
            out_dtype=out_dtype_tl,
            SCALE_BLOCK_SIZE=scale_block_size,
        )
        return out_buffer.reshape(orig_shape)

    def _get_mxfp8_quant_autotune_configs():
        # Values to sweep over here were determined by a manual
        # sweep over a small set of shapes, it's likely that this
        # can be improved in the future.
        results = []
        for ROW_TILE_SIZE in (128, 256, 512):
            # TODO: we can't use 512 for COL_TILE_SIZE.
            # This is likely a triton bug, tracked in
            # https://github.com/pytorch/ao/issues/3362
            for COL_TILE_SIZE in (128, 256):
                for num_warps in (4, 8):
                    for num_stages in (2, 3):
                        config = triton.Config(
                            {
                                "ROW_TILE_SIZE": ROW_TILE_SIZE,
                                "COL_TILE_SIZE": COL_TILE_SIZE,
                            },
                            num_warps=num_warps,
                            num_stages=num_stages,
                        )
                        results.append(config)
        return results

    @triton.autotune(
        configs=_get_mxfp8_quant_autotune_configs(),
        key=["input_num_cols", "SCALE_BLOCK_SIZE"],
    )
    @triton.jit
    def _dequant_mxfp8_kernel(
        e4m3_data,
        e8m0_scales,
        out_buffer,
        input_num_rows,
        input_num_cols,
        scale_num_rows,
        scale_num_cols,
        out_dtype: tl.constexpr,
        SCALE_BLOCK_SIZE: tl.constexpr,
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
    ):
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)
        SCALE_BLOCKS_PER_COL_TILE: tl.constexpr = COL_TILE_SIZE // SCALE_BLOCK_SIZE

        # Load block of e4m3 data
        row_offs = pid_row * ROW_TILE_SIZE + tl.arange(0, ROW_TILE_SIZE)
        col_offs = pid_col * COL_TILE_SIZE + tl.arange(0, COL_TILE_SIZE)
        block_offs = row_offs[:, None] * input_num_cols + col_offs[None, :]
        mask = (row_offs[:, None] < input_num_rows) & (
            col_offs[None, :] < input_num_cols
        )
        e4m3_data_block = tl.load(e4m3_data + block_offs, mask=mask)

        # Load block of e8m0 scales
        scale_col_offs = pid_col * SCALE_BLOCKS_PER_COL_TILE + tl.arange(
            0, SCALE_BLOCKS_PER_COL_TILE
        )
        scale_block_offs = row_offs[:, None] * scale_num_cols + scale_col_offs[None, :]
        scale_mask = (row_offs[:, None] < scale_num_rows) & (
            scale_col_offs[None, :] < scale_num_cols
        )
        e8m0_scale_block = tl.load(e8m0_scales + scale_block_offs, mask=scale_mask)

        # Dequantize and return output
        e4m3_data_block_r = e4m3_data_block.reshape(
            ROW_TILE_SIZE * SCALE_BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE
        )
        e8m0_scale_block_r = e8m0_scale_block.reshape(
            ROW_TILE_SIZE * SCALE_BLOCKS_PER_COL_TILE, 1
        )
        fp32_scale = _e8m0_to_fp32(e8m0_scale_block_r)
        data_hp = e4m3_data_block_r.to(tl.float32) * fp32_scale

        # Write to output buffer
        out_buffer_block = data_hp.to(out_dtype)
        out_buffer_block = out_buffer_block.reshape(ROW_TILE_SIZE, COL_TILE_SIZE)
        tl.store(out_buffer + block_offs, out_buffer_block, mask=mask)

    @triton.jit
    def _e8m0_to_fp32(scale_e8m0):
        e8m0_nan_val = 255
        e8m0_exponent_bias = 127
        s_offset = scale_e8m0.to(tl.int16) - e8m0_exponent_bias
        s_fp = tl.exp2(s_offset.to(tl.float32))
        s_fp = tl.where(scale_e8m0 != e8m0_nan_val, s_fp, float("nan"))
        return s_fp.to(tl.float32)

    @triton.jit
    def triton_scale_swizzle(
        scale_ptr,
        scale_rows,
        scale_cols,
        output_ptr,
        input_row_stride,
        input_col_stride,
        output_block_stride,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
    ):
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)

        rows = tl.arange(0, BLOCK_ROWS)[:, None]
        cols = tl.arange(0, BLOCK_COLS)[None, :]

        # Calculate starting row and column for this tile
        start_row = pid_row * BLOCK_ROWS
        start_col = pid_col * BLOCK_COLS
        global_rows = start_row + rows
        global_cols = start_col + cols

        mask = (global_rows < scale_rows) & (global_cols < scale_cols)

        input_scales = tl.load(
            scale_ptr + global_rows * input_row_stride + global_cols * input_col_stride,
            mask=mask,
            other=0.0,
        )

        r_div_32 = rows // 32
        r_mod_32 = rows % 32

        # 2) Rearrange to (32, 4, 4) then to final (32, 16) coordinates
        dest_indices = r_mod_32 * 16 + r_div_32 * 4 + cols

        # Flatten
        dest_indices_flat = tl.reshape(dest_indices, (BLOCK_ROWS * BLOCK_COLS))
        scales_flat = tl.reshape(input_scales, (BLOCK_ROWS * BLOCK_COLS))

        # Calculate block offset using provided output block stride
        LOCAL_NUMEL = BLOCK_ROWS * BLOCK_COLS
        block_offset = pid_col * LOCAL_NUMEL + (pid_row * output_block_stride)

        tl.store(
            output_ptr + block_offset + dest_indices_flat,
            scales_flat,
        )

    @torch.library.custom_op("torchao::triton_mx_block_rearrange", mutates_args=())
    def triton_mx_block_rearrange(scale_tensor: torch.Tensor) -> torch.Tensor:
        """
        Rearranges an E8M0 tensor scale to block-scaled swizzle format.

        This format is suitable for Tmem as described in NVIDIA documentation:
        https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout

        Args:
            scale_tensor: Input tensor in row-major format with 8-bit elements

        Returns:
            Rearranged tensor in block-scaled swizzle format
        """
        assert scale_tensor.element_size() == 1, (
            "Expected element size to be 1 byte (8 bits)"
        )

        rows, cols = scale_tensor.shape

        # Calculate blocks needed
        n_row_blocks = triton.cdiv(rows, 128)
        n_col_blocks = triton.cdiv(cols, 4)
        padded_rows = n_row_blocks * 128
        padded_cols = n_col_blocks * 4

        out = scale_tensor.new_empty((padded_rows, padded_cols))

        # Input stride (for row-major format)
        input_row_stride = scale_tensor.stride()[0]
        input_col_stride = scale_tensor.stride()[1]

        # We probably want handle multiple blocks per tile but for now keep it simple
        BLOCK_ROWS, BLOCK_COLS = 128, 4

        # Output block stride for the rearranged format
        output_block_stride = BLOCK_ROWS * BLOCK_COLS * (padded_cols // BLOCK_COLS)

        grid = lambda META: (
            triton.cdiv(padded_rows, BLOCK_ROWS),
            triton.cdiv(padded_cols, BLOCK_COLS),
        )

        wrap_triton(triton_scale_swizzle)[grid](
            scale_tensor.view(torch.uint8),
            rows,
            cols,
            out.view(torch.uint8),
            input_row_stride,
            input_col_stride,
            output_block_stride,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_COLS=BLOCK_COLS,
        )

        return out

    @triton_mx_block_rearrange.register_fake
    def _(scale_tensor):
        rows, cols = scale_tensor.shape
        n_row_blocks = triton.cdiv(rows, 128)
        n_col_blocks = triton.cdiv(cols, 4)
        padded_rows = n_row_blocks * 128
        padded_cols = n_col_blocks * 4

        return scale_tensor.new_empty((padded_rows, padded_cols))

    def _get_mxfp4_quant_autotune_configs():
        return [
            triton.Config(
                {"ROW_TILE_SIZE": row_tile, "COL_TILE_SIZE": col_tile},
                num_warps=num_warps,
            )
            for row_tile in (32, 64, 128)
            for col_tile in (128, 256)
            for num_warps in (4, 8)
        ]

    @triton.jit
    def _triton_mxfp4_calculate_scale(
        x_f32,
        axis: tl.constexpr,
        SCALING_MODE: tl.constexpr,
    ):
        """
        Calculate E8M0 scale and FP32 reciprocal scale for MXFP4 (E2M1),
        matching TorchAO's ``to_mx`` ``rceil`` and ``floor`` modes.
        """
        FP32_MANTISSA_BITS: tl.constexpr = 23
        F4_E2M1_MAX: tl.constexpr = 6.0
        F4_E2M1_MAX_POW2: tl.constexpr = 2

        is_nan = x_f32 != x_f32
        has_nan = tl.max(is_nan.to(tl.int32), axis=axis) > 0
        max_abs = tl.max(tl.abs(x_f32), axis=axis)
        max_abs_u32 = max_abs.to(tl.uint32, bitcast=True)
        is_finite = (~has_nan) & ((max_abs_u32 & 0x7F800000) != 0x7F800000)

        if SCALING_MODE == "rceil":
            descale = max_abs * (1.0 / F4_E2M1_MAX)
            descale_u32 = descale.to(tl.uint32, bitcast=True)
            # Normal numbers: round up to next power of 2 when mantissa != 0.
            # Subnormals (exp == 0): <= 2^-127 maps to biased exp 0 (2^-127);
            # (2^-127, 2^-126) maps to biased exp 1 (2^-126).
            normal_exp = ((descale_u32 + 0x007FFFFF) >> FP32_MANTISSA_BITS).to(tl.int32)
            subnormal_exp = tl.where(descale_u32 > 0x00400000, 1, 0).to(tl.int32)
            scale_e8m0_i32 = tl.where(
                (descale_u32 & 0x7F800000) == 0,
                subnormal_exp,
                normal_exp,
            )
            # Saturate finite values to max finite E8M0 (254 = 2^127) and
            # reserve 255 for NaN/Inf, matching _f32_to_e8m0_rceil.
            scale_e8m0 = tl.where(
                is_finite,
                tl.minimum(scale_e8m0_i32, 254).to(tl.uint8),
                255,
            )
        else:
            tl.static_assert(SCALING_MODE == "floor")
            extracted_pow2 = ((max_abs_u32 >> FP32_MANTISSA_BITS) & 0xFF).to(
                tl.int32
            ) - 127
            scale_e8m0_unbiased = extracted_pow2 - F4_E2M1_MAX_POW2
            scale_e8m0_unbiased = tl.maximum(-127, tl.minimum(scale_e8m0_unbiased, 128))
            scale_e8m0 = tl.where(
                is_finite,
                (scale_e8m0_unbiased + 127).to(tl.uint8),
                255,
            )

        descale_fp = tl.where(
            scale_e8m0 == 255,
            float("nan"),
            tl.where(
                scale_e8m0 == 254,
                2.0**-127,
                ((254 - scale_e8m0.to(tl.int32)) << FP32_MANTISSA_BITS).to(
                    tl.float32, bitcast=True
                ),
            ),
        )
        return descale_fp, scale_e8m0

    @triton.jit
    def _triton_f32_to_e2m1_packed(
        x_f32,
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
    ):
        """
        Convert a (ROW_TILE_SIZE, COL_TILE_SIZE) float32 tensor to packed
        FP4 E2M1 uint8 (ROW_TILE_SIZE, COL_TILE_SIZE // 2) using IEEE RTNE,
        adapted from Triton's mxfp downcast kernel.
        """
        x_u32 = x_f32.to(tl.uint32, bitcast=True)
        signs = x_u32 & 0x80000000
        exponents = (x_u32 >> 23) & 0xFF
        mantissas_orig = x_u32 & 0x7FFFFF

        E8_BIAS: tl.constexpr = 127
        E2_BIAS: tl.constexpr = 1
        is_subnormal = exponents < E8_BIAS
        adjusted_exponents = tl.minimum(
            tl.maximum(E8_BIAS - (exponents.to(tl.int32) + 1), 0), 31
        ).to(tl.uint32)
        mantissas_pre = 0x400000 | (mantissas_orig >> 1)
        mantissas = tl.where(
            is_subnormal, mantissas_pre >> adjusted_exponents, mantissas_orig
        )

        exponents = tl.maximum(exponents, E8_BIAS - E2_BIAS) - (E8_BIAS - E2_BIAS)

        m2bits = mantissas >> 21
        lsb_keep = (m2bits >> 1) & 0x1
        guard = m2bits & 0x1
        bit0_dropped = (mantissas_orig & 0x1) != 0
        one_u32 = tl.full((), 1, dtype=tl.uint32)
        drop_mask = (one_u32 << adjusted_exponents) - 1
        dropped_post = (mantissas_pre & drop_mask) != 0
        sticky = (is_subnormal & (bit0_dropped | dropped_post)) | (
            (mantissas & 0x1FFFFF) != 0
        )
        round_inc = (guard & (sticky.to(tl.uint32) | lsb_keep)).to(tl.uint32)
        e2m1_tmp = tl.minimum((((exponents << 2) | m2bits) + round_inc) >> 1, 0x7)
        e2m1_val = ((signs >> 28) | e2m1_tmp).to(tl.uint8)

        e2m1_pairs = tl.reshape(e2m1_val, [ROW_TILE_SIZE, COL_TILE_SIZE // 2, 2])
        evens, odds = tl.split(e2m1_pairs)
        return evens | (odds << 4)

    @triton.autotune(
        configs=_get_mxfp4_quant_autotune_configs(),
        key=["n_cols", "SCALE_BLOCK_SIZE"],
    )
    @triton.jit
    def _to_mxfp4_dim0_kernel(
        x_ptr,
        output_ptr,
        scale_ptr,
        n_rows,
        n_cols,
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
        SCALE_BLOCK_SIZE: tl.constexpr,
        SCALING_MODE: tl.constexpr,
    ):
        """
        Quantizes a high-precision tensor to MXFP4 across dim0 (rowwise,
        1xSCALE_BLOCK_SIZE granularity), packing 2 FP4 E2M1 elements per uint8.
        """
        SCALE_BLOCKS_PER_COL_TILE: tl.constexpr = COL_TILE_SIZE // SCALE_BLOCK_SIZE
        PACKED_COL_TILE_SIZE: tl.constexpr = COL_TILE_SIZE // 2

        pid_row = tl.program_id(0).to(tl.int64)
        pid_col = tl.program_id(1).to(tl.int64)

        start_row = pid_row * ROW_TILE_SIZE
        start_col = pid_col * COL_TILE_SIZE
        row_offs = start_row + tl.arange(0, ROW_TILE_SIZE)[:, None].to(tl.int64)
        col_offs = start_col + tl.arange(0, COL_TILE_SIZE)[None, :].to(tl.int64)

        x_offsets = row_offs * n_cols + col_offs
        x_mask = (row_offs < n_rows) & (col_offs < n_cols)
        x_block = tl.load(x_ptr + x_offsets, mask=x_mask, other=0.0)

        x_block_r = x_block.reshape(
            ROW_TILE_SIZE * SCALE_BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE
        ).to(tl.float32)

        descale_fp32_r, scale_e8m0_r = _triton_mxfp4_calculate_scale(
            x_block_r,
            axis=1,
            SCALING_MODE=SCALING_MODE,
        )
        scaled_data_r = x_block_r * descale_fp32_r[:, None]
        scaled_data_2d = scaled_data_r.reshape(ROW_TILE_SIZE, COL_TILE_SIZE)

        packed_f4 = _triton_f32_to_e2m1_packed(
            scaled_data_2d,
            ROW_TILE_SIZE=ROW_TILE_SIZE,
            COL_TILE_SIZE=COL_TILE_SIZE,
        )

        n_packed_cols = n_cols // 2
        packed_col_offs = pid_col * PACKED_COL_TILE_SIZE + tl.arange(
            0, PACKED_COL_TILE_SIZE
        )[None, :].to(tl.int64)
        packed_offsets = row_offs * n_packed_cols + packed_col_offs
        packed_mask = (row_offs < n_rows) & (packed_col_offs < n_packed_cols)
        tl.store(output_ptr + packed_offsets, packed_f4, mask=packed_mask)

        scales_per_row = n_cols // SCALE_BLOCK_SIZE
        scale_col_offs = pid_col * SCALE_BLOCKS_PER_COL_TILE + tl.arange(
            0, SCALE_BLOCKS_PER_COL_TILE
        )[None, :].to(tl.int64)
        scale_offsets = row_offs * scales_per_row + scale_col_offs
        scale_mask = (row_offs < n_rows) & (scale_col_offs < scales_per_row)
        scale_e8m0_2d = scale_e8m0_r.reshape(ROW_TILE_SIZE, SCALE_BLOCKS_PER_COL_TILE)
        tl.store(scale_ptr + scale_offsets, scale_e8m0_2d, mask=scale_mask)

    @triton_op("torchao::triton_to_mxfp4_dim0", mutates_args={})
    def triton_to_mxfp4_dim0(
        x: torch.Tensor,
        inner_block_size: int = 32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize `x` to MXFP4 across dim0 (rowwise) using a Triton kernel.

        Returns `(qdata, scale)` where `qdata` is packed `uint8` (`K // 2` cols)
        and `scale` is `torch.float8_e8m0fnu` (`K // inner_block_size` cols).
        """
        assert has_triton(), "needs triton"
        assert x.is_contiguous(), "`x` must be contiguous"
        assert inner_block_size == 32, (
            f"only inner_block_size == 32 is supported, got {inner_block_size}"
        )
        assert x.dtype in (
            torch.bfloat16,
            torch.float32,
        ), f"only bfloat16 and float32 inputs are supported, got {x.dtype}"
        assert scaling_mode in (
            "floor",
            "rceil",
        ), "only floor and rceil scaling modes are supported"

        x_orig_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])
        n_rows, n_cols = x_2d.shape
        assert n_cols % inner_block_size == 0, (
            "columns must be divisible by inner block size"
        )

        output = torch.empty((n_rows, n_cols // 2), dtype=torch.uint8, device=x.device)
        scale = torch.empty(
            (n_rows, n_cols // inner_block_size),
            dtype=torch.uint8,
            device=x.device,
        )

        grid = lambda META: (
            triton.cdiv(n_rows, META["ROW_TILE_SIZE"]),
            triton.cdiv(n_cols, META["COL_TILE_SIZE"]),
        )
        wrap_triton(_to_mxfp4_dim0_kernel)[grid](
            x_ptr=x_2d,
            output_ptr=output,
            scale_ptr=scale,
            n_rows=n_rows,
            n_cols=n_cols,
            SCALE_BLOCK_SIZE=inner_block_size,
            SCALING_MODE=scaling_mode.lower(),
        )

        output = output.reshape(*x_orig_shape[:-1], n_cols // 2)
        scale = scale.reshape(*x_orig_shape[:-1], scale.shape[-1])
        return output, scale.view(torch.float8_e8m0fnu)

    @triton.jit
    def _triton_upcast_mxfp4_values(packed_u8, out_dtype: tl.constexpr):
        """
        Decode packed uint8 (2x FP4 E2M1 per byte) into `out_dtype`
        (bfloat16, float16, or float32), adapted from Triton's mxfp upcast kernel.
        """
        intermediate_dtype: tl.constexpr = (
            tl.bfloat16 if out_dtype == tl.float32 else out_dtype
        )
        dst_bias: tl.constexpr = 127 if intermediate_dtype == tl.bfloat16 else 15
        dst_0p5: tl.constexpr = 0x3F00 if intermediate_dtype == tl.bfloat16 else 0x3800
        dst_m_bits: tl.constexpr = 7 if intermediate_dtype == tl.bfloat16 else 10

        em0 = packed_u8 & 0x07
        em1 = packed_u8 & 0x70
        x0 = (em0.to(tl.uint16) << (dst_m_bits - 1)) | (
            (packed_u8 & 0x08).to(tl.uint16) << 12
        )
        x1 = (em1.to(tl.uint16) << (dst_m_bits - 5)) | (
            (packed_u8 & 0x80).to(tl.uint16) << 8
        )
        x0 = tl.where((em0 & 0x06) != 0, x0 + ((dst_bias - 1) << dst_m_bits), x0)
        x1 = tl.where((em1 & 0x60) != 0, x1 + ((dst_bias - 1) << dst_m_bits), x1)
        x0 = tl.where(em0 == 0x01, dst_0p5 | (x0 & 0x8000), x0)
        x1 = tl.where(em1 == 0x10, dst_0p5 | (x1 & 0x8000), x1)
        dst_tensor = tl.interleave(x0, x1).to(intermediate_dtype, bitcast=True)
        return dst_tensor.to(out_dtype)

    @triton.autotune(
        configs=_get_mxfp4_quant_autotune_configs(),
        key=["n_cols", "SCALE_BLOCK_SIZE"],
    )
    @triton.jit
    def _dequant_mxfp4_kernel(
        f4_ptr,
        scale_ptr,
        out_ptr,
        n_rows,
        n_cols,
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
        SCALE_BLOCK_SIZE: tl.constexpr,
        out_dtype: tl.constexpr,
    ):
        """
        Dequantizes packed MXFP4 `uint8` data and `e8m0` scales rowwise to `out_dtype`.
        """
        SCALE_BLOCKS_PER_COL_TILE: tl.constexpr = COL_TILE_SIZE // SCALE_BLOCK_SIZE
        PACKED_COL_TILE_SIZE: tl.constexpr = COL_TILE_SIZE // 2

        pid_row = tl.program_id(0).to(tl.int64)
        pid_col = tl.program_id(1).to(tl.int64)

        row_offs = pid_row * ROW_TILE_SIZE + tl.arange(0, ROW_TILE_SIZE)[:, None].to(
            tl.int64
        )

        n_packed_cols = n_cols // 2
        packed_col_offs = pid_col * PACKED_COL_TILE_SIZE + tl.arange(
            0, PACKED_COL_TILE_SIZE
        )[None, :].to(tl.int64)
        f4_offsets = row_offs * n_packed_cols + packed_col_offs
        f4_mask = (row_offs < n_rows) & (packed_col_offs < n_packed_cols)
        f4_packed = tl.load(f4_ptr + f4_offsets, mask=f4_mask, other=0)

        vals_hp = _triton_upcast_mxfp4_values(f4_packed, out_dtype)

        scales_per_row = n_cols // SCALE_BLOCK_SIZE
        scale_col_offs = pid_col * SCALE_BLOCKS_PER_COL_TILE + tl.arange(
            0, SCALE_BLOCKS_PER_COL_TILE
        )[None, :].to(tl.int64)
        scale_offsets = row_offs * scales_per_row + scale_col_offs
        scale_mask = (row_offs < n_rows) & (scale_col_offs < scales_per_row)
        scale_u8 = tl.load(scale_ptr + scale_offsets, mask=scale_mask, other=0)

        scale_u32 = scale_u8.to(tl.uint32)
        scale_bits = tl.where(
            scale_u32 == 0xFF,
            0x7FC00000,
            tl.maximum(scale_u32 << 23, 0x00400000),
        )
        scale_hp = scale_bits.to(tl.float32, bitcast=True).to(out_dtype)

        vals_r = vals_hp.reshape(
            ROW_TILE_SIZE, SCALE_BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE
        )
        out_2d = (vals_r * scale_hp[:, :, None]).reshape(ROW_TILE_SIZE, COL_TILE_SIZE)

        out_col_offs = pid_col * COL_TILE_SIZE + tl.arange(0, COL_TILE_SIZE)[
            None, :
        ].to(tl.int64)
        out_offsets = row_offs * n_cols + out_col_offs
        out_mask = (row_offs < n_rows) & (out_col_offs < n_cols)
        tl.store(out_ptr + out_offsets, out_2d, mask=out_mask)

    @triton_op("torchao::triton_mxfp4_dequant_dim0", mutates_args={})
    def triton_mxfp4_dequant_dim0(
        f4_data: torch.Tensor,
        e8m0_scales: torch.Tensor,
        out_dtype: torch.dtype,
        scale_block_size: int = 32,
    ) -> torch.Tensor:
        """
        Dequantizes a packed MXFP4 tensor across dim0 (rowwise).

        Args:
            f4_data: Packed `uint8` (or `float4_e2m1fn_x2`) tensor of shape `(*, K // 2)`.
            e8m0_scales: `float8_e8m0fnu` or `uint8` scales of shape `(*, K // scale_block_size)`.
            out_dtype: Output dtype (`torch.bfloat16`, `torch.float16`, or `torch.float32`).
            scale_block_size: MX scaling block size (must be 32).
        """
        assert has_triton(), "needs triton"
        assert f4_data.is_contiguous(), "`f4_data` must be contiguous"
        assert e8m0_scales.is_contiguous(), "`e8m0_scales` must be contiguous"
        assert f4_data.dtype in (
            torch.uint8,
            torch.float4_e2m1fn_x2,
        ), f"f4_data must be uint8 or float4_e2m1fn_x2, got {f4_data.dtype}"
        assert scale_block_size == 32, (
            f"only scale_block_size == 32 is supported, got {scale_block_size}"
        )
        assert out_dtype in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ), f"unsupported out_dtype {out_dtype}"

        orig_shape = f4_data.shape
        out_shape = (*orig_shape[:-1], orig_shape[-1] * 2)
        f4_2d = f4_data.view(torch.uint8).reshape(-1, orig_shape[-1])
        scales_2d = e8m0_scales.view(torch.uint8).reshape(-1, e8m0_scales.shape[-1])
        n_rows, n_packed_cols = f4_2d.shape
        n_cols = n_packed_cols * 2
        assert scales_2d.shape == (n_rows, n_cols // scale_block_size), (
            f"expected scales shape {(n_rows, n_cols // scale_block_size)}, got {scales_2d.shape}"
        )

        out_buffer = torch.empty(
            (n_rows, n_cols), dtype=out_dtype, device=f4_data.device
        )
        if out_dtype == torch.bfloat16:
            out_dtype_tl = tl.bfloat16
        elif out_dtype == torch.float16:
            out_dtype_tl = tl.float16
        else:
            out_dtype_tl = tl.float32

        grid = lambda META: (
            triton.cdiv(n_rows, META["ROW_TILE_SIZE"]),
            triton.cdiv(n_cols, META["COL_TILE_SIZE"]),
        )
        wrap_triton(_dequant_mxfp4_kernel)[grid](
            f4_2d,
            scales_2d,
            out_buffer,
            n_rows,
            n_cols,
            SCALE_BLOCK_SIZE=scale_block_size,
            out_dtype=out_dtype_tl,
        )
        return out_buffer.reshape(out_shape)

else:

    def triton_to_mxfp8_dim1_reference(
        x_hp: torch.Tensor,
        block_size,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")

    def triton_mx_block_rearrange(scale_tensor: torch.Tensor) -> torch.Tensor:
        raise AssertionError("needs triton")

    def triton_mxfp8_dequant_dim0(
        e4m3_data: torch.Tensor,
        e8m0_scales: torch.Tensor,
        out_dtype: torch.dtype,
        inner_block_size=32,
    ) -> torch.Tensor:
        raise AssertionError("needs triton")

    def triton_to_mxfp4_dim0(
        x: torch.Tensor,
        inner_block_size: int = 32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")

    def triton_mxfp4_dequant_dim0(
        f4_data: torch.Tensor,
        e8m0_scales: torch.Tensor,
        out_dtype: torch.dtype,
        scale_block_size: int = 32,
    ) -> torch.Tensor:
        raise AssertionError("needs triton")


_IS_ROCM_BUILD = torch.version.hip is not None

# Defining the kernels checks only the build, so import makes no torch.cuda call.
# Whether this GPU can run them is checked on first use
# (`_triton_kernels_available_on_device`).
_triton_kernels_defined = has_triton_package() and (
    _is_cuda_build_at_least(12, 8) or _IS_ROCM_BUILD
)

if _triton_kernels_defined:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    IS_ROCM = tl.constexpr(_IS_ROCM_BUILD)

    @triton.jit
    def _calculate_reciprocal_scale(scale_e8m0_biased):
        """
        Helper function to calculate reciprocal scale from E8M0 biased exponent.
        """
        FP32_MANTISSA_BITS: tl.constexpr = 23

        # Handle special cases and normal values using nested tl.where
        descale_fp = tl.where(
            scale_e8m0_biased == 255,  # E8M0 NaN -> NaN
            float("nan"),
            tl.where(
                # The reciprocal of byte 254 (2^127) is the FP32 subnormal
                # 2^-127, which the exponent-only shift below cannot produce.
                scale_e8m0_biased == 254,
                2**-127,
                # Normal case: fast bit manipulation (254 - biased_exp) << 23.
                # Byte 0 (2^-127) needs no special case: it yields 254 << 23,
                # i.e. 2^127.
                ((254 - scale_e8m0_biased).to(tl.int32) << FP32_MANTISSA_BITS).to(
                    tl.float32, bitcast=True
                ),
            ),
        )

        return descale_fp

    @triton.jit
    def _triton_f32_to_e8m0_rceil(value):
        value_bits = value.to(tl.int32, bitcast=True)
        biased_exponent = (value_bits >> 23) & 0xFF
        mantissa = value_bits & 0x7FFFFF

        # Normal FP32 values round up when any mantissa bit is set. For FP32
        # subnormals, E8M0 byte 0 is 2^-127, so only values above that round to 1.
        needs_round_up = tl.where(
            biased_exponent == 0,
            mantissa > 0x400000,
            mantissa != 0,
        )
        e8m0_biased = biased_exponent + needs_round_up.to(tl.int32)
        return tl.where(biased_exponent != 0xFF, e8m0_biased, 0xFF).to(tl.uint8)

    @triton.jit
    def _triton_amax_nan_as_inf(x, axis):
        # A custom tl.reduce using tl.maximum(...,
        # propagate_nan=tl.PropagateNan.ALL) would express this directly, but
        # currently risks a Triton FP8-store miscompile:
        # https://github.com/triton-lang/triton/issues/11111
        # See also torchao/float8/_inductor_patch.py.
        x = tl.where(x == x, x, float("inf"))
        return tl.max(x, axis=axis)

    @triton.jit
    def _triton_calculate_scale_rceil(x, axis, USE_PTX: tl.constexpr):
        """
        Calculates and returns reciprocal scale using RCEIL rounding mode
        """
        # Find the maximum absolute value for each row
        max_abs = _triton_amax_nan_as_inf(x, axis)

        F8E4M3_MAX_RCP: tl.constexpr = 1.0 / 448.0

        # Calculate scale input
        scale_input = max_abs * F8E4M3_MAX_RCP

        if USE_PTX:
            # Use PTX instruction for normal values
            scale_e8m0_biased = tl.inline_asm_elementwise(
                asm="cvt.rp.ue8m0x2.f32 $0, 0.0, $1;",
                constraints="=h,r",
                args=[scale_input.to(tl.float32, bitcast=False)],
                dtype=tl.uint16,
                is_pure=True,
                pack=1,
            ).to(tl.uint8)
        else:
            scale_e8m0_biased = _triton_f32_to_e8m0_rceil(scale_input)

        descale_fp = _calculate_reciprocal_scale(scale_e8m0_biased)

        return descale_fp, scale_e8m0_biased

    @triton.jit
    def _triton_calculate_scale_floor(
        x,
        axis,
    ):
        # There is no good support for accessing globals from a jit'ed triton
        # function, so we redefine them here. Since this is prototype code which
        # we plan to remove after torch.compile catches up, this is fine.
        target_max_pow2 = 8
        e8m0_exponent_bias = 127
        fp32_mbits = 23
        fp32_exp_bias = 127

        # Find the maximum absolute value for each row
        max_abs = _triton_amax_nan_as_inf(x, axis)

        # Original floor implementation
        # Calculate the e8m0 scale by extracting the exponent (floor)
        max_abs = max_abs.to(tl.float32)
        max_abs_int32 = max_abs.to(tl.int32, bitcast=True)
        extracted_pow2 = ((max_abs_int32 >> fp32_mbits) & 0b11111111) - fp32_exp_bias
        extracted_pow2 = extracted_pow2 - target_max_pow2
        scale_e8m0_unbiased = extracted_pow2.to(tl.bfloat16)

        # Clamp to exponents that can be represented in e8m0
        # Add 1 to capture NaNs
        scale_e8m0_unbiased = tl.clamp(
            scale_e8m0_unbiased, -1 * e8m0_exponent_bias, e8m0_exponent_bias + 1
        )

        # Create the biased e8m0 representation and cast it to 8 bits
        scale_e8m0_biased = scale_e8m0_unbiased + e8m0_exponent_bias
        scale_e8m0_biased = tl.where(max_abs < float("inf"), scale_e8m0_biased, 255)
        scale_e8m0_biased = scale_e8m0_biased.to(tl.uint8)

        # Calculate reciprocal scale using helper function for consistency with RCEIL
        descale_fp = _calculate_reciprocal_scale(scale_e8m0_biased)

        return descale_fp, scale_e8m0_biased

    @triton.autotune(
        configs=_get_mxfp8_quant_autotune_configs(),
        key=["n_cols", "INNER_BLOCK_SIZE"],
    )
    @triton.jit
    def to_mxfp8_dim1_kernel(
        x_ptr,  # pointer to input tensor
        output_col_major_ptr,  # pointer to column-major output tensor (column-normalized)
        col_scale_ptr,  # pointer to store scales
        n_rows,  # number of rows in the tensor
        n_cols,  # number of columns in the tensor
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
        INNER_BLOCK_SIZE: tl.constexpr,  # should be 32 for MX
        SCALING_MODE: tl.constexpr,
    ):
        """
        Example tiling for n_rows==8, n_cols=8, ROW_TILE_SIZE=4, COL_TILE_SIZE=4, INNER_BLOCK_SIZE=2,
        pid_row=0, pid_col=0:

        Input (row-major)

        cols      0  1  2  3  4  5  6  7
        --------------------------------
        rows 0 |  0  1  2  3
             1 |  8  9 10 11
             2 | 16 17 18 19
             3 | 24 25 26 27
             4 |
             5 |
             6 |
             7 |

        Output (row-major of transpose), ids are from input

        cols      0  1  2  3  4  5  6  7
        --------------------------------
        rows 0 |  0  8 16 24
             1 |  1  9 17 25
             2 |  2 10 18 26
             3 |  3 11 19 27
             4 |
             5 |
             6 |
             7 |

        Output (scales), s(0, 8) means the scale used to cast elements 0 and 8

        rows           0          1  ...      4  ...       31
        ------------------------------------------------------
                  s(0, 8)  s(16, 24) ... s(1, 9) ... s(19, 27)
        """

        BLOCKS_PER_ROW_TILE: tl.constexpr = ROW_TILE_SIZE // INNER_BLOCK_SIZE

        # Get program ID
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)

        # Calculate starting row and column for this tile
        start_row = pid_row * ROW_TILE_SIZE
        start_col = pid_col * COL_TILE_SIZE

        # Create offsets for the block
        row_offsets = tl.arange(0, ROW_TILE_SIZE)
        col_offsets = tl.arange(0, COL_TILE_SIZE)

        # Compute global row/col positions
        rows = start_row + row_offsets[:, None]  # Convert to 2D for proper broadcasting
        cols = start_col + col_offsets[None, :]

        # Create masks for out-of-bounds accesses
        row_mask = rows < n_rows
        col_mask = cols < n_cols
        mask = row_mask & col_mask

        # Compute memory offsets for row-major layout (rows, cols)
        row_major_offsets = rows.to(tl.int64) * n_cols + cols

        # Compute memory offsets for column-major layout (cols, rows)
        col_major_offsets = cols.to(tl.int64) * n_rows + rows

        # Load the entire block in a single operation
        # shape: (ROW_TILE_SIZE, COL_TILE_SIZE)
        x_block = tl.load(x_ptr + row_major_offsets, mask=mask)

        # Transpose dim0 and dim1
        # shape: (COL_TILE_SIZE, ROW_TILE_SIZE)
        x_block_t = tl.trans(x_block)

        # Reshape to inner tile size
        # shape: (COL_TILE_SIZE, ROW_TILE_SIZE) -> (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, INNER_BLOCK_SIZE)
        x_block_t_r = x_block_t.reshape(
            COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, INNER_BLOCK_SIZE
        )

        # Calculate the absolute values of elements in the block
        x_block_abs_t_r = tl.abs(x_block_t_r)

        # Find the maximum absolute value for each column
        # shape: (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE,)
        if SCALING_MODE == "rceil":
            col_rcp_scale_fp32, col_scale_e8m0_r = _triton_calculate_scale_rceil(
                x_block_abs_t_r,
                axis=1,
                USE_PTX=not IS_ROCM,
            )
        else:
            tl.static_assert(SCALING_MODE == "floor")
            col_rcp_scale_fp32, col_scale_e8m0_r = _triton_calculate_scale_floor(
                x_block_abs_t_r,
                axis=1,
            )

        # Divide each column by scale
        # Broadcasting col_scale to match x_block's shape
        # x_block_t_r shape (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, INNER_BLOCK_SIZE)
        # col_scale shape (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE,) -> (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE, 1)
        col_normalized_t_r = x_block_t_r * col_rcp_scale_fp32[:, None]

        # Reshape back to original tile size
        col_normalized_t = tl.reshape(col_normalized_t_r, COL_TILE_SIZE, ROW_TILE_SIZE)

        # Undo the transpose
        col_normalized = tl.trans(col_normalized_t)

        # Quantize to float8
        col_normalized = col_normalized.to(tl.float8e4nv)

        # Store the column-normalized result in column-major format
        # TODO(future): this mask is for row-major likely need to transpose it for col-major
        tl.store(output_col_major_ptr + col_major_offsets, col_normalized, mask=mask)

        # shape: (COL_TILE_SIZE * BLOCKS_PER_ROW_TILE,) -> (COL_TILE_SIZE, BLOCKS_PER_ROW_TILE)
        # x_block_t_r is row-major, so flat index i = c * BLOCKS_PER_ROW_TILE + b.
        col_scale_e8m0 = col_scale_e8m0_r.reshape(COL_TILE_SIZE, BLOCKS_PER_ROW_TILE)

        # Scale tensor is (n_cols, n_rows // INNER_BLOCK_SIZE). The scale for
        # column c and block b lives at c * scales_per_col + b. Index directly
        # so this stays correct when ROW_TILE_SIZE does not divide n_rows.
        scales_per_col = n_rows // INNER_BLOCK_SIZE
        scale_col_indices = start_col + tl.arange(0, COL_TILE_SIZE)[:, None]
        scale_block_indices = (
            pid_row * BLOCKS_PER_ROW_TILE + tl.arange(0, BLOCKS_PER_ROW_TILE)[None, :]
        )
        scale_offsets = (
            scale_col_indices.to(tl.int64) * scales_per_col + scale_block_indices
        )
        scale_mask = (scale_col_indices < n_cols) & (
            scale_block_indices < scales_per_col
        )
        tl.store(col_scale_ptr + scale_offsets, col_scale_e8m0, mask=scale_mask)

    @triton.autotune(
        configs=_get_mxfp8_quant_autotune_configs(),
        key=["n_cols", "SCALE_BLOCK_SIZE"],
    )
    @triton.jit
    def to_mxfp8_dim0_kernel(
        x_ptr,
        output_ptr,
        scale_ptr,
        n_rows,
        n_cols,
        ROW_TILE_SIZE: tl.constexpr,
        COL_TILE_SIZE: tl.constexpr,
        SCALE_BLOCK_SIZE: tl.constexpr,  # should be 32 for MX
        SCALING_MODE: tl.constexpr,
    ):
        """
        Quantizes a high precision tensor to mxfp8 rowwise (1x32 scaling granularity).
        """

        SCALE_BLOCKS_PER_COL_TILE: tl.constexpr = COL_TILE_SIZE // SCALE_BLOCK_SIZE

        # Get program ID
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)

        start_row = pid_row * ROW_TILE_SIZE
        start_col = pid_col * COL_TILE_SIZE
        row_offs = start_row + tl.arange(0, ROW_TILE_SIZE)[:, None]
        col_offs = start_col + tl.arange(0, COL_TILE_SIZE)[None, :]

        # Compute memory offsets for row-major layout (rows, cols)
        row_major_offsets = (
            row_offs.to(tl.int64) * n_cols + col_offs
        )  # use int64 to prevent overlow on large tensors

        # Load the entire block in a single operation
        # shape: (ROW_TILE_SIZE, COL_TILE_SIZE)
        mask = (row_offs < n_rows) & (col_offs < n_cols)
        x_block = tl.load(x_ptr + row_major_offsets, mask=mask)

        # Reshape to inner tile size for rowwise scaling
        # shape: (ROW_TILE_SIZE, COL_TILE_SIZE) -> (ROW_TILE_SIZE * BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE)
        x_block_r = x_block.reshape(
            ROW_TILE_SIZE * SCALE_BLOCKS_PER_COL_TILE, SCALE_BLOCK_SIZE
        )

        # Calculate the absolute values of elements in the block
        x_block_abs_r = tl.abs(x_block_r)

        # Calcculate the reciprocal fp32 scale (for quantization) and the e8m0 scale (for GEMM)
        if SCALING_MODE == "rceil":
            descale_fp32_r, scale_e8m0_r = _triton_calculate_scale_rceil(
                x_block_abs_r,
                axis=1,
                USE_PTX=not IS_ROCM,
            )
        else:
            tl.static_assert(SCALING_MODE == "floor")
            descale_fp32_r, scale_e8m0_r = _triton_calculate_scale_floor(
                x_block_abs_r,
                axis=1,
            )

        # Both modes use multiplication now
        descale_broadcast = descale_fp32_r[:, None]
        scaled_data_r = x_block_r * descale_broadcast

        # Reshape back to original tile size
        e4m3_data_2d = tl.reshape(scaled_data_r, ROW_TILE_SIZE, COL_TILE_SIZE).to(
            tl.float8e4nv
        )

        # Store the row-normalized result in row-major format
        tl.store(output_ptr + row_major_offsets, e4m3_data_2d, mask=mask)

        # Store e8m0 scales
        scales_per_row = n_cols // SCALE_BLOCK_SIZE

        # Calculate scale storage offsets and mask
        scale_row_indices = (
            pid_row * ROW_TILE_SIZE + tl.arange(0, ROW_TILE_SIZE)[:, None]
        )
        scale_col_indices = (
            pid_col * SCALE_BLOCKS_PER_COL_TILE
            + tl.arange(0, SCALE_BLOCKS_PER_COL_TILE)[None, :]
        )
        scale_offsets = scale_row_indices * scales_per_row + scale_col_indices
        scale_mask = (scale_row_indices < n_rows) & (scale_col_indices < scales_per_row)

        # Reshape scale values to 2D and store
        scale_e8m0_2d = scale_e8m0_r.reshape(ROW_TILE_SIZE, SCALE_BLOCKS_PER_COL_TILE)
        tl.store(scale_ptr + scale_offsets, scale_e8m0_2d, mask=scale_mask)

    @triton_op("torchao::triton_to_mxfp8_dim0", mutates_args={})
    def triton_to_mxfp8_dim0(
        x: torch.Tensor,
        inner_block_size: int = 32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Input:
        * `x` - input tensor, in row major memory layout
        * `inner_block_size` - size of tiles to scale across, default is 32 for MX recipes
        * `scaling_mode` - floor or rceil

        Output:
        * `output`: the `float8_e4m3fn` values of `x` cast to mxfp8 across dim0 (rowwise)
        * `scale`: the `e8m0` values of `x_scale` used to cast `x` to mxfp8 across dim0
        """
        if not _triton_kernels_available_on_device():
            raise AssertionError("needs triton")
        assert x.is_contiguous(), "`x` must be contiguous"
        assert inner_block_size <= 32, "inner_block_size must be <= 32"
        assert x.dtype == torch.bfloat16, (
            f"only bfloat16 inputs are supported, got {x.dtype}"
        )
        assert scaling_mode in (
            "floor",
            "rceil",
        ), "only floor and rceil scaling modes are supported"

        # Reshape tensor to 2d if necessary and get shape
        x_orig_shape = x.shape
        x = x.reshape(-1, x.shape[-1])
        n_rows, n_cols = x.shape

        assert n_cols % inner_block_size == 0, (
            "columns must be divisible by inner block size"
        )

        # Create output tensors
        output = torch.empty(
            (n_rows, n_cols), dtype=torch.float8_e4m3fn, device=x.device
        )

        # Create scale tensors for rowwise scaling
        scale = torch.empty(
            (n_rows, n_cols // inner_block_size),
            dtype=torch.uint8,
            device=x.device,
        )

        # Calculate grid dimensions based on tile size
        grid = lambda META: (
            triton.cdiv(n_rows, META["ROW_TILE_SIZE"]),
            triton.cdiv(n_cols, META["COL_TILE_SIZE"]),
        )

        # Launch the kernel
        wrap_triton(to_mxfp8_dim0_kernel)[grid](
            x_ptr=x,
            output_ptr=output,
            scale_ptr=scale,
            n_rows=n_rows,
            n_cols=n_cols,
            SCALE_BLOCK_SIZE=inner_block_size,
            SCALING_MODE=scaling_mode.lower(),
        )

        # Reshape output back to original shape
        output = output.reshape(x_orig_shape)
        scale = scale.reshape(*x_orig_shape[:-1], scale.shape[-1])

        return (
            output,
            scale.view(torch.float8_e8m0fnu),
        )

    @triton_op("torchao::triton_to_mxfp8_dim1", mutates_args={})
    def triton_to_mxfp8_dim1(
        x: torch.Tensor, inner_block_size: int = 32, scaling_mode: str = "rceil"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Input:
        * `x` - input tensor, in row major memory layout
        * `inner_block_size` - size of tiles to scale across, default is 32 for MX recipes

        Output:
        * `output_col_major`: the `float8_e4m3fn` values of `x` cast to mxfp8 across dim1
        * `col_scale`: the `e8m0` values of `x_scale` used to cast `x` to mxfp8 across dim1
        """
        if not _triton_kernels_available_on_device():
            raise AssertionError("needs triton")
        assert x.is_contiguous(), "`x` must be contiguous"
        assert inner_block_size <= 32

        # Get tensor shape
        n_rows, n_cols = x.shape

        # Masking of loads and stores is not well tested yet, so for now enforce
        # shapes which do not need masking. Note that this condition depends on max values of
        # ROW_TILE_SIZE and COL_TILE_SIZE, which are autotuned above.
        # TODO(future): implement and test masking and remove this restriction
        max_row_tile_size = 128
        max_col_tile_size = 128
        assert n_rows % max_row_tile_size == 0, "unsupported"
        assert n_cols % max_col_tile_size == 0, "unsupported"

        # Create output tensors
        output_col_major = torch.empty(
            (n_cols, n_rows), dtype=torch.float8_e4m3fn, device=x.device
        )

        # Create scale tensors
        col_scale = torch.empty(
            (n_cols, n_rows // inner_block_size, 1),
            dtype=torch.uint8,
            device=x.device,
        )

        # Calculate grid dimensions based on tile size
        grid = lambda META: (
            triton.cdiv(n_rows, META["ROW_TILE_SIZE"]),
            triton.cdiv(n_cols, META["COL_TILE_SIZE"]),
        )

        # Launch the kernel
        wrap_triton(to_mxfp8_dim1_kernel)[grid](
            x_ptr=x,
            output_col_major_ptr=output_col_major,
            col_scale_ptr=col_scale,
            n_rows=n_rows,
            n_cols=n_cols,
            INNER_BLOCK_SIZE=inner_block_size,
            SCALING_MODE=scaling_mode,
        )

        return (
            output_col_major.t(),
            col_scale.view(torch.float8_e8m0fnu).squeeze(-1),
        )

    @register_sharding(torch.ops.torchao.triton_to_mxfp8_dim0.default)
    def custom_triton_to_mxfp8_dim0_sharding(x, inner_block_size=32):
        replicate = ([Replicate(), Replicate()], [Replicate(), None])
        shard_dim0 = ([Shard(0), Shard(0)], [Shard(0), None])
        shard_dim1 = ([Shard(1), Shard(1)], [Shard(1), None])
        acceptable_shardings = [replicate, shard_dim0, shard_dim1]
        return acceptable_shardings

    @register_sharding(torch.ops.torchao.triton_to_mxfp8_dim1.default)
    def custom_triton_to_mxfp8_dim1_sharding(x, inner_block_size=32):
        replicate = ([Replicate(), Replicate()], [Replicate(), None])
        # Note that the data is returned transposed, which is why
        # we flip the sharding dim below
        shard_dim0 = ([Shard(1), Shard(1)], [Shard(0), None])
        shard_dim1 = ([Shard(0), Shard(0)], [Shard(1), None])
        acceptable_shardings = [replicate, shard_dim0, shard_dim1]
        return acceptable_shardings

else:

    def triton_to_mxfp8_dim0(
        x: torch.Tensor,
        inner_block_size=32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")

    def triton_to_mxfp8_dim1(
        x,
        inner_block_size=32,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")


_MXFP8_CUDA_UNAVAILABLE_MSG = "`mxfp8_quantize_cuda` needs (1) torch 2.8+ and (2) torchao built from source on a machine with CUDA capability 10.0+. Please see https://github.com/pytorch/ao/issues/2932 for more details."

# Same split as `_triton_kernels_defined`: the device is checked on first use
# (`_mxfp8_cuda_kernels_available_on_device`).
_mxfp8_cuda_kernels_defined = _is_cuda_build_at_least(12, 8)

if _mxfp8_cuda_kernels_defined:
    lib = torch.library.Library("torchao", "FRAGMENT")
    lib.define(
        "mxfp8_quantize(Tensor input, bool rowwise, bool colwise, int scale_dim_x, int scale_dim_y, str fp8_format, str scaling_mode) -> (Tensor, Tensor, Tensor, Tensor)",
        tags=[torch._C.Tag.needs_fixed_stride_order],
    )

    def mxfp8_quantize_cuda(
        x: torch.Tensor,
        rowwise: bool = False,
        colwise: bool = True,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantizes a 2D tensor to MXFP8 format using CUDA kernels.

        This is a high-level wrapper that calls the underlying CUDA kernel via
        torch.ops.torchao.mxfp8_quantize.

        Args:
            x: Input tensor to be quantized. Must be 2D with shape (rows, cols).
            rowwise: If True, compute rowwise scales.
            colwise: If True, compute colwise scales.
            scaling_mode: Scaling mode for quantization. Defaults to "floor".

        Returns:
            Tuple of (output_rowwise, output_colwise, scales_rowwise, scales_colwise)
        """
        if not _mxfp8_cuda_kernels_available_on_device():
            raise NotImplementedError(_MXFP8_CUDA_UNAVAILABLE_MSG)
        # Input shape must be 2D.
        assert x.ndim == 2
        rows, cols = x.shape
        assert rowwise or colwise, "at least one output orientation is required"

        # Block size must be a multiple of 32.
        block_size = 32
        assert rows % block_size == 0, "rows must be a multiple of 32"
        assert cols % block_size == 0, "cols must be a multiple of 32"

        # These dimensions independently select 1x32 rowwise groups and 32x1
        # colwise groups. Setting both to 32 fuses the two orientations in one
        # kernel; it does not change either scale granularity to 32x32.
        scale_dim_x = block_size if rowwise else 1
        scale_dim_y = block_size if colwise else 1
        fp8_format = "e4m3"
        output_rowwise, output_colwise, scales_rowwise, scales_colwise = (
            torch.ops.torchao.mxfp8_quantize.default(
                x,
                rowwise,
                colwise,
                scale_dim_x,
                scale_dim_y,
                fp8_format,
                scaling_mode,
            )
        )
        return output_rowwise, output_colwise, scales_rowwise, scales_colwise

    @torch.library.register_fake("torchao::mxfp8_quantize")
    def _fake_mxfp8_quantize(
        x: torch.Tensor,
        rowwise: bool,
        colwise: bool,
        scale_dim_x: int,
        scale_dim_y: int,
        fp8_format: str,
        scaling_mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fake/meta implementation for mxfp8_quantize."""
        assert x.ndim == 2
        rows, cols = x.shape
        num_row_blocks = rows // scale_dim_y if colwise else 0
        num_col_blocks = cols // scale_dim_x if rowwise else 0

        # rowwise
        if rowwise:
            output_rowwise = x.new_empty(rows, cols, dtype=torch.float8_e4m3fn)
            scales_rowwise = x.new_empty(
                rows, num_col_blocks, dtype=torch.float8_e8m0fnu
            )
        else:
            output_rowwise = x.new_empty(0, dtype=torch.float8_e4m3fn)
            scales_rowwise = x.new_empty(0, dtype=torch.float8_e8m0fnu)

        # colwise
        if colwise:
            # column major
            output_colwise = torch.empty_strided(
                (rows, cols), (1, rows), dtype=torch.float8_e4m3fn, device=x.device
            )

            # colwise scales are written in column-major format to avoid uncoalesced global memory accesses
            scales_colwise = torch.empty_strided(
                (cols, num_row_blocks),
                (1, cols),
                dtype=torch.float8_e8m0fnu,
                device=x.device,
            )
        else:
            output_colwise = x.new_empty(0, dtype=torch.float8_e4m3fn)
            scales_colwise = x.new_empty(0, dtype=torch.float8_e8m0fnu)

        return output_rowwise, output_colwise, scales_rowwise, scales_colwise

    @register_sharding(torch.ops.torchao.mxfp8_quantize.default)
    def custom_mxfp8_quantize_cuda_dim1_sharding(
        x: torch.Tensor,
        rowwise: bool,
        colwise: bool,
        scale_dim_x: int,
        scale_dim_y: int,
        fp8_format: str,
        scaling_mode: str,
    ):
        # Op returns 4 tensors:
        # (output_rowwise, output_colwise, scales_rowwise, scales_colwise).
        # The rowwise tensors have shapes (rows, cols) and
        # (rows, num_col_blocks); the colwise tensors have shapes (rows, cols)
        # and (cols, num_row_blocks). Disabled orientations return empty
        # tensors, which must remain replicated because they cannot be sharded.
        #
        # Format: (output_placements, input_placements)
        # Input placements: one per arg (x=Tensor, then 6 non-tensor args=None)
        # Output placements: one per output tensor (4 total)

        non_tensor_args = [None, None, None, None, None, None]

        # When input is replicated, all outputs are replicated.
        rule_replicated = (
            [Replicate(), Replicate(), Replicate(), Replicate()],
            [Replicate()] + non_tensor_args,
        )

        # When input is sharded along dim 0 (rows), both quantized outputs and
        # rowwise scales are sharded along their row dimension. Colwise scales
        # track input rows through num_row_blocks, their second dimension.
        rule_shard_dim0 = (
            [
                Shard(0) if rowwise else Replicate(),
                Shard(0) if colwise else Replicate(),
                Shard(0) if rowwise else Replicate(),
                Shard(1) if colwise else Replicate(),
            ],
            [Shard(0)] + non_tensor_args,
        )

        # When input is sharded along dim 1 (cols), both quantized outputs are
        # sharded along their column dimension. Rowwise scales track input
        # columns through num_col_blocks (dim 1), while columns are dim 0 of
        # the colwise scales.
        rule_shard_dim1 = (
            [
                Shard(1) if rowwise else Replicate(),
                Shard(1) if colwise else Replicate(),
                Shard(1) if rowwise else Replicate(),
                Shard(0) if colwise else Replicate(),
            ],
            [Shard(1)] + non_tensor_args,
        )

        return [rule_replicated, rule_shard_dim0, rule_shard_dim1]

else:

    def mxfp8_quantize_cuda(
        x: torch.Tensor,
        rowwise: bool = False,
        colwise: bool = True,
        scaling_mode: str = "rceil",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError(_MXFP8_CUDA_UNAVAILABLE_MSG)


_mslk_available = importlib.util.find_spec("mslk") is not None


def mslk_quantize_nvfp4(
    x: torch.Tensor, per_tensor_scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor to NVFP4 using the MSLK triton kernel.

    Args:
        x: Input tensor to quantize.
        per_tensor_scale: Optional per-tensor scale (TorchAO convention: amax / (F8E4M3_MAX * F4_E2M1_MAX)).
            If None, the global scale is not applied (single-level block-wise scaling only).

    Returns:
        Tuple of (blockwise_scales, quantized_data_uint8) matching TorchAO's convention.
    """
    mslk_global_scale = (
        per_tensor_scale.reciprocal() if per_tensor_scale is not None else None
    )
    return _mslk_quantize_nvfp4_custom_op(x, mslk_global_scale)


@torch.library.custom_op("ao::mslk_quantize_nvfp4", mutates_args=())
def _mslk_quantize_nvfp4_custom_op(
    x: torch.Tensor, global_scale: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inner custom op for MSLK NVFP4 quantization.

    Args:
        x: Input tensor to quantize.
        global_scale: Optional global scale in MSLK convention (1.0 / per_tensor_scale).
            If None, the global scale is not applied (treated as 1.0).

    Returns:
        Tuple of (blockwise_scales, quantized_data_uint8) matching TorchAO's convention.
    """
    assert _mslk_available, (
        "mslk is required for NVFP4 triton quantization. "
        "Install from https://github.com/meta-pytorch/MSLK"
    )
    from mslk.quantize.triton.fp4_quantize import (
        triton_quantize_nvfp4 as _mslk_triton_quantize_nvfp4,
    )

    if global_scale is None:
        assert is_mslk_version_at_least("1.1.0"), (
            "Optional global_scale support requires MSLK >= 1.1.0, "
            "Please upgrade MSLK: https://github.com/pytorch/MSLK"
        )

    data_lp, blockwise_scales = _mslk_triton_quantize_nvfp4(x, global_scale)
    return blockwise_scales, data_lp.view(torch.uint8)


@_mslk_quantize_nvfp4_custom_op.register_fake
def _(x, global_scale=None):
    # Mirror the reshape logic from the real MSLK kernel
    orig_leading_dims, orig_N = x.shape[:-2], x.shape[-1]
    x_2d = x.reshape(-1, orig_N)
    M, N = x_2d.shape

    num_scales = N // 16
    n_row_blocks = triton.cdiv(M, 128)
    n_col_blocks = triton.cdiv(num_scales, 4)
    padded_rows = n_row_blocks * 128
    padded_cols = n_col_blocks * 4

    scales = x.new_empty(padded_rows, padded_cols, dtype=torch.float8_e4m3fn)
    xq = x.new_empty(M, N // 2, dtype=torch.uint8)

    # Reshape back to match original leading dims
    scales = scales.view(*orig_leading_dims, -1, padded_cols)
    xq = xq.view(*orig_leading_dims, -1, N // 2)
    return scales, xq


def mslk_calculate_group_max(x: torch.Tensor, m_sizes: torch.Tensor) -> torch.Tensor:
    """Compute per-expert activation global scale (encoding convention).

    Args:
        x: [M, K] concatenated activation tensor (bf16/fp16).
        m_sizes: [E] int64 tensor of rows per expert.

    Returns:
        Per-expert global scale in encoding convention (448 * FP4_MAX / amax),
        shape [E], dtype float32.
    """
    return _mslk_calculate_group_max_custom_op(x, m_sizes)


@torch.library.custom_op("ao::mslk_calculate_group_max", mutates_args=())
def _mslk_calculate_group_max_custom_op(
    x: torch.Tensor, m_sizes: torch.Tensor
) -> torch.Tensor:
    assert _mslk_available, (
        "mslk is required for calculate_group_max. "
        "Install from https://github.com/meta-pytorch/MSLK"
    )
    from mslk.quantize.triton.fp4_quantize import calculate_group_max

    global_scale, _ = calculate_group_max(x, m_sizes)
    return global_scale


@_mslk_calculate_group_max_custom_op.register_fake
def _(x, m_sizes):
    E = m_sizes.shape[0]
    return x.new_empty(E, dtype=torch.float32)


def mslk_quantize_nvfp4_stacked(
    m_sizes: torch.Tensor,
    x: torch.Tensor,
    global_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize concatenated MoE activations to NVFP4 with per-expert global scales.

    Args:
        m_sizes: [E] int64 tensor of rows per expert.
        x: [M, K] concatenated activation tensor (bf16/fp16).
        global_scale: [E] fp32 per-expert global scales in encoding convention.

    Returns:
        Tuple of (xq, scale):
            xq: [M, K//2] float4_e2m1fn_x2 packed FP4 data.
            scale: Padded+swizzled float8_e4m3fn block scales.
    """
    return _mslk_quantize_nvfp4_stacked_custom_op(m_sizes, x, global_scale)


@torch.library.custom_op("ao::mslk_quantize_nvfp4_stacked", mutates_args=())
def _mslk_quantize_nvfp4_stacked_custom_op(
    m_sizes: torch.Tensor,
    x: torch.Tensor,
    global_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert _mslk_available, (
        "mslk is required for nvfp4_quantize_stacked. "
        "Install from https://github.com/meta-pytorch/MSLK"
    )
    from mslk.quantize.triton.fp4_quantize import nvfp4_quantize_stacked

    xq, scale = nvfp4_quantize_stacked(m_sizes, x, global_scale)
    return xq, scale


@_mslk_quantize_nvfp4_stacked_custom_op.register_fake
def _(m_sizes, x, global_scale):
    M, K = x.shape[0], x.shape[1]
    num_segments = m_sizes.shape[0]
    # Upper-bound on padded total rows (each segment can add at most 127 padding rows)
    padded_total_M_ub = M + num_segments * 127
    num_scales_per_row = K // 16
    n_col_blocks = triton.cdiv(num_scales_per_row, 4)
    padded_cols = n_col_blocks * 4
    xq = x.new_empty(M, K // 2, dtype=torch.float4_e2m1fn_x2)
    scale = x.new_empty(padded_total_M_ub, padded_cols, dtype=torch.float8_e4m3fn)
    return xq, scale


# ---------------------------------------------------------------------------
# Standalone mxfp8 32x32 cast: one e8m0 (RCEIL, power-of-two) scale per 32x32 block.
#
# This is a self-contained Triton kernel (not wired into MXTensor / to_mx / any config). It
# mirrors torchao's `to_mx(..., ScaleCalculationMode.RCEIL)` but with a square 32x32 block
# instead of a 1x32 / 32x1 block: `descale = amax / f8e4m3_max` is rounded UP to the next
# power-of-two e8m0 exponent, and the cast multiplies the data by the fp32 reciprocal of that
# e8m0 scale before casting to float8_e4m3fn.
# ---------------------------------------------------------------------------
if _triton_kernels_defined:
    # Reuses the e8m0 RCEIL helper `_triton_calculate_scale_rceil` defined in the
    # `_triton_kernels_defined` block above (`USE_PTX` selects the hardware
    # `cvt.rp.ue8m0x2.f32` path on Blackwell / NVIDIA and the bit-math path on ROCm). Sharing
    # that helper keeps this kernel byte-for-byte consistent with the other mxfp8 casts, so it
    # is defined under the same `_triton_kernels_defined` gate as they are.

    _MXFP8_32X32_DIM_KM_CONFIGS = [
        triton.Config({"BN": bn, "RB": rb}, num_warps=w)
        for rb in (1, 2, 4)
        for bn in (32, 64, 128)
        for w in (1, 2, 4)
    ]

    @triton.autotune(configs=_MXFP8_32X32_DIM_KM_CONFIGS, key=["M", "N"])
    @triton.jit
    def _mxfp8_32x32_qdata_dim01_scale_swizzle_kernel(
        x_ptr,
        yk_ptr,
        sk_ptr,
        sm_ptr,
        M,
        N,
        sxm,
        sxn,
        sykm,
        sykn,
        NCB_K,
        NCB_M,
        BN: tl.constexpr,
        RB: tl.constexpr,
    ):
        BM: tl.constexpr = RB * 32  # rows in the tile
        CB: tl.constexpr = BN // 32  # 32-col blocks in the tile
        pid_m = tl.program_id(0)  # row-block group (BM rows), over Mpad
        pid_n = tl.program_id(1)  # col group (BN cols), over Npad
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        m_real = offs_m < M
        n_real = offs_n < N
        x = tl.load(
            x_ptr + offs_m[:, None] * sxm + offs_n[None, :] * sxn,
            mask=m_real[:, None] & n_real[None, :],
            other=0.0,
        ).to(tl.float32)  # (BM, BN); padded rows/cols read as 0
        # one scale per 32x32 block: reshape (RB, 32, CB, 32); reduce the within-block 32-row axis
        # first, then let the helper reduce the within-block 32-col axis (max is associative).
        xr = tl.reshape(x, (RB, 32, CB, 32))
        partial = tl.max(tl.abs(xr), axis=1)  # (RB, CB, 32)
        rcp, b = _triton_calculate_scale_rceil(
            partial, axis=2, USE_PTX=not IS_ROCM
        )  # both (RB, CB); b is uint8
        q = tl.reshape((xr * rcp[:, None, :, None]).to(tl.float8e4nv), (BM, BN))
        # dim-K store: qdata (M, N) as-is. No dim-M qdata store -- on Blackwell _scaled_mm takes the
        # second operand row-major, so the dim-M frame reuses this qdata (transposed) and only needs
        # its own swizzled scale below.
        tl.store(
            yk_ptr + offs_m[:, None] * sykm + offs_n[None, :] * sykn,
            q,
            mask=m_real[:, None] & n_real[None, :],
        )
        # swizzled sk store: scale (M, N//32), block scale expanded over its 32 rows -> (BM, CB).
        b_exp_k = tl.reshape(tl.broadcast_to(b[:, None, :], (RB, 32, CB)), (BM, CB))
        row_k = offs_m[:, None]  # (BM, 1)
        col_k = (pid_n * CB + tl.arange(0, CB))[None, :]  # (1, CB)
        r128k = row_k % 128
        flat_k = (((row_k // 128) * NCB_K + col_k // 4) * 32 + r128k % 32) * 16 + (
            r128k // 32 * 4 + col_k % 4
        )
        real_k = m_real[:, None] & (col_k < (N // 32))
        tl.store(sk_ptr + flat_k, tl.where(real_k, b_exp_k, 0))
        # swizzled sm store: scale (N, M//32) transposed, block scale expanded over 32 cols.
        b_exp_m = tl.reshape(tl.broadcast_to(b[:, :, None], (RB, CB, 32)), (RB, BN))
        row_m = offs_n[None, :]  # (1, BN)
        col_m = (pid_m * RB + tl.arange(0, RB))[:, None]  # (RB, 1)
        r128m = row_m % 128
        flat_m = (((row_m // 128) * NCB_M + col_m // 4) * 32 + r128m % 32) * 16 + (
            r128m // 32 * 4 + col_m % 4
        )
        real_m = (offs_n[None, :] < N) & (col_m < (M // 32))
        tl.store(sm_ptr + flat_m, tl.where(real_m, b_exp_m, 0))

    @triton_op(
        "torchao::triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale",
        mutates_args={},
    )
    def triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Standalone mxfp8 32x32 cast emitting one dim0 (dim-K) qdata plus BOTH swizzled scales
        (dim0/dim-K and dim1/dim-M) in one pass, WITHOUT any transposed (dim-M) qdata. The block
        is square, so quant and the single per-block e8m0 scale are shared between the two frames.
        On Blackwell ``torch._scaled_mm`` accepts the second operand row-major, so the dim-M frame
        reuses the single qdata (transposed) and contributes only its swizzled scale -- dropping
        the transposed-qdata write is the whole point.

        Args:
            x: contiguous 2D tensor with ``M % 32 == 0`` and ``N % 32 == 0``.

        Returns:
            ``(qk, sk, sm)`` where ``qk`` is float8_e4m3fn ``(M, N)`` (dim0/dim-K qdata) and
            ``sk`` / ``sm`` are float8_e8m0fnu swizzled scales in the blocked 4D grid: ``sk`` is the
            dim0/dim-K scale (per-block scale expanded over rows to ``(M, N//32)``) and ``sm`` is the
            dim1/dim-M scale (expanded over cols, transposed to ``(N, M//32)``, i.e. for ``qk``
            transposed to ``(N, M)``).

        Standalone custom op; not used by MXTensor.
        """
        if not _triton_kernels_available_on_device():
            raise AssertionError("needs triton")
        assert x.is_contiguous() and x.dim() == 2
        M, N = x.shape
        assert M % 32 == 0 and N % 32 == 0, (
            "mxfp8_32x32_swizzle_dim0_qdata_dim01_scale kernel needs M%32==0 and N%32==0"
        )
        yk = torch.empty_like(x, dtype=torch.float8_e4m3fn)  # (M, N)
        nrb_k = (M + 127) // 128
        nrb_m = (N + 127) // 128
        ncb_k = ((N // 32) + 3) // 4
        ncb_m = ((M // 32) + 3) // 4
        # torch.empty (not zeros): the kernel writes every slot of both padded grids itself.
        sk = torch.empty(nrb_k, ncb_k, 32, 16, dtype=torch.uint8, device=x.device)
        sm = torch.empty(nrb_m, ncb_m, 32, 16, dtype=torch.uint8, device=x.device)
        mpad = nrb_k * 128
        npad = nrb_m * 128
        grid = lambda meta: (  # noqa: E731
            triton.cdiv(mpad, meta["RB"] * 32),
            triton.cdiv(npad, meta["BN"]),
        )
        wrap_triton(_mxfp8_32x32_qdata_dim01_scale_swizzle_kernel)[grid](
            x,
            yk,
            sk,
            sm,
            M,
            N,
            x.stride(0),
            x.stride(1),
            yk.stride(0),
            yk.stride(1),
            ncb_k,
            ncb_m,
        )
        return (
            yk,
            sk.view(torch.float8_e8m0fnu),
            sm.view(torch.float8_e8m0fnu),
        )

else:

    def triton_to_mxfp8_32x32_swizzle_dim0_qdata_dim01_scale(
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raise AssertionError("needs triton")


@_lazy_device_check
def _triton_kernels_available_on_device() -> bool:
    return (
        has_triton()
        and torch.cuda.is_available()
        and (is_sm_at_least_100() and is_cuda_version_at_least(12, 8))
        or (is_ROCM() and is_MI350())
    )


@_lazy_device_check
def _mxfp8_cuda_kernels_available_on_device() -> bool:
    return (
        torch.cuda.is_available()
        and is_sm_at_least_100()
        and is_cuda_version_at_least(12, 8)
    )


# Don't `from ... import` these flags at module scope: that reads them through
# `__getattr__` at import time and initializes CUDA. Call the `_on_device()`
# functions where the value is needed instead.
_LAZY_FLAGS = {
    "_triton_kernels_available": _triton_kernels_available_on_device,
    "_mxfp8_cuda_kernels_available": _mxfp8_cuda_kernels_available_on_device,
}


def __getattr__(name: str):
    # Querying the GPU initializes CUDA, which breaks forking CUDA workers later,
    # so these flags are computed on first access instead of at import.
    if name in _LAZY_FLAGS:
        return _LAZY_FLAGS[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
