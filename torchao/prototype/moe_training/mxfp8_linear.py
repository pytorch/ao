# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
MX format matrix multiplication utilities for training.
"""

from typing import Any

import torch
from torch import nn
from torch.distributed._tensor import DTensor

from torchao.prototype.mx_formats.config import (
    MXFP8Dim0CastKernelChoice,
    MXFP8Dim1CastKernelChoice,
    ScaleCalculationMode,
)
from torchao.prototype.mx_formats.fsdp_utils import (
    MXFP8AllGatherWeightTensor,
    WeightWithDynamicMXFP8CastTensor,
)
from torchao.prototype.mx_formats.kernels import (
    _mxfp8_cuda_kernels_available_on_device,
    _triton_kernels_available_on_device,
)
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.utils import (
    _to_mxfp8_dim1_kernel_wrapper,
    hp_data_dims_to_swizzled_scale_dims_mx,
    to_blocked,
)
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
from torchao.utils import is_ROCM


def _ensure_swizzled_mx(mx: MXTensor, should_swizzle: bool) -> MXTensor:
    if not should_swizzle or mx.is_swizzled_scales:
        return mx
    rows, cols = int(mx.shape[0]), int(mx.shape[1])
    scale_m, scale_k = hp_data_dims_to_swizzled_scale_dims_mx(rows, cols)
    swizzled_scale = (
        to_blocked(
            mx.scale.view(rows, cols // mx.block_size), use_triton_kernel=mx.is_cuda
        )
        .reshape(scale_m, scale_k)
        .view(torch.float8_e8m0fnu)
    )
    return MXTensor(
        mx.qdata,
        swizzled_scale,
        mx.elem_dtype,
        mx.block_size,
        mx.orig_dtype,
        mx.kernel_preference,
        mx.act_quant_kwargs,
        True,
    )


def _unwrap_mxfp8_weight_arg(weight: torch.Tensor) -> torch.Tensor:
    if isinstance(weight, DTensor) and isinstance(
        weight._local_tensor,
        (MXFP8AllGatherWeightTensor, WeightWithDynamicMXFP8CastTensor),
    ):
        return weight._local_tensor
    return weight


# convenience wrapper
def _to_mxfp8_then_scaled_mm(
    input_hp: torch.Tensor,
    weight_hp: torch.Tensor,
    kernel_preference: KernelPreference,
    scale_calculation_mode: ScaleCalculationMode,
    wgrad_with_hp: bool = False,
) -> torch.Tensor:
    """
    Performs a matrix multiplication with MXFP8 quantization on both forward and backward passes.

    This function wraps the `mx_mm` autograd function to provide differentiable MXFP8
    matrix multiplication. It dynamically quantizes activations, weights, and gradients
    to MXFP8 format for each matmul operation:

    - Forward: input @ weight_t = output (both quantized to MXFP8)
    - Backward: grad_output @ weight = grad_input (both quantized to MXFP8)
    - Backward: input_t @ grad_output = grad_weight (quantized to MXFP8 unless wgrad_with_hp=True)

    Args:
        input_hp: High precision input tensor of shape [..., in_features]
        weight_hp: High precision weight tensor of shape [out_features, in_features]
        kernel_preference: Whether to use AUTO (best kernel for each operation) or EMULATED mode
        scale_calculation_mode: Scale calculation method (RCEIL or FLOOR) for MXFP8 quantization
        wgrad_with_hp: If True, compute grad_weight in high precision instead of MXFP8. Default: False

    Returns:
        Output tensor of shape [..., out_features] in high precision

    Note:
        Forward and backward grad_input are always computed using MXFP8 with block_size=32
        and element_dtype=float8_e4m3fn. Backward grad_weight uses MXFP8 by default, but can
        optionally use high precision when wgrad_with_hp=True for improved accuracy.
        The Triton kernel is used for dim0 quantization and CUDA kernel for dim1 quantization.
    """
    in_elem_dtype = torch.float8_e4m3fn
    w_elem_dtype = torch.float8_e4m3fn
    grad_elem_dtype = torch.float8_e4m3fn
    block_size = 32
    mxfp8_dim0_cast_kernel_choice = (
        MXFP8Dim0CastKernelChoice.TRITON
        if (
            kernel_preference != KernelPreference.EMULATED
            and input_hp.is_cuda
            and input_hp.dtype == torch.bfloat16
            and _triton_kernels_available_on_device()
        )
        else MXFP8Dim0CastKernelChoice.TORCH
    )
    mxfp8_dim1_cast_kernel_choice = (
        MXFP8Dim1CastKernelChoice.CUDA
        if (
            kernel_preference != KernelPreference.EMULATED
            and input_hp.is_cuda
            and _mxfp8_cuda_kernels_available_on_device()
            and torch._C._dispatch_has_kernel_for_dispatch_key(
                "torchao::mxfp8_quantize", "CUDA"
            )
        )
        else MXFP8Dim1CastKernelChoice.TORCH
    )

    return mx_mm.apply(
        input_hp,
        weight_hp,
        in_elem_dtype,
        w_elem_dtype,
        grad_elem_dtype,
        block_size,
        kernel_preference,
        mxfp8_dim0_cast_kernel_choice,
        mxfp8_dim1_cast_kernel_choice,
        scale_calculation_mode,
        wgrad_with_hp,
    )


@torch._dynamo.allow_in_graph
class mx_mm(torch.autograd.Function):
    # There are three gemms in a forward + backward of a Linear layer:
    #
    # 1.       input @ weight_t    = output     (forward pass)
    # 2. grad_output @ weight      = grad_input (backward pass)
    # 3.     input_t @ grad_output = grad_weight (backward pass)
    #
    # input, weight and grad_output can have each their own MX element dtype.

    @staticmethod
    def forward(
        ctx,
        input_hp: torch.Tensor,
        weight_hp: torch.Tensor,
        in_elem_dtype: Any,
        w_elem_dtype: Any,
        grad_elem_dtype: Any,
        block_size: int,
        kernel_preference: KernelPreference,
        mxfp8_dim0_cast_kernel_choice: MXFP8Dim0CastKernelChoice,
        mxfp8_dim1_cast_kernel_choice: MXFP8Dim1CastKernelChoice,
        scale_calculation_mode: ScaleCalculationMode,
        wgrad_with_hp: bool,
    ):
        ctx.save_for_backward(input_hp, weight_hp)
        ctx.in_elem_dtype = in_elem_dtype
        ctx.w_elem_dtype = w_elem_dtype
        ctx.grad_elem_dtype = grad_elem_dtype
        ctx.block_size = block_size
        ctx.kernel_preference = kernel_preference
        ctx.wgrad_with_hp = wgrad_with_hp
        ctx.mxfp8_dim0_cast_kernel_choice = mxfp8_dim0_cast_kernel_choice
        ctx.mxfp8_dim1_cast_kernel_choice = mxfp8_dim1_cast_kernel_choice
        ctx.scale_calculation_mode = scale_calculation_mode

        # input @ weight_t = output
        input_orig_shape = input_hp.shape
        input_hp_r = input_hp.reshape(-1, input_orig_shape[-1])
        use_swizzled = (
            kernel_preference == KernelPreference.AUTO
            and input_hp_r.is_cuda
            and not is_ROCM()
        )

        input_mx_r_dim0 = MXTensor.to_mx(
            input_hp_r,
            in_elem_dtype,
            block_size,
            scale_calculation_mode,
            kernel_preference,
            is_swizzled_scales=use_swizzled,
            mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
        )
        weight_unwrapped = _unwrap_mxfp8_weight_arg(weight_hp)
        if isinstance(weight_unwrapped, MXFP8AllGatherWeightTensor):
            weight_mx_dim0 = weight_unwrapped.row_mx()
        elif isinstance(weight_unwrapped, MXTensor):
            weight_mx_dim0 = _ensure_swizzled_mx(weight_unwrapped, use_swizzled)
        else:
            w_hp = (
                weight_unwrapped._tensor
                if isinstance(weight_unwrapped, WeightWithDynamicMXFP8CastTensor)
                else weight_unwrapped
            )
            w_dim0_choice = (
                mxfp8_dim0_cast_kernel_choice
                if w_hp.dtype == torch.bfloat16 and w_hp.is_cuda
                else MXFP8Dim0CastKernelChoice.TORCH
            )
            weight_mx_dim0 = MXTensor.to_mx(
                w_hp,
                w_elem_dtype,
                block_size,
                scale_calculation_mode,
                kernel_preference,
                is_swizzled_scales=use_swizzled,
                mxfp8_dim0_cast_kernel_choice=w_dim0_choice,
            )
        output = torch.mm(input_mx_r_dim0, weight_mx_dim0.t())
        target_out_shape = (*input_orig_shape[:-1], output.shape[-1])
        if output.shape != target_out_shape:
            output = output.reshape(target_out_shape)

        return output

    @staticmethod
    def backward(ctx, grad_output_hp: torch.Tensor):
        input_hp, weight_hp = ctx.saved_tensors
        in_elem_dtype = ctx.in_elem_dtype
        w_elem_dtype = ctx.w_elem_dtype
        grad_elem_dtype = ctx.grad_elem_dtype
        block_size = ctx.block_size
        kernel_preference = ctx.kernel_preference
        mxfp8_dim0_cast_kernel_choice = ctx.mxfp8_dim0_cast_kernel_choice
        mxfp8_dim1_cast_kernel_choice = ctx.mxfp8_dim1_cast_kernel_choice
        scale_calculation_mode = ctx.scale_calculation_mode
        wgrad_with_hp = ctx.wgrad_with_hp

        # grad_output may be non-contiguous (e.g. produced by a transposed or
        # otherwise strided downstream op). Both the dim0 cast (MXTensor.to_mx /
        # triton_to_mxfp8_dim0) and the dim1 cast kernels assert a contiguous
        # input, so normalize here. This is a no-op when grad_output is already
        # contiguous.
        grad_output_hp = grad_output_hp.contiguous()
        grad_output_orig_shape = grad_output_hp.shape
        grad_output_hp_r = grad_output_hp.reshape(-1, grad_output_orig_shape[-1])

        input_hp_orig_shape = input_hp.shape
        input_hp_r = input_hp.reshape(-1, input_hp_orig_shape[-1])
        use_swizzled = (
            kernel_preference == KernelPreference.AUTO
            and grad_output_hp_r.is_cuda
            and not is_ROCM()
        )

        # grad_output @ weight = grad_input
        grad_output_mx_dim0 = MXTensor.to_mx(
            grad_output_hp_r,
            grad_elem_dtype,
            block_size,
            scale_calculation_mode,
            kernel_preference,
            is_swizzled_scales=use_swizzled,
            mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
        )

        weight_unwrapped = _unwrap_mxfp8_weight_arg(weight_hp)
        if isinstance(weight_unwrapped, MXFP8AllGatherWeightTensor):
            weight_mx_dim1 = weight_unwrapped.col_mx()
        else:
            w_hp = (
                weight_unwrapped._tensor
                if isinstance(weight_unwrapped, WeightWithDynamicMXFP8CastTensor)
                else weight_unwrapped
            )
            if (
                kernel_preference == KernelPreference.EMULATED
                or mxfp8_dim1_cast_kernel_choice == MXFP8Dim1CastKernelChoice.TORCH
            ):
                weight_hp_t_c = w_hp.t().contiguous()
                w_dim1_choice = (
                    mxfp8_dim0_cast_kernel_choice
                    if weight_hp_t_c.dtype == torch.bfloat16 and weight_hp_t_c.is_cuda
                    else MXFP8Dim0CastKernelChoice.TORCH
                )
                weight_mx_dim1 = MXTensor.to_mx(
                    weight_hp_t_c,
                    w_elem_dtype,
                    block_size,
                    kernel_preference=kernel_preference,
                    scaling_mode=scale_calculation_mode,
                    is_swizzled_scales=use_swizzled,
                    mxfp8_dim0_cast_kernel_choice=w_dim1_choice,
                )
            else:
                weight_mx_dim1 = _to_mxfp8_dim1_kernel_wrapper(
                    w_hp,
                    block_size,
                    w_elem_dtype,
                    w_hp.dtype,
                    kernel_preference,
                    mxfp8_dim1_cast_kernel_choice,
                    scale_calculation_mode,
                )
                weight_mx_dim1 = _ensure_swizzled_mx(weight_mx_dim1, use_swizzled)

        grad_input = torch.mm(grad_output_mx_dim0, weight_mx_dim1.t())
        target_grad_in_shape = (*grad_output_orig_shape[:-1], grad_input.shape[-1])
        if grad_input.shape != target_grad_in_shape:
            grad_input = grad_input.reshape(target_grad_in_shape)

        # input_t @ grad_output = grad_weight
        if wgrad_with_hp:
            # Compute grad_weight in high precision if wgrad_with_hp is True
            grad_weight = torch.mm(grad_output_hp_r.t(), input_hp_r)
        else:
            # input_t @ grad_output = grad_weight
            if mxfp8_dim1_cast_kernel_choice != MXFP8Dim1CastKernelChoice.TORCH:
                grad_output_mx_dim1 = _to_mxfp8_dim1_kernel_wrapper(
                    grad_output_hp_r,
                    block_size,
                    grad_elem_dtype,
                    grad_output_hp_r.dtype,
                    kernel_preference,
                    mxfp8_dim1_cast_kernel_choice,
                    scale_calculation_mode,
                )
                grad_output_mx_dim1 = _ensure_swizzled_mx(
                    grad_output_mx_dim1, use_swizzled
                )
            else:
                grad_output_mx_dim1 = MXTensor.to_mx(
                    grad_output_hp_r.t().contiguous(),
                    grad_elem_dtype,
                    block_size,
                    kernel_preference=kernel_preference,
                    scaling_mode=scale_calculation_mode,
                    is_swizzled_scales=use_swizzled,
                    mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
                )

            if mxfp8_dim1_cast_kernel_choice != MXFP8Dim1CastKernelChoice.TORCH:
                input_t_mx_dim0_tmp = _to_mxfp8_dim1_kernel_wrapper(
                    input_hp_r,
                    block_size,
                    in_elem_dtype,
                    input_hp_r.dtype,
                    kernel_preference,
                    mxfp8_dim1_cast_kernel_choice,
                    scale_calculation_mode,
                )
                input_t_mx_dim0_tmp = _ensure_swizzled_mx(
                    input_t_mx_dim0_tmp, use_swizzled
                )
                input_t_mx_dim0 = input_t_mx_dim0_tmp.t()
            else:
                input_t_mx_dim0_tmp = MXTensor.to_mx(
                    input_hp_r.t().contiguous(),
                    in_elem_dtype,
                    block_size,
                    kernel_preference=kernel_preference,
                    scaling_mode=scale_calculation_mode,
                    is_swizzled_scales=use_swizzled,
                    mxfp8_dim0_cast_kernel_choice=mxfp8_dim0_cast_kernel_choice,
                )
                input_t_mx_dim0 = input_t_mx_dim0_tmp.t()
            grad_weight = torch.mm(grad_output_mx_dim1, input_t_mx_dim0)
        if grad_weight.dtype != weight_hp.dtype:
            grad_weight = grad_weight.to(weight_hp.dtype)

        return (
            grad_input,
            grad_weight,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class MXFP8Linear(nn.Linear):
    """
    A linear layer that performs dynamic MXFP8 quantization on inputs to GEMMs in both the forward and backward passes.
    """

    def __init__(
        self,
        *args,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        scale_calculation_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        wgrad_with_hp: bool = False,
        enable_fsdp_mxfp8_all_gather: bool = False,
        fsdp_all_gather_both_orientations: bool = False,
        **kwargs,
    ):
        """
        Args:
            kernel_preference: Whether to use AUTO (best sm100 kernel for each operation) or EMULATED mode (torch native code with MXFP8 emulation). Default: AUTO
            scale_calculation_mode: Scale calculation method (RCEIL or FLOOR) for MXFP8 scale factor calculation. Default: RCEIL
            wgrad_with_hp: If True, compute grad_weight in high precision instead of MXFP8. Default: False
            enable_fsdp_mxfp8_all_gather: If True, wrap weight in ``WeightWithDynamicMXFP8CastTensor`` for MXFP8-resident FSDP2 all-gather. Default: False
            fsdp_all_gather_both_orientations: If True, all-gather both rowwise and colwise MXFP8 shards (required when combining ``reshard_after_forward=True`` with ``torch.utils.checkpoint``). Default: False
        """
        super().__init__(*args, **kwargs)
        self.kernel_preference = kernel_preference
        self.scale_calculation_mode = scale_calculation_mode
        self.wgrad_with_hp = wgrad_with_hp
        self.enable_fsdp_mxfp8_all_gather = enable_fsdp_mxfp8_all_gather
        self.fsdp_all_gather_both_orientations = fsdp_all_gather_both_orientations
        if enable_fsdp_mxfp8_all_gather:
            if not isinstance(self.weight, WeightWithDynamicMXFP8CastTensor):
                self.weight = nn.Parameter(
                    WeightWithDynamicMXFP8CastTensor(
                        self.weight.detach(),
                        scaling_mode=scale_calculation_mode,
                        kernel_preference=kernel_preference,
                        wgrad_with_hp=wgrad_with_hp,
                        all_gather_both_orientations=fsdp_all_gather_both_orientations,
                    ),
                    requires_grad=self.weight.requires_grad,
                )
            else:
                self.weight._all_gather_both_orientations = (
                    fsdp_all_gather_both_orientations
                )

    @classmethod
    def from_float(
        cls,
        mod: nn.Linear,
        *,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        scale_calculation_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        wgrad_with_hp: bool = False,
        enable_fsdp_mxfp8_all_gather: bool = False,
        fsdp_all_gather_both_orientations: bool = False,
    ) -> "MXFP8Linear":
        """Create an ``MXFP8Linear`` from an existing ``nn.Linear`` module."""
        with torch.device("meta"):
            new_mod = cls(
                mod.in_features,
                mod.out_features,
                bias=False,
                kernel_preference=kernel_preference,
                scale_calculation_mode=scale_calculation_mode,
                wgrad_with_hp=wgrad_with_hp,
                enable_fsdp_mxfp8_all_gather=False,
                fsdp_all_gather_both_orientations=fsdp_all_gather_both_orientations,
            )
        new_mod.weight = mod.weight
        new_mod.bias = mod.bias
        new_mod.enable_fsdp_mxfp8_all_gather = enable_fsdp_mxfp8_all_gather
        new_mod.fsdp_all_gather_both_orientations = fsdp_all_gather_both_orientations
        if enable_fsdp_mxfp8_all_gather:
            if not isinstance(new_mod.weight, WeightWithDynamicMXFP8CastTensor):
                new_mod.weight = nn.Parameter(
                    WeightWithDynamicMXFP8CastTensor(
                        new_mod.weight.detach(),
                        scaling_mode=scale_calculation_mode,
                        kernel_preference=kernel_preference,
                        wgrad_with_hp=wgrad_with_hp,
                        all_gather_both_orientations=fsdp_all_gather_both_orientations,
                    ),
                    requires_grad=mod.weight.requires_grad,
                )
            else:
                new_mod.weight._all_gather_both_orientations = (
                    fsdp_all_gather_both_orientations
                )
        return new_mod

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        output = _to_mxfp8_then_scaled_mm(
            input,
            self.weight,
            kernel_preference=self.kernel_preference,
            scale_calculation_mode=self.scale_calculation_mode,
            wgrad_with_hp=self.wgrad_with_hp,
        )
        if self.bias is not None:
            output = output + self.bias.to(output.dtype)
        return output
