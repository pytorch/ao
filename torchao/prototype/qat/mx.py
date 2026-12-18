# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
MX (Microscaling) Quantization-Aware Training (QAT) support.

This module provides QAT support for the OCP Microscaling MX formats (MXFP4, MXFP8).

Key differences between MX and NVFP4:
- Block size: MX uses 32 (default), NVFP4 uses 16 (fixed)
- Scale type: MX uses E8M0 (float8_e8m0fnu), NVFP4 uses float8_e4m3fn
- NVFP4 performs an extra per-tensor scaling, while MX does not
- Scale calculation: MX supports FLOOR, RCEIL, CEIL, EVEN modes
- MX supports multiple element dtypes:
  - MXFP4: torch.float4_e2m1fn_x2 (requires PyTorch 2.8+)
  - MXFP8: torch.float8_e4m3fn, torch.float8_e5m2
"""

from dataclasses import dataclass
from math import lcm
from typing import Optional

import torch

from torchao.prototype.mx_formats.config import (
    ScaleCalculationMode,
    _validate_elem_dtype,
    _validate_kernel_preference,
)
from torchao.prototype.mx_formats.mx_tensor import (
    MXTensor,
    _addmm_mx_dispatch,
)
from torchao.quantization.qat import FakeQuantizeConfigBase
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference

_DEFAULT_MX_DTYPE = torch.float4_e2m1fn_x2
# Bound eager quantization's FP32/int32 temporaries independently of model size.
_MX_FAKE_QUANT_CHUNK_SIZE = 64 * 1024 * 1024


@dataclass
class MXFakeQuantizeConfig(FakeQuantizeConfigBase):
    """
    Config for fake quantizing weights or activations to the OCP Microscaling MX format
    according to https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf.

    Fake quantization numerics follow `MXTensor` closely:
    https://github.com/pytorch/ao/blob/main/torchao/prototype/mx_formats/mx_tensor.py.

    Supported element dtypes:
    - MXFP4: torch.float4_e2m1fn_x2 (requires PyTorch 2.8+)
    - MXFP8: torch.float8_e4m3fn, torch.float8_e5m2

    Key differences from NVFP4:
    - Block size: 32 (default) vs NVFP4's fixed 16
    - Scale type: E8M0 (float8_e8m0fnu) vs NVFP4's float8_e4m3fn
    - NVFP4 performs an extra per-tensor scaling, while MX does not
    - Supports multiple scale calculation modes (FLOOR, RCEIL, CEIL, EVEN)

    Args:
        dtype (torch.dtype): The element dtype for quantization.
            Supported values: torch.float4_e2m1fn_x2 (requires PyTorch 2.8+),
            torch.float8_e4m3fn, torch.float8_e5m2.
            Default is float4_e2m1fn_x2 on PyTorch 2.8+, float8_e4m3fn otherwise.
        block_size (int): The block size for quantization (default 32, the OCP MX standard)
        scaling_mode (ScaleCalculationMode): How to calculate the block scales (default RCEIL)
        kernel_preference (KernelPreference): Which kernel to use for matmul (default EMULATED)
    """

    dtype: torch.dtype = _DEFAULT_MX_DTYPE
    block_size: int = 32
    scaling_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL
    kernel_preference: KernelPreference = KernelPreference.EMULATED

    def __post_init__(self):
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        _validate_elem_dtype(self.dtype)
        _validate_kernel_preference(self.kernel_preference, self.block_size, self.dtype)


def _mx_quantize_dequantize(
    input: torch.Tensor, config: MXFakeQuantizeConfig
) -> torch.Tensor:
    return MXTensor.to_mx(
        input,
        elem_dtype=config.dtype,
        block_size=config.block_size,
        scaling_mode=config.scaling_mode,
        kernel_preference=config.kernel_preference,
    ).dequantize(input.dtype)


class _MXFakeQuantize(torch.autograd.Function):
    """Apply MX quantize/dequantize in forward and an identity STE backward."""

    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        config: MXFakeQuantizeConfig,
    ) -> torch.Tensor:
        del ctx
        input = input.contiguous()
        # Keep a single graph so compilers can fuse these temporaries.
        if torch.compiler.is_compiling() or input.numel() <= _MX_FAKE_QUANT_CHUNK_SIZE:
            return _mx_quantize_dequantize(input, config)

        # Quantization blocks are independent. Keep blocks and packed FP4 byte
        # pairs intact, including when the configured block size is odd.
        alignment = lcm(config.block_size, 2)
        chunk_size = max(alignment, _MX_FAKE_QUANT_CHUNK_SIZE // alignment * alignment)
        flat = input.view(-1)
        output = torch.empty_like(flat)
        for start in range(0, flat.numel(), chunk_size):
            output[start : start + chunk_size].copy_(
                _mx_quantize_dequantize(flat[start : start + chunk_size], config)
            )
        return output.view_as(input)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        del ctx
        return grad_output, None


def mx_fake_quantize(
    input: torch.Tensor,
    config: MXFakeQuantizeConfig,
) -> torch.Tensor:
    """Emulate MX quantization while preserving identity gradients.

    Quantization groups are formed along the final dimension. The returned
    tensor has the input's shape and dtype, and no scales or packed tensors are
    retained in module or optimizer state.
    """
    if input.ndim == 0:
        raise ValueError("MX fake quantization requires at least one dimension")
    if input.shape[-1] % config.block_size != 0:
        raise ValueError(
            f"input last dimension ({input.shape[-1]}) must be divisible by "
            f"block_size ({config.block_size})"
        )
    if input.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            "MX fake quantization supports torch.bfloat16 and torch.float32 "
            f"inputs, got {input.dtype}"
        )
    return _MXFakeQuantize.apply(input, config)


class _MXQATNativeGroupedMM(torch.autograd.Function):
    """Native MXFP8 forward with high-precision QAT gradients.

    The operands are already fake quantized. Reuse the MoE forward dispatcher,
    but retain QAT's STE backward rather than quantizing the output gradients.
    """

    @staticmethod
    def forward(ctx, activation, weight, offsets, scaling_mode):
        from torchao.prototype.moe_training import _to_mxfp8_then_scaled_grouped_mm
        from torchao.prototype.moe_training.utils import (
            pad_token_groups,
            unpad_token_groups,
        )

        ctx.save_for_backward(activation, weight, offsets)
        # The native activation quantizer requires 128-aligned rows and K.
        # Reuse the grouped padding utilities; zero feature padding preserves
        # the existing 32-element quantization blocks and the QAT gradients.
        feature_padding = -activation.shape[-1] % 128
        if feature_padding:
            activation = torch.nn.functional.pad(activation, (0, feature_padding))
            weight = torch.nn.functional.pad(weight, (0, feature_padding))
        padded, starts, ends = pad_token_groups(
            activation,
            offsets,
            alignment_size=128,
            kernel_preference=KernelPreference.AUTO,
        )
        output = _to_mxfp8_then_scaled_grouped_mm(
            padded,
            weight.transpose(-2, -1),
            offs=ends,
            out_dtype=activation.dtype,
            kernel_preference=KernelPreference.AUTO,
            scale_calculation_mode=scaling_mode,
        )
        return unpad_token_groups(
            output,
            offsets,
            starts,
            activation.shape[0],
            alignment_size=128,
            kernel_preference=KernelPreference.AUTO,
        )

    @staticmethod
    def backward(ctx, grad_output):
        activation, weight, offsets = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        grad_activation = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_activation = torch._grouped_mm(grad_output, weight, offs=offsets)
        if ctx.needs_input_grad[1]:
            grad_weight = torch._grouped_mm(grad_output.t(), activation, offs=offsets)
        return grad_activation, grad_weight, None, None


def mx_fake_quantized_grouped_mm(
    input: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    activation_config: MXFakeQuantizeConfig,
    weight_config: MXFakeQuantizeConfig,
) -> torch.Tensor:
    """Run grouped MM through stateless MX fake-quantized views.

    ``input`` has shape ``(tokens, in_features)``, ``weight`` has shape
    ``(experts, out_features, in_features)``, and cumulative ``offsets`` has
    one entry per expert. Repeated offsets and an all-empty token dimension are
    supported. Both configs must agree on ``kernel_preference``. EMULATED
    multiplies dequantized operands (a CPU reference loop or CUDA grouped MM).
    AUTO uses the existing native MXFP8 grouped-MM forward and high-precision
    backward with identity STEs. AUTO requires CUDA SM100 kernels, MXFP4 weights,
    at most 32 local experts, and E4M3 activations with 32-element blocks
    and RCEIL or FLOOR scaling.
    It never silently falls back to emulation.
    """
    if input.ndim != 2 or weight.ndim != 3:
        raise ValueError("grouped MM requires 2-D input and 3-D expert weights")
    if input.shape[-1] != weight.shape[-1]:
        raise ValueError("input and expert weight feature dimensions must match")
    if offsets.ndim != 1 or offsets.numel() != weight.shape[0]:
        raise ValueError("offsets must contain one cumulative offset per expert")
    if offsets.dtype != torch.int32:
        raise ValueError("offsets must use torch.int32")
    if input.device != weight.device or input.device != offsets.device:
        raise ValueError("input, weight, and offsets must be on the same device")
    if input.dtype != weight.dtype:
        raise ValueError("input and weight must have the same dtype")
    if weight.shape[0] == 0:
        raise ValueError("grouped MM requires at least one expert")
    preference = activation_config.kernel_preference
    if preference != weight_config.kernel_preference:
        raise ValueError("activation and weight kernel_preference must match")
    if preference == KernelPreference.AUTO:
        if (
            activation_config.dtype != torch.float8_e4m3fn
            or weight_config.dtype != torch.float4_e2m1fn_x2
            or activation_config.block_size != 32
            or weight_config.block_size != 32
            or activation_config.scaling_mode
            not in (ScaleCalculationMode.RCEIL, ScaleCalculationMode.FLOOR)
        ):
            raise ValueError(
                "AUTO requires MXFP4 weights and 1x32 E4M3 activations with RCEIL or FLOOR scaling"
            )
        if input.device.type != "cuda":
            raise ValueError(
                "AUTO grouped MX QAT requires CUDA; use KernelPreference.EMULATED on CPU"
            )
        if weight.shape[0] > 32:
            raise ValueError("AUTO grouped MX QAT supports at most 32 local experts")
    elif preference != KernelPreference.EMULATED:
        raise ValueError(f"Unsupported grouped MX QAT kernel_preference: {preference}")
    if input.device.type != "cuda":
        offset_values = offsets.tolist()
        if offset_values and (
            any(offset < 0 for offset in offset_values)
            or any(
                stop < start for start, stop in zip(offset_values, offset_values[1:])
            )
            or offset_values[-1] != input.shape[0]
        ):
            raise ValueError(
                "offsets must be nonnegative, monotonic, and end at tokens"
            )

    if input.shape[0] == 0:
        empty = input.new_empty((0, weight.shape[1]))
        return empty + (input.sum() + weight.sum()) * 0

    activation = mx_fake_quantize(input, activation_config)
    quantized_weight = mx_fake_quantize(weight, weight_config)
    if preference == KernelPreference.AUTO:
        return _MXQATNativeGroupedMM.apply(
            activation, quantized_weight, offsets, activation_config.scaling_mode
        )
    if input.device.type == "cuda":
        return torch._grouped_mm(
            activation,
            quantized_weight.transpose(-2, -1),
            offs=offsets,
        )

    outputs = []
    start = 0
    for expert, stop in enumerate(offset_values):
        outputs.append(activation[start:stop] @ quantized_weight[expert].t())
        start = stop
    return torch.cat(outputs, dim=0)


class _MXQuantizedForwardFakeQuantizedBackward(torch.autograd.Function):
    """
    Autograd function for MX quantization + addmm in low precision during forward,
    and fake quantization in high precision during backward.

    When ``activation_config`` is None (weight-only QAT), the input stays in
    high precision and the forward pass dequantizes the MX weight and runs a
    plain high precision matmul; the backward pass keeps the STE semantics of
    the dual-sided path. In this mode ``kernel_preference`` on the weight
    config only selects the cast kernel for the weight; the matmul itself is
    always high precision, since there is no MX x high precision GEMM.
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(
        ctx,
        _input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        activation_config: Optional[MXFakeQuantizeConfig],
        weight_config: MXFakeQuantizeConfig,
    ) -> torch.Tensor:
        # Handle inputs of any rank by reshaping to 2D
        orig_shape = _input.shape
        _input_2d = _input.view(-1, orig_shape[-1])

        weight = MXTensor.to_mx(
            weight,
            elem_dtype=weight_config.dtype,
            block_size=weight_config.block_size,
            scaling_mode=weight_config.scaling_mode,
            kernel_preference=weight_config.kernel_preference,
        )

        if activation_config is not None:
            # quantize input activations
            _input_2d = MXTensor.to_mx(
                _input_2d,
                elem_dtype=activation_config.dtype,
                block_size=activation_config.block_size,
                scaling_mode=activation_config.scaling_mode,
                kernel_preference=activation_config.kernel_preference,
            )

            # Use addmm when bias is present, mm otherwise
            if bias is not None:
                aten_op = torch.ops.aten.addmm.default
            else:
                aten_op = torch.ops.aten.mm.default

            out = _addmm_mx_dispatch(
                _input_2d,
                weight.t(),
                aten_op,
                bias,
            )
        else:
            # weight-only: keep activations in high precision, dequantize the
            # MX weight back to high precision and run a plain matmul, so the
            # fake quantization numerics of the weight follow `MXTensor` exactly
            weight_hp = weight.dequantize(weight.orig_dtype)
            # 2-d matmul mirroring the dispatch above, whose b operand is
            # already in the right-operand orientation (weight.t())
            if bias is not None:
                out = torch.addmm(bias, _input_2d, weight_hp.t())
            else:
                out = torch.mm(_input_2d, weight_hp.t())

        ctx.save_for_backward(_input_2d, weight)
        ctx.orig_shape = orig_shape

        # Reshape output back to original shape (with last dim changed)
        out_shape = (*orig_shape[:-1], out.shape[-1])
        return out.view(*out_shape)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        _input_2d, weight = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        assert isinstance(weight, MXTensor)
        # in the weight-only path the input is saved in high precision
        # instead of as an MXTensor
        if isinstance(_input_2d, MXTensor):
            _input_2d = _input_2d.dequantize(_input_2d.orig_dtype)
        weight = weight.dequantize(weight.orig_dtype)

        grad_output_2d = grad_output.view(-1, grad_output.shape[-1])

        grad_input_2d = torch.mm(grad_output_2d, weight)
        grad_weight = torch.mm(grad_output_2d.t(), _input_2d)

        grad_input = grad_input_2d.view(*orig_shape)
        grad_bias = grad_output_2d.sum(0) if ctx.needs_input_grad[2] else None
        return grad_input, grad_weight, grad_bias, None, None


class MXFakeQuantizedLinear(torch.nn.Linear):
    """
    Linear module for fake quantized MX weights and/or activations.

    The forward pass follows quantization and addmm numerics in `MXTensor`
    in lower precision exactly, while the backward pass uses dequantized
    (fake quantized) values in high precision.

    When only ``weight_config`` is specified, the module runs weight-only
    QAT: the weight is fake quantized to the MX grid while the activations
    stay in high precision, and the matmul runs in high precision (so
    ``kernel_preference`` only selects the weight cast kernel in this
    mode). The ``convert`` step swaps the module back to a plain
    ``nn.Linear`` whose weights are still in high precision; quantizing
    them for inference requires an MX weight-only inference config, which
    does not exist yet.

    Example usage::

        from torchao.quantization import quantize_
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
        from torchao.prototype.qat import MXFakeQuantizeConfig
        from torchao.quantization.qat import QATConfig

        base_config = MXDynamicActivationMXWeightConfig(
            activation_dtype=torch.float4_e2m1fn_x2,
            weight_dtype=torch.float4_e2m1fn_x2,
        )
        quantize_(model, QATConfig(base_config, step="prepare"))
        # Model contains `MXFakeQuantizedLinear` now

        train_loop(model)
        quantize_(model, QATConfig(base_config, step="convert"))
        # Model contains `nn.Linear` with `MXTensor` weights now

        # Weight-only QAT: only the weight is fake quantized, the
        # activations stay in high precision (W8A16 / W4A16)
        quantize_(
            model, QATConfig(weight_config=MXFakeQuantizeConfig(), step="prepare")
        )
        train_loop(model)
        quantize_(model, QATConfig(step="convert"))
        # Model contains plain `nn.Linear` again; the weights are still in
        # high precision (there is no MX weight-only inference config yet)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        activation_config: Optional[MXFakeQuantizeConfig] = None,
        weight_config: Optional[MXFakeQuantizeConfig] = None,
        *args,
        **kwargs,
    ):
        super().__init__(
            in_features,
            out_features,
            bias,
            *args,
            **kwargs,
        )
        if weight_config is None:
            raise ValueError("Must specify `weight_config`")
        self.activation_config = activation_config
        self.weight_config = weight_config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fq = _MXQuantizedForwardFakeQuantizedBackward.apply(
            x, self.weight, self.bias, self.activation_config, self.weight_config
        )
        assert fq.dtype == x.dtype
        return fq

    def to_linear(self) -> torch.nn.Linear:
        new_linear = torch.nn.Linear(
            self.in_features,
            self.out_features,
            self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        # In distributed training, the model may be instantiated
        # on the meta device, in which case there is no need to
        # copy the weights, and doing so will result in an error
        if self.weight.device != torch.device("meta"):
            new_linear.weight = self.weight
            new_linear.bias = self.bias
        return new_linear

    @classmethod
    def from_linear(
        cls,
        mod: torch.nn.Linear,
        activation_config: Optional[MXFakeQuantizeConfig] = None,
        weight_config: Optional[MXFakeQuantizeConfig] = None,
    ):
        new_linear = MXFakeQuantizedLinear(
            mod.in_features,
            mod.out_features,
            mod.bias is not None,
            activation_config=activation_config,
            weight_config=weight_config,
            device=mod.weight.device,
            dtype=mod.weight.dtype,
        )
        # In distributed training, the model may be instantiated
        # on the meta device, in which case there is no need to
        # copy the weights, and doing so will result in an error
        if mod.weight.device != torch.device("meta"):
            new_linear.weight = mod.weight
            new_linear.bias = mod.bias
        return new_linear


class _MXFakeQuantizedConv2dSTE(torch.autograd.Function):
    """Use fake-quantized values in forward and identity in backward."""

    @staticmethod
    def forward(
        ctx,
        original: torch.Tensor,
        fake_quantized: torch.Tensor,
    ) -> torch.Tensor:
        return fake_quantized

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class MXFakeQuantizedConv2d(torch.nn.Conv2d):
    """Conv2d module with fake-quantized MX weights and activations.

    Activations and weights are fake quantized in blocks along their input
    channel dimension. The quantized values are dequantized before the
    convolution, so the convolution itself runs in the original high-precision
    dtype. As in :class:`MXFakeQuantizedLinear`, the backward pass uses a
    straight-through estimator.

    The input channels per group must be divisible by both the activation and
    weight block sizes because ``MXTensor`` does not pad incomplete blocks.
    The high-precision activation and weight dtypes must be ``torch.float32``
    or ``torch.bfloat16``, matching ``MXTensor`` support.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        activation_config: Optional[MXFakeQuantizeConfig] = None,
        weight_config: Optional[MXFakeQuantizeConfig] = None,
        device=None,
        dtype=None,
    ):
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            padding_mode,
            device=device,
            dtype=dtype,
        )
        if weight_config is None:
            raise ValueError("Must specify `weight_config`")
        if activation_config is None:
            raise ValueError("Weight only MX QAT not supported yet")
        if self.weight.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(
                "MXFakeQuantizedConv2d only supports torch.float32 and "
                f"torch.bfloat16 weights, got {self.weight.dtype}"
            )
        if (in_channels // groups) % activation_config.block_size != 0:
            raise ValueError(
                "Input channels per group must be divisible by the activation "
                "block size"
            )
        if (in_channels // groups) % weight_config.block_size != 0:
            raise ValueError(
                "Input channels per group must be divisible by the weight block size"
            )
        self.activation_config = activation_config
        self.weight_config = weight_config

    @staticmethod
    @torch.no_grad()
    def _fake_quantize_input_channel_blocks(
        tensor: torch.Tensor,
        config: MXFakeQuantizeConfig,
    ) -> torch.Tensor:
        # Both Conv2d inputs (..., C, H, W) and weights (O, I, H, W) have
        # their input-channel dimension at -3. MXTensor quantizes its last
        # dimension, so move the channels there temporarily.
        memory_format = (
            torch.channels_last
            if tensor.ndim == 4
            and tensor.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )
        tensor_channel_last = tensor.movedim(-3, -1).contiguous()
        tensor_channel_last = MXTensor.to_mx(
            tensor_channel_last,
            elem_dtype=config.dtype,
            block_size=config.block_size,
            scaling_mode=config.scaling_mode,
            kernel_preference=config.kernel_preference,
        ).dequantize(tensor.dtype)
        return tensor_channel_last.movedim(-1, -3).contiguous(
            memory_format=memory_format
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quantized_input = self._fake_quantize_input_channel_blocks(
            x, self.activation_config
        )
        quantized_weight = self._fake_quantize_input_channel_blocks(
            self.weight, self.weight_config
        )

        input_ste = _MXFakeQuantizedConv2dSTE.apply(x, quantized_input)
        weight_ste = _MXFakeQuantizedConv2dSTE.apply(self.weight, quantized_weight)
        return self._conv_forward(input_ste, weight_ste, self.bias)

    def to_conv2d(self) -> torch.nn.Conv2d:
        new_conv = torch.nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
            self.bias is not None,
            self.padding_mode,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        if self.weight.device != torch.device("meta"):
            new_conv.weight = self.weight
            new_conv.bias = self.bias
        return new_conv

    @classmethod
    def from_conv2d(
        cls,
        mod: torch.nn.Conv2d,
        activation_config: Optional[MXFakeQuantizeConfig] = None,
        weight_config: Optional[MXFakeQuantizeConfig] = None,
    ) -> "MXFakeQuantizedConv2d":
        new_conv = cls(
            mod.in_channels,
            mod.out_channels,
            mod.kernel_size,
            mod.stride,
            mod.padding,
            mod.dilation,
            mod.groups,
            mod.bias is not None,
            mod.padding_mode,
            activation_config=activation_config,
            weight_config=weight_config,
            device=mod.weight.device,
            dtype=mod.weight.dtype,
        )
        if mod.weight.device != torch.device("meta"):
            new_conv.weight = mod.weight
            new_conv.bias = mod.bias
        return new_conv
