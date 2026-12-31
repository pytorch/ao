# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
import math

import torch
from torch import Tensor
from torch.serialization import add_safe_globals
from torch.utils._python_dispatch import return_and_correct_aliasing

from torchao.utils import TorchAOBaseTensor, fill_defaults, torch_version_at_least

from .quant_utils import (
    create_dynamic_map,
    dequant_with_qmap,
    quantize_4bit_with_qmap,
    scale_tensor,
)

aten = torch.ops.aten
c10d_functional = torch.ops.c10d_functional
_c10d_functional = torch.ops._c10d_functional

# https://github.com/thu-ml/low-bit-optimizers/blob/e3e2854728e498c2a606e3fdb88daa27ae94f9a6/lpmm/configs/2nd_moment_group_128.yml
# NOTE: power-1 is linear
# TODO: since QMAP_UNSIGNED is linear, perhaps doing affine quantize is faster?

# Lazy initialization to avoid meta device issues during import
from functools import lru_cache


@lru_cache(maxsize=1)
def get_qmap_signed():
    return tuple(create_dynamic_map(True, 3, 4))


@lru_cache(maxsize=1)
def get_qmap_unsigned():
    return tuple(torch.linspace(0, 1, 17, device="cpu")[1:].tolist())  # no zero


@lru_cache(maxsize=1)
def get_qmap_dyn4():
    return tuple(create_dynamic_map(False, 3, 4))


def _validate_second_moment_sr(mode: str) -> None:
    if mode not in ("default", "dyn4_sqrt"):
        raise ValueError(
            f"second_moment_sr must be 'default' or 'dyn4_sqrt', got {mode!r}"
        )


def _quantize_dyn4_sqrt(
    values: Tensor, qmap: Tensor, scale: Tensor, u: Tensor
) -> Tensor:
    """Round nonnegative blocks stochastically in sqrt space, without division."""
    # Compare in the original units, so an exact dequantized value always
    # lands on its own code even if the random draw is exactly zero.
    lo = torch.zeros_like(values, dtype=torch.int32)
    for offset in (8, 4, 2, 1):
        mid = lo + offset
        lo = torch.where(values >= qmap[mid] * scale, mid, lo)
    hi = (lo + 1).clamp_max(15)
    d_l = (qmap[lo] * scale).sqrt()
    d_r = (qmap[hi] * scale).sqrt()
    # Multiplying through by the interval width avoids a reciprocal.
    round_up = (d_r > d_l) & (values.sqrt() - d_l > u * (d_r - d_l))
    return torch.where(round_up, hi, lo).to(torch.uint8)


class OptimState4bit(TorchAOBaseTensor):
    # Older pickled states have no rounding metadata.
    second_moment_sr = "default"
    tensor_attrs = ["codes", "scale", "qmap"]

    # dtype only acts as an appearance dtype to work with the rest of PyTorch
    @staticmethod
    def __new__(
        cls,
        codes: Tensor,
        scale: Tensor,
        qmap: Tensor,
        signed: bool,
        shape,
        dtype: torch.dtype | None = None,
        second_moment_sr: str = "default",
    ):
        return Tensor._make_wrapper_subclass(
            cls, shape, device=codes.device, dtype=dtype
        )

    def __init__(
        self,
        codes: Tensor,
        scale: Tensor,
        qmap: Tensor,
        signed: bool,
        shape,
        dtype: torch.dtype | None = None,
        second_moment_sr: str = "default",
    ):
        """Create quantized 4-bit optimizer state as proposed in https://arxiv.org/abs/2309.01507

        Args
            codes: quantized and packed 4-bit data stored as uint8.
            scale: scale data for block-wise quantization.
            qmap: lookup table that maps between quantized value (code) and float value.
            signed: whether the tensor is signed or unsigned.
            shape: shape of original float tensor.
            second_moment_sr: use "dyn4_sqrt" for unsigned Dyn4 rounding in sqrt space.

        NOTE: To get block-wise scale, the original float tensor is first reshape to (-1, block_size).
        Thus, the last dimension of the original float tensor is not necessarily divisible by block size.
        Given `codes` and `scale`, `block_size` is calculated as `codes.numel() * 2 // scale.numel()`.
        The extra `* 2` is because `codes` is 4-bit data packed in 8-bit storage.
        """
        assert codes.dtype is torch.uint8
        assert codes.ndim == 1  # flattened buffer
        assert scale.ndim == 1
        assert qmap.dtype is torch.float32
        if second_moment_sr != "default":
            _validate_second_moment_sr(second_moment_sr)
            if signed:
                raise ValueError("dyn4_sqrt requires an unsigned second moment")
            self.second_moment_sr = second_moment_sr
        self.codes = codes
        self.scale = scale
        self.qmap = qmap
        self.signed = signed
        self._shape = shape
        self.block_size = codes.numel() * 2 // scale.numel()

    def __tensor_flatten__(self):
        attrs = [self.signed, self._shape, self.dtype]
        if self.second_moment_sr != "default":
            attrs.append(self.second_moment_sr)
        return self.tensor_attrs, attrs

    @classmethod
    def __tensor_unflatten__(
        cls, tensor_data_dict, tensor_attributes, outer_size=None, outer_stride=None
    ):
        return cls(
            *[tensor_data_dict[name] for name in cls.tensor_attrs], *tensor_attributes
        )

    def dequantize(self, output_dtype=None):
        codes = torch.stack([self.codes >> 4, self.codes & 0b1111], dim=-1)  # unpack
        float_data = dequant_with_qmap(codes, self.qmap, self.scale)
        # A column shard may end in a partially filled quantization block.
        if float_data.numel() != self.numel():
            float_data = float_data.flatten()[: self.numel()]
        if output_dtype is not None:
            float_data = float_data.to(output_dtype)
        return float_data.view(self._shape)

    def _requantize_slice(self, values: Tensor):
        # A non-leading slice can regroup values from different blocks. Repack
        # it independently, padding only the last block if necessary.
        blocks = max(1, (values.numel() + self.block_size - 1) // self.block_size)
        out = OptimState4bit(
            self.codes.new_empty(blocks * self.block_size // 2),
            self.scale.new_empty(blocks),
            self.qmap.clone(),
            self.signed,
            values.shape,
            self.dtype,
            self.second_moment_sr,
        )
        return out.copy_(values.contiguous())

    @classmethod
    def zeros(
        cls,
        shape,
        signed: bool = True,
        block_size: int = 128,
        device: torch.types.Device = None,
        dtype: torch.dtype | None = None,
        second_moment_sr: str = "default",
    ):
        shape = (shape,) if isinstance(shape, int) else shape
        n_elems = math.prod(shape)

        codes = torch.zeros(n_elems // 2, dtype=torch.uint8, device=device)
        scale = torch.zeros(n_elems // block_size, device=device)
        if second_moment_sr == "dyn4_sqrt":
            qmap_list = get_qmap_dyn4()
        else:
            qmap_list = get_qmap_signed() if signed else get_qmap_unsigned()
        qmap = torch.tensor(qmap_list, dtype=torch.float32, device=device)
        return cls(codes, scale, qmap, signed, shape, dtype, second_moment_sr)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(signed={self.signed}, block_size={self.block_size}, "
            f"shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device}, "
            f"requires_grad={self.requires_grad})"
        )


@OptimState4bit.implements(aten.copy_.default)
def _(func, types, args, kwargs):
    dst = args[0]
    src = args[1]

    if isinstance(dst, OptimState4bit) and isinstance(src, OptimState4bit):
        assert (
            dst.signed == src.signed
            and dst.block_size == src.block_size
            and dst._shape == src._shape
        )
        if dst.second_moment_sr != src.second_moment_sr:
            # The unsigned codebooks differ. Packed codes are not interchangeable.
            return dst.copy_(src.dequantize())
        dst.codes.copy_(src.codes)
        dst.scale.copy_(src.scale)
        # qmap should be the same, don't need to copy

    elif isinstance(dst, OptimState4bit):
        padding = dst.codes.numel() * 2 - dst.numel()
        if padding > 0:
            src = torch.nn.functional.pad(src.reshape(-1), (0, padding))
        if dst.second_moment_sr == "dyn4_sqrt":
            blocks = src.view(-1, dst.block_size).float().clamp_min(0)
            scale = blocks.amax(-1, keepdim=True).clamp_min(1e-12)
            codes = _quantize_dyn4_sqrt(
                blocks, dst.qmap, scale, torch.rand_like(blocks)
            ).flatten()
            scale = scale.flatten()
        else:
            scaled_src, scale = scale_tensor(src.view(-1), dst.block_size)
            codes = quantize_4bit_with_qmap(scaled_src, dst.qmap)
        dst.codes.copy_((codes[::2] << 4) | codes[1::2])  # packing
        dst.scale.copy_(scale)

    else:
        dst.copy_(src.dequantize())

    return dst


@OptimState4bit.implements(aten._to_copy.default)
def _(func, types, args, kwargs):
    # only change the appearance dtype
    dtype = kwargs.get("dtype", args[0].dtype)
    device = kwargs.get("device", None)
    out = OptimState4bit(
        args[0].codes.to(device=device),
        args[0].scale.to(device=device),
        args[0].qmap.to(device=device),
        args[0].signed,
        args[0].shape,
        dtype=dtype,
        second_moment_sr=args[0].second_moment_sr,
    )
    return return_and_correct_aliasing(func, args, kwargs, out)


# AMSGrad also reads a quantized running maximum of the second moment.
@OptimState4bit.implements([aten.lerp.Scalar, aten.maximum.default])
def _(func, types, args, kwargs):
    args = [x.dequantize() if isinstance(x, OptimState4bit) else x for x in args]
    return func(*args, **kwargs)


# this is needed for DTensor.from_local() and for flattening tensor
@OptimState4bit.implements(aten.view.default)
def _(func, types, args, kwargs):
    x, shape = args

    if tuple(x.shape) == tuple(shape):
        shape = x._shape
    elif len(shape) == 1 and shape[0] == -1:
        shape = (x.numel(),)
    else:
        raise ValueError(
            f"{x.__class__.__name__} only supports .view() with same shape or shape=[-1]"
        )
    return OptimState4bit(
        x.codes, x.scale, x.qmap, x.signed, shape, x.dtype, x.second_moment_sr
    )


# Build the list of c10d operations to implement
_optim_state_4bit_c10d_ops = [
    # required by DTensor.full_tensor()
    c10d_functional.all_gather_into_tensor.default,
    _c10d_functional.all_gather_into_tensor.default,
    c10d_functional.wait_tensor.default,
    _c10d_functional.wait_tensor.default,
    # required by torch.distributed.checkpoint.save
    aten.detach.default,
]
# _wrap_tensor_autograd was added in PyTorch 2.11.0.dev
if torch_version_at_least("2.11.0.dev"):
    _optim_state_4bit_c10d_ops.append(_c10d_functional._wrap_tensor_autograd.default)


@OptimState4bit.implements(_optim_state_4bit_c10d_ops)
def _(func, types, args, kwargs):
    x = args[0]
    if not isinstance(x, OptimState4bit):
        raise ValueError(f"expecting a OptimState4bit but found {type(x)}")

    codes = func(x.codes, *args[1:], **kwargs)
    scale = func(x.scale, *args[1:], **kwargs)

    # adjust the first dim
    shape = (x._shape[0] * codes.numel() // x.codes.numel(),) + x._shape[1:]

    # assume tensors from all ranks have the same signedness
    return OptimState4bit(
        codes, scale, x.qmap.clone(), x.signed, shape, x.dtype, x.second_moment_sr
    )


# required by torch.distributed.checkpoint.save
# note that we don't actually implement pin memory for this tensor subclass
# (pin_memory argument is ignored in aten._to_copy)
@OptimState4bit.implements(aten.is_pinned.default)
def _(func, types, args, kwargs):
    return (
        args[0].codes.is_pinned()
        and args[0].scale.is_pinned()
        and args[0].qmap.is_pinned()
    )


# Shard._split_tensor uses torch.chunk, which dispatches to aten.split.
@OptimState4bit.implements(aten.split.Tensor)
def _(func, types, args, kwargs):
    x, size, dim = fill_defaults(args, 3, [0])
    if dim not in (0, -x.ndim) or x.size(dim) == 0:
        # Dequantize once for all the shards.
        return [x._requantize_slice(v) for v in func(x.dequantize(), size, dim)]
    if size <= 0:
        raise ValueError("split size must be positive")
    return [
        aten.slice.Tensor(x, dim, start, start + size)
        for start in range(0, x.size(dim), size)
    ]


# required by torch.distributed.checkpoint.load when world size changes i.e. re-sharding
@OptimState4bit.implements(aten.slice.Tensor)
def _(func, types, args, kwargs):
    x, dim, start, end, step = fill_defaults(args, 5, [0, None, None, 1])
    if step != 1:
        raise ValueError("Only support aten.slice with step=1")

    start, end, _ = slice(start, end, step).indices(x.size(dim))
    block_size = x.block_size
    if dim not in (0, -x.ndim) or end <= start:
        return x._requantize_slice(func(x.dequantize(), dim, start, end, step))

    # Whole rows can be sliced losslessly if both flattened offsets are
    # block-aligned. Each byte contains two consecutive 4-bit codes.
    stride = math.prod(x.shape[1:])
    begin = start * stride
    # Include the storage padding when slicing to the logical end of a shard.
    stop = x.codes.numel() * 2 if end == x.size(0) else end * stride
    if begin % block_size != 0 or stop % block_size != 0:
        raise ValueError(
            f"Invalid start or end for shape={x.shape} and block_size={block_size}. "
            f"Make sure start and end align with block boundary. "
            f"Received start={start}, end={end}."
        )
    codes = x.codes[begin // 2 : stop // 2]
    scale = x.scale[begin // block_size : stop // block_size]
    shape = (end - start,) + x.shape[1:]
    return OptimState4bit(
        codes, scale, x.qmap.clone(), x.signed, shape, x.dtype, x.second_moment_sr
    )


add_safe_globals([OptimState4bit])
