# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""
FSDP2 all-gather utilities and tensor subclasses for MXFP8 weights.

Transmits quantized MXFP8 payloads (1 byte/elem E4M3/E5M2 data + 1/32 byte/elem
E8M0 block-32 scales = 1.03125 bytes/elem) directly across FSDP2 all-gather with
zero BF16 unpack/dequantization and zero receive-side re-quantization.
"""

import weakref
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils._pytree as pytree
from torch._prims_common import suggest_memory_format
from torch.distributed._tensor import DTensor
from torch.distributed.device_mesh import DeviceMesh

from torchao.prototype.mx_formats.config import (
    MXFP8Dim0CastKernelChoice,
    ScaleCalculationMode,
)
from torchao.prototype.mx_formats.constants import BLOCK_SIZE_DEFAULT
from torchao.prototype.mx_formats.kernels import _triton_kernels_available_on_device
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.utils import (
    from_blocked,
    hp_data_dims_to_swizzled_scale_dims_mx,
    to_blocked,
)
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
from torchao.utils import TorchAOBaseTensor, is_ROCM

aten = torch.ops.aten

_SUPPORTED_FSDP_MXFP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

# FSDP2 shards and pads local tensors using these ops during initialization and
# state_dict loading; preserve the wrapper subclass across them.
_ops_to_preserve_subclass = {
    aten.empty_like.default,
    aten.new_zeros.default,
    aten.slice.Tensor,
    aten.view.default,
    aten.as_strided.default,
    aten._to_copy.default,
    aten._pin_memory.default,
    aten.split.Tensor,
    aten.split_with_sizes.default,
    aten.clone.default,
    aten.t.default,
    aten.transpose.int,
    torch.ops.c10d.scatter_.default,
}


def validate_mxfp8_fsdp_shard_alignment(
    local_shape: Sequence[int],
    block_size: int = BLOCK_SIZE_DEFAULT,
    *,
    outer_size: Optional[Sequence[int]] = None,
    world_size: Optional[int] = None,
    require_both_dims_aligned: bool = True,
) -> None:
    """
    Validate that a local FSDP2 shard satisfies MXFP8 ``block_size=32`` alignment.

    For MXFP8 FSDP2 training, forward GEMMs scale along ``K`` (dim 1) and backward
    ``dgrad`` GEMMs scale along ``N`` (dim 0). Requiring both local shard dimensions
    to be divisible by ``block_size=32`` guarantees every 32-element scaling block
    lies completely within a single rank's shard without cross-rank block splitting.
    """
    if block_size != BLOCK_SIZE_DEFAULT:
        raise ValueError(
            f"MXFP8 FSDP2 all-gather requires block_size={BLOCK_SIZE_DEFAULT}, got {block_size}"
        )
    if len(local_shape) != 2:
        raise ValueError(
            f"MXFP8 FSDP2 all-gather requires a 2D weight shard, got shape {tuple(local_shape)}"
        )
    local_rows, local_cols = int(local_shape[0]), int(local_shape[1])
    if local_rows <= 0 or local_cols <= 0:
        raise ValueError(
            f"MXFP8 FSDP2 all-gather requires non-empty local shard dimensions, got {tuple(local_shape)}"
        )
    if local_cols % block_size != 0:
        raise ValueError(
            f"MXFP8 FSDP2 all-gather requires local shard dim 1 ({local_cols}) to be "
            f"divisible by block_size={block_size}, got local shard shape {tuple(local_shape)}"
        )
    if require_both_dims_aligned and local_rows % block_size != 0:
        raise ValueError(
            f"MXFP8 FSDP2 all-gather requires local shard dim 0 ({local_rows}) to be "
            f"divisible by block_size={block_size}, got local shard shape {tuple(local_shape)}"
        )
    if outer_size is not None:
        if len(outer_size) != 2:
            raise ValueError(
                f"MXFP8 FSDP2 all-gather requires 2D outer_size, got {tuple(outer_size)}"
            )
        outer_rows, outer_cols = int(outer_size[0]), int(outer_size[1])
        if outer_cols % block_size != 0 or (
            require_both_dims_aligned and outer_rows % block_size != 0
        ):
            raise ValueError(
                f"MXFP8 FSDP2 all-gather requires unsharded weight shape {tuple(outer_size)} "
                f"to be divisible by block_size={block_size}"
            )
        if world_size is not None and world_size > 1:
            even_dim0 = (
                local_rows * world_size == outer_rows and local_cols == outer_cols
            )
            even_dim1 = (
                local_cols * world_size == outer_cols and local_rows == outer_rows
            )
            if not (even_dim0 or even_dim1):
                raise ValueError(
                    f"MXFP8 FSDP2 all-gather requires even sharding across world_size={world_size} "
                    f"without FSDP padding, got local shard shape {tuple(local_shape)} "
                    f"and outer_size {tuple(outer_size)}"
                )


def _select_dim0_cast_choice(
    tensor_hp: torch.Tensor,
    elem_dtype: torch.dtype,
    kernel_preference: KernelPreference,
) -> MXFP8Dim0CastKernelChoice:
    if (
        kernel_preference != KernelPreference.EMULATED
        and elem_dtype == torch.float8_e4m3fn
        and tensor_hp.is_cuda
        and tensor_hp.dtype == torch.bfloat16
        and _triton_kernels_available_on_device()
    ):
        return MXFP8Dim0CastKernelChoice.TRITON
    return MXFP8Dim0CastKernelChoice.TORCH


def _resolve_is_swizzled_scales(
    is_swizzled_scales: Optional[bool],
    kernel_preference: KernelPreference,
    device: torch.device,
) -> bool:
    if is_swizzled_scales is not None:
        return is_swizzled_scales
    return (
        kernel_preference == KernelPreference.AUTO
        and device.type == "cuda"
        and not is_ROCM()
    )


def _pack_scale_for_wire(
    scale_e8m0: torch.Tensor,
    rows: int,
    cols: int,
    block_size: int,
    is_swizzled_scales: bool,
) -> Tuple[torch.Tensor, bool]:
    """
    Return a contiguous ``uint8`` scale tensor of exact size ``(rows * cols) // block_size``
    for FSDP2 wire transmission (1/32 byte per element).
    """
    scale_cols = cols // block_size
    scale_u8 = scale_e8m0.view(torch.uint8)
    if is_swizzled_scales:
        if rows % 128 == 0 and cols % 128 == 0:
            scale_m, scale_k = hp_data_dims_to_swizzled_scale_dims_mx(rows, cols)
            return scale_u8.reshape(scale_m, scale_k).contiguous(), True
        # Unswizzle in pure uint8 so wire payload stays exact 1/32 B/el with no tile padding.
        plain_u8 = from_blocked(scale_u8, rows, scale_cols).contiguous()
        return plain_u8, False
    return scale_u8.reshape(rows, scale_cols).contiguous(), False


def _unpack_scale_from_wire(
    scale_u8: torch.Tensor,
    rows: int,
    cols: int,
    block_size: int,
    is_swizzled_scales: bool,
    wire_is_swizzled: bool,
) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """
    Reconstruct ``float8_e8m0fnu`` scale tensor from gathered ``uint8`` wire bytes.
    Returns ``(scale_e8m0, extra_allocated_tensors)``.
    """
    scale_cols = cols // block_size
    if is_swizzled_scales:
        scale_m, scale_k = hp_data_dims_to_swizzled_scale_dims_mx(rows, cols)
        if wire_is_swizzled:
            return scale_u8.reshape(scale_m, scale_k).view(torch.float8_e8m0fnu), ()
        blocked_u8 = to_blocked(scale_u8.reshape(rows, scale_cols)).reshape(
            scale_m, scale_k
        )
        return blocked_u8.view(torch.float8_e8m0fnu), (blocked_u8,)
    return scale_u8.reshape(rows, scale_cols).view(torch.float8_e8m0fnu), ()


def _resolve_fsdp_param_group(
    sharded_local_tensor: torch.Tensor,
    module: Optional[nn.Module],
) -> Any:
    """Lazily resolve and weakref-cache the owning ``FSDPParamGroup`` for ``sharded_local_tensor``."""
    cached_ref = getattr(sharded_local_tensor, "_fsdp_param_group_ref", None)
    if cached_ref is not None:
        pg = cached_ref()
        if pg is not None:
            return pg

    try:
        from torch.distributed._composable_state import _module_state_mapping
        from torch.distributed.fsdp._fully_shard._fsdp_state import (
            FSDPState,
            _get_module_fsdp_state,
        )
    except Exception:
        return None

    candidate_states = []
    if module is not None:
        direct_state = _get_module_fsdp_state(module)
        if direct_state is not None:
            candidate_states.append(direct_state)

    for state_ref in list(_module_state_mapping.values()):
        state = state_ref()
        if isinstance(state, FSDPState) and state not in candidate_states:
            candidate_states.append(state)

    for state in candidate_states:
        param_groups = getattr(state, "_fsdp_param_groups", None) or []
        for pg in param_groups:
            for fsdp_param in getattr(pg, "fsdp_params", ()):
                if (
                    getattr(fsdp_param, "_sharded_local_tensor", None)
                    is sharded_local_tensor
                ):
                    sharded_local_tensor._fsdp_param_group_ref = weakref.ref(pg)
                    return pg
    return None


@dataclass
class _MXFP8ShardCache:
    """
    Mutable cache shared across alias/identity views (``detach``, ``alias``, ``view``,
    ``as_strided``) of a sharded parameter so in-place updates (e.g., ``AdamW`` / ``SGD``
    or ``param.to_local().zero_()``) automatically invalidate cached MXFP8 shards via
    both explicit mutation hooks and ``_version`` / ``data_ptr`` tracking.
    """

    row_qdata: Optional[torch.Tensor] = None
    row_scale_u8: Optional[torch.Tensor] = None
    row_wire_swizzled: bool = False
    col_qdata: Optional[torch.Tensor] = None
    col_scale_u8: Optional[torch.Tensor] = None
    valid: bool = False
    device: Optional[torch.device] = None
    version: int = -1
    data_ptr: int = 0

    def invalidate(self) -> None:
        self.valid = False


@dataclass
class _MXFP8UnshardedViews:
    """
    Mutable container shared across ``as_strided`` / ``detach`` aliases of an unsharded FSDP param.

    Only holds views into FSDP2-managed ``all_gather_outputs`` and ``_unsharded_inner_tensors``
    buffers so ``FSDPParam.free_unsharded_param()`` releases 100% of unsharded storage on reshard.
    """

    row_qdata: Optional[torch.Tensor] = None
    row_scale_e8m0: Optional[torch.Tensor] = None
    persistent_row_scale_e8m0: Optional[torch.Tensor] = None
    col_qdata: Optional[torch.Tensor] = None
    col_scale_u8: Optional[torch.Tensor] = None

    def update(
        self,
        *,
        row_qdata: Optional[torch.Tensor],
        row_scale_e8m0: Optional[torch.Tensor],
        col_qdata: Optional[torch.Tensor],
        col_scale_u8: Optional[torch.Tensor],
    ) -> None:
        self.row_qdata = row_qdata
        self.row_scale_e8m0 = row_scale_e8m0
        self.col_qdata = col_qdata
        self.col_scale_u8 = col_scale_u8


class MXFP8AllGatherWeightTensor(TorchAOBaseTensor):
    """
    Unsharded MXFP8 weight wrapper produced by ``WeightWithDynamicMXFP8CastTensor.fsdp_post_all_gather``.

    Holds gathered FP8 E4M3/E5M2 payloads and E8M0 block-32 scales directly without
    dequantizing to BF16 or re-quantizing on the receive side.
    """

    @staticmethod
    def __new__(
        cls,
        orig_shape: Tuple[int, int],
        param_dtype: torch.dtype,
        device: torch.device,
        *,
        elem_dtype: torch.dtype = torch.float8_e4m3fn,
        block_size: int = BLOCK_SIZE_DEFAULT,
        scaling_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        wgrad_with_hp: bool = False,
        is_swizzled_scales: bool = False,
        views: Optional[_MXFP8UnshardedViews] = None,
        strides: Optional[Tuple[int, ...]] = None,
        storage_offset: int = 0,
    ):
        if strides is None:
            strides = (orig_shape[1], 1)
        self = torch.Tensor._make_wrapper_subclass(
            cls,
            orig_shape,
            strides=strides,
            storage_offset=storage_offset,
            dtype=param_dtype,
            device=device,
            requires_grad=False,
        )
        self._elem_dtype = elem_dtype
        self._block_size = block_size
        self._scaling_mode = scaling_mode
        self._kernel_preference = kernel_preference
        self._wgrad_with_hp = wgrad_with_hp
        self._is_swizzled_scales = is_swizzled_scales
        self._views = views if views is not None else _MXFP8UnshardedViews()
        return self

    def update_from_all_gather(
        self,
        *,
        row_qdata: Optional[torch.Tensor],
        row_scale_e8m0: Optional[torch.Tensor],
        col_qdata: Optional[torch.Tensor],
        col_scale_u8: Optional[torch.Tensor],
    ) -> None:
        self._views.update(
            row_qdata=row_qdata,
            row_scale_e8m0=row_scale_e8m0,
            col_qdata=col_qdata,
            col_scale_u8=col_scale_u8,
        )

    def has_row_mx(self) -> bool:
        return (
            self._views.row_qdata is not None and self._views.row_scale_e8m0 is not None
        )

    def has_col_mx(self) -> bool:
        return (
            self._views.col_qdata is not None and self._views.col_scale_u8 is not None
        )

    def row_mx(self) -> MXTensor:
        """Return the unsharded rowwise ``MXTensor`` of shape ``(N, K)`` for forward GEMM."""
        if not self.has_row_mx():
            raise RuntimeError(
                "MXFP8AllGatherWeightTensor does not hold rowwise MXFP8 data in this pass "
                "(for example, recompute-forward during PRE_BACKWARD under activation "
                "checkpointing with reshard_after_forward=True). Set "
                "fsdp_all_gather_both_orientations=True on MXFP8Linear / MXFP8TrainingOpConfig "
                "(or all_gather_both_orientations=True on WeightWithDynamicMXFP8CastTensor)."
            )
        assert self._views.row_qdata is not None
        assert self._views.row_scale_e8m0 is not None
        return MXTensor(
            self._views.row_qdata,
            self._views.row_scale_e8m0,
            self._elem_dtype,
            self._block_size,
            self.dtype,
            self._kernel_preference,
            None,
            self._is_swizzled_scales,
        )

    def col_mx(self) -> MXTensor:
        """
        Return the unsharded colwise ``MXTensor`` of shape ``(K, N)`` for backward ``dgrad`` GEMM.

        Performs only a 1-byte layout transpose on gathered ``(N, K)`` FP8 codes and
        ``(N // 32, K)`` E8M0 scales with zero BF16 unpack and zero re-quantization, without
        retaining newly allocated buffers on the persistent unsharded parameter across resharding.
        """
        if not self.has_col_mx():
            raise RuntimeError(
                "MXFP8AllGatherWeightTensor does not hold colwise MXFP8 data in this pass"
            )
        assert self._views.col_qdata is not None
        assert self._views.col_scale_u8 is not None
        qdata_kn = self._views.col_qdata.t().contiguous()
        scale_kn_u8 = self._views.col_scale_u8.t().contiguous()
        if self._is_swizzled_scales:
            k_dim, n_dim = qdata_kn.shape
            scale_m, scale_k = hp_data_dims_to_swizzled_scale_dims_mx(k_dim, n_dim)
            scale_e8m0 = (
                to_blocked(scale_kn_u8)
                .reshape(scale_m, scale_k)
                .view(torch.float8_e8m0fnu)
            )
        else:
            scale_e8m0 = scale_kn_u8.view(torch.float8_e8m0fnu)
        return MXTensor(
            qdata_kn,
            scale_e8m0,
            self._elem_dtype,
            self._block_size,
            self.dtype,
            self._kernel_preference,
            None,
            self._is_swizzled_scales,
        )

    def dequantize(self, output_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        target_dtype = output_dtype if output_dtype is not None else self.dtype
        if self.has_row_mx():
            return self.row_mx().dequantize(target_dtype)
        if self.has_col_mx():
            return self.col_mx().dequantize(target_dtype).t().contiguous()
        raise RuntimeError("MXFP8AllGatherWeightTensor has no active MXFP8 views")

    def __repr__(self) -> str:
        return (
            f"MXFP8AllGatherWeightTensor(shape={tuple(self.shape)}, dtype={self.dtype}, "
            f"elem_dtype={self._elem_dtype}, block_size={self._block_size}, "
            f"has_row={self.has_row_mx()}, has_col={self.has_col_mx()})"
        )

    def __tensor_flatten__(self):
        tensors = []
        if self._views.row_qdata is not None:
            tensors.append("_row_qdata_flat")
        if self._views.row_scale_e8m0 is not None:
            tensors.append("_row_scale_flat")
        if self._views.persistent_row_scale_e8m0 is not None:
            tensors.append("_persistent_row_scale_flat")
        if self._views.col_qdata is not None:
            tensors.append("_col_qdata_flat")
        if self._views.col_scale_u8 is not None:
            tensors.append("_col_scale_flat")
        meta = {
            "orig_shape": (int(self.shape[0]), int(self.shape[1])),
            "param_dtype": self.dtype,
            "device": self.device,
            "elem_dtype": self._elem_dtype,
            "block_size": self._block_size,
            "scaling_mode": self._scaling_mode,
            "kernel_preference": self._kernel_preference,
            "wgrad_with_hp": self._wgrad_with_hp,
            "is_swizzled_scales": self._is_swizzled_scales,
        }
        return tensors, meta

    def __getattr__(self, name: str):
        if name == "_row_qdata_flat":
            return self._views.row_qdata
        if name == "_row_scale_flat":
            return self._views.row_scale_e8m0
        if name == "_persistent_row_scale_flat":
            return self._views.persistent_row_scale_e8m0
        if name == "_col_qdata_flat":
            return self._views.col_qdata
        if name == "_col_scale_flat":
            return self._views.col_scale_u8
        raise AttributeError(f"{type(self).__name__} has no attribute {name!r}")

    @classmethod
    def __tensor_unflatten__(
        cls, inner_tensors, flatten_spec, outer_size, outer_stride
    ):
        views = _MXFP8UnshardedViews(
            row_qdata=inner_tensors.get("_row_qdata_flat"),
            row_scale_e8m0=inner_tensors.get("_row_scale_flat"),
            persistent_row_scale_e8m0=inner_tensors.get("_persistent_row_scale_flat"),
            col_qdata=inner_tensors.get("_col_qdata_flat"),
            col_scale_u8=inner_tensors.get("_col_scale_flat"),
        )
        shape = (
            (int(outer_size[0]), int(outer_size[1]))
            if outer_size is not None
            else flatten_spec["orig_shape"]
        )
        return cls(
            shape,
            flatten_spec["param_dtype"],
            flatten_spec["device"],
            elem_dtype=flatten_spec["elem_dtype"],
            block_size=flatten_spec["block_size"],
            scaling_mode=flatten_spec["scaling_mode"],
            kernel_preference=flatten_spec["kernel_preference"],
            wgrad_with_hp=flatten_spec["wgrad_with_hp"],
            is_swizzled_scales=flatten_spec["is_swizzled_scales"],
            views=views,
            strides=outer_stride,
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in (F.linear, torch.mm, torch.matmul, torch.addmm):
            from torchao.prototype.moe_training.mxfp8_linear import (
                _to_mxfp8_then_scaled_mm,
            )

            if func is F.linear:
                inp, weight = args[0], args[1]
                bias = args[2] if len(args) > 2 else kwargs.get("bias", None)
                assert isinstance(weight, cls)
                out = _to_mxfp8_then_scaled_mm(
                    inp,
                    weight,
                    kernel_preference=weight._kernel_preference,
                    scale_calculation_mode=weight._scaling_mode,
                    wgrad_with_hp=weight._wgrad_with_hp,
                )
                if bias is not None:
                    out = out + bias.to(out.dtype)
                return out
            if func is torch.addmm:
                bias, inp, weight_t = args[0], args[1], args[2]
                weight = weight_t.t() if isinstance(weight_t, cls) else weight_t
                assert isinstance(weight, cls)
                out = _to_mxfp8_then_scaled_mm(
                    inp,
                    weight,
                    kernel_preference=weight._kernel_preference,
                    scale_calculation_mode=weight._scaling_mode,
                    wgrad_with_hp=weight._wgrad_with_hp,
                )
                return out + bias.to(out.dtype)
            inp, weight_t = args[0], args[1]
            weight = weight_t.t() if isinstance(weight_t, cls) else weight_t
            assert isinstance(weight, cls)
            return _to_mxfp8_then_scaled_mm(
                inp,
                weight,
                kernel_preference=weight._kernel_preference,
                scale_calculation_mode=weight._scaling_mode,
                wgrad_with_hp=weight._wgrad_with_hp,
            )

        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in (aten.detach.default, aten.alias.default):
            x = args[0]
            return cls(
                (int(x.shape[0]), int(x.shape[1])),
                x.dtype,
                x.device,
                elem_dtype=x._elem_dtype,
                block_size=x._block_size,
                scaling_mode=x._scaling_mode,
                kernel_preference=x._kernel_preference,
                wgrad_with_hp=x._wgrad_with_hp,
                is_swizzled_scales=x._is_swizzled_scales,
                views=x._views,
                strides=x.stride(),
                storage_offset=x.storage_offset(),
            )
        if func is aten.as_strided.default:
            x, size, stride = args[0], args[1], args[2]
            storage_offset = args[3] if len(args) > 3 else x.storage_offset()
            return cls(
                (int(size[0]), int(size[1])),
                x.dtype,
                x.device,
                elem_dtype=x._elem_dtype,
                block_size=x._block_size,
                scaling_mode=x._scaling_mode,
                kernel_preference=x._kernel_preference,
                wgrad_with_hp=x._wgrad_with_hp,
                is_swizzled_scales=x._is_swizzled_scales,
                views=x._views,
                strides=tuple(int(s) for s in stride),
                storage_offset=int(storage_offset),
            )
        if func is aten.t.default:
            x = args[0]
            return cls(
                (int(x.shape[1]), int(x.shape[0])),
                x.dtype,
                x.device,
                elem_dtype=x._elem_dtype,
                block_size=x._block_size,
                scaling_mode=x._scaling_mode,
                kernel_preference=x._kernel_preference,
                wgrad_with_hp=x._wgrad_with_hp,
                is_swizzled_scales=x._is_swizzled_scales,
                views=x._views,
                strides=(x.stride(1), x.stride(0)),
                storage_offset=x.storage_offset(),
            )
        raise NotImplementedError(
            f"{cls.__name__} does not implement dispatch for {func}"
        )


class WeightWithDynamicMXFP8CastTensor(TorchAOBaseTensor):
    """
    Sharded master weight wrapper for True MXFP8-resident FSDP2 all-gather.

    Mirrors ``torchao.float8.fsdp_utils.WeightWithDynamicFloat8CastTensor``:
    - Stores the sharded high-precision (BF16/FP32) master weight for optimizer updates.
    - Caches quantized local MXFP8 shards (rowwise ``1x32`` and colwise ``32x1``),
      automatically refreshed when the master weight version changes or explicitly via
      :func:`precompute_mxfp8_shards_for_fsdp`.
    - Transmits ``1.03125`` bytes/elem (1 B FP8 + 1/32 B E8M0 scale) per FSDP2
      all-gather when ``reshard_after_forward=True`` (rowwise in forward, colwise in
      backward) and reconstructs :class:`MXFP8AllGatherWeightTensor` with zero BF16
      unpack/dequantization and zero receive-side re-quantization.
    """

    @staticmethod
    def __new__(
        cls,
        tensor: torch.Tensor,
        *,
        elem_dtype: torch.dtype = torch.float8_e4m3fn,
        block_size: int = BLOCK_SIZE_DEFAULT,
        scaling_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        wgrad_with_hp: bool = False,
        is_swizzled_scales: Optional[bool] = None,
        all_gather_both_orientations: bool = False,
        _cache: Optional[_MXFP8ShardCache] = None,
    ):
        if elem_dtype not in _SUPPORTED_FSDP_MXFP8_DTYPES:
            raise ValueError(
                f"WeightWithDynamicMXFP8CastTensor supports elem_dtype in "
                f"{_SUPPORTED_FSDP_MXFP8_DTYPES}, got {elem_dtype}"
            )
        if block_size != BLOCK_SIZE_DEFAULT:
            raise ValueError(
                f"WeightWithDynamicMXFP8CastTensor requires block_size={BLOCK_SIZE_DEFAULT}, got {block_size}"
            )
        return torch.Tensor._make_wrapper_subclass(
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            memory_format=suggest_memory_format(tensor),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            pin_memory=tensor.is_pinned(),
            requires_grad=tensor.requires_grad,
        )

    def __init__(
        self,
        tensor: torch.Tensor,
        *,
        elem_dtype: torch.dtype = torch.float8_e4m3fn,
        block_size: int = BLOCK_SIZE_DEFAULT,
        scaling_mode: ScaleCalculationMode = ScaleCalculationMode.RCEIL,
        kernel_preference: KernelPreference = KernelPreference.AUTO,
        wgrad_with_hp: bool = False,
        is_swizzled_scales: Optional[bool] = None,
        all_gather_both_orientations: bool = False,
        _cache: Optional[_MXFP8ShardCache] = None,
    ):
        self._tensor = tensor
        self._elem_dtype = elem_dtype
        self._block_size = block_size
        self._scaling_mode = scaling_mode
        self._kernel_preference = kernel_preference
        self._wgrad_with_hp = wgrad_with_hp
        self._is_swizzled_scales = is_swizzled_scales
        self._all_gather_both_orientations = all_gather_both_orientations
        self._cache = _cache if _cache is not None else _MXFP8ShardCache()
        self._fsdp_param_group_ref: Optional[weakref.ReferenceType[Any]] = None

    def _config_kwargs(self) -> dict[str, Any]:
        return {
            "elem_dtype": self._elem_dtype,
            "block_size": self._block_size,
            "scaling_mode": self._scaling_mode,
            "kernel_preference": self._kernel_preference,
            "wgrad_with_hp": self._wgrad_with_hp,
            "is_swizzled_scales": self._is_swizzled_scales,
            "all_gather_both_orientations": self._all_gather_both_orientations,
        }

    def _invalidate_cache(self) -> None:
        self._cache.invalidate()

    def _has_valid_cache(self) -> bool:
        return (
            self._cache.valid
            and self._cache.row_qdata is not None
            and self._cache.row_scale_u8 is not None
            and self._cache.col_qdata is not None
            and self._cache.col_scale_u8 is not None
            and self._cache.device == self._tensor.device
            and self._cache.version == self._tensor._version
            and self._cache.data_ptr == self._tensor.data_ptr()
        )

    @torch.no_grad()
    def refresh_mxfp8_shards(self) -> None:
        """Quantize the local master weight shard into cached rowwise and colwise MXFP8 shards."""
        validate_mxfp8_fsdp_shard_alignment(
            self._tensor.shape,
            self._block_size,
            require_both_dims_aligned=True,
        )
        local_hp = self._tensor.detach()
        if local_hp.dtype not in (torch.bfloat16, torch.float32):
            local_hp = local_hp.to(torch.bfloat16)
        local_hp_c = local_hp.contiguous()
        rows, cols = int(local_hp_c.shape[0]), int(local_hp_c.shape[1])
        swizzled = _resolve_is_swizzled_scales(
            self._is_swizzled_scales,
            self._kernel_preference,
            local_hp_c.device,
        )

        dim0_choice = _select_dim0_cast_choice(
            local_hp_c,
            self._elem_dtype,
            self._kernel_preference,
        )
        row_mx = MXTensor.to_mx(
            local_hp_c,
            self._elem_dtype,
            block_size=self._block_size,
            scaling_mode=self._scaling_mode,
            kernel_preference=self._kernel_preference,
            is_swizzled_scales=swizzled,
            mxfp8_dim0_cast_kernel_choice=dim0_choice,
        )
        self._cache.row_qdata = row_mx.qdata.contiguous()
        self._cache.row_scale_u8, self._cache.row_wire_swizzled = _pack_scale_for_wire(
            row_mx.scale,
            rows,
            cols,
            self._block_size,
            swizzled,
        )

        local_hp_t_c = local_hp_c.t().contiguous()
        dim1_as_dim0_choice = _select_dim0_cast_choice(
            local_hp_t_c,
            self._elem_dtype,
            self._kernel_preference,
        )
        col_mx_t = MXTensor.to_mx(
            local_hp_t_c,
            self._elem_dtype,
            block_size=self._block_size,
            scaling_mode=self._scaling_mode,
            kernel_preference=self._kernel_preference,
            is_swizzled_scales=False,
            mxfp8_dim0_cast_kernel_choice=dim1_as_dim0_choice,
        )
        # Store colwise shard with dim 0 = N_local so FSDP2 dim-0 all-gather concatenates cleanly.
        self._cache.col_qdata = col_mx_t.qdata.t().contiguous()
        self._cache.col_scale_u8 = col_mx_t.scale.view(torch.uint8).t().contiguous()
        self._cache.device = self._tensor.device
        self._cache.version = self._tensor._version
        self._cache.data_ptr = self._tensor.data_ptr()
        self._cache.valid = True

    def __repr__(self) -> str:
        return (
            f"WeightWithDynamicMXFP8CastTensor(tensor={self._tensor}, "
            f"elem_dtype={self._elem_dtype}, block_size={self._block_size}, "
            f"scaling_mode={self._scaling_mode}, kernel_preference={self._kernel_preference})"
        )

    def __tensor_flatten__(self):
        return ["_tensor"], self._config_kwargs()

    @classmethod
    def __tensor_unflatten__(
        cls, inner_tensors, flatten_spec, outer_size, outer_stride
    ):
        return cls(inner_tensors["_tensor"], **flatten_spec)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in (F.linear, torch.mm, torch.matmul, torch.addmm):
            from torchao.prototype.moe_training.mxfp8_linear import (
                _to_mxfp8_then_scaled_mm,
            )

            if func is F.linear:
                inp, weight = args[0], args[1]
                bias = args[2] if len(args) > 2 else kwargs.get("bias", None)
                assert isinstance(weight, cls)
                out = _to_mxfp8_then_scaled_mm(
                    inp,
                    weight._tensor,
                    kernel_preference=weight._kernel_preference,
                    scale_calculation_mode=weight._scaling_mode,
                    wgrad_with_hp=weight._wgrad_with_hp,
                )
                if bias is not None:
                    out = out + bias.to(out.dtype)
                return out
            if func is torch.addmm:
                bias, inp, weight_t = args[0], args[1], args[2]
                weight = weight_t.t() if isinstance(weight_t, cls) else weight_t
                assert isinstance(weight, cls)
                out = _to_mxfp8_then_scaled_mm(
                    inp,
                    weight._tensor,
                    kernel_preference=weight._kernel_preference,
                    scale_calculation_mode=weight._scaling_mode,
                    wgrad_with_hp=weight._wgrad_with_hp,
                )
                return out + bias.to(out.dtype)
            inp, weight_t = args[0], args[1]
            weight = weight_t.t() if isinstance(weight_t, cls) else weight_t
            assert isinstance(weight, cls)
            return _to_mxfp8_then_scaled_mm(
                inp,
                weight._tensor,
                kernel_preference=weight._kernel_preference,
                scale_calculation_mode=weight._scaling_mode,
                wgrad_with_hp=weight._wgrad_with_hp,
            )

        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if kwargs is None:
            kwargs = {}
        if func in (aten.detach.default, aten.alias.default):
            src = args[0]
            out_wrapper = cls(
                func(src._tensor),
                _cache=src._cache,
                **src._config_kwargs(),
            )
            out_wrapper._fsdp_param_group_ref = src._fsdp_param_group_ref
            return out_wrapper

        if func in (aten.view.default, aten.as_strided.default) and isinstance(
            args[0], cls
        ):
            src = args[0]
            out_tensor = func(src._tensor, *args[1:], **kwargs)
            same_view = (
                out_tensor.shape == src._tensor.shape
                and out_tensor.stride() == src._tensor.stride()
                and out_tensor.storage_offset() == src._tensor.storage_offset()
            )
            out_wrapper = cls(
                out_tensor,
                _cache=src._cache if same_view else None,
                **src._config_kwargs(),
            )
            if same_view:
                out_wrapper._fsdp_param_group_ref = src._fsdp_param_group_ref
            return out_wrapper

        if func is aten.copy_.default:
            dst = args[0]
            src = args[1]
            src_tensor = (
                src._tensor
                if isinstance(src, WeightWithDynamicMXFP8CastTensor)
                else src
            )
            dst._tensor.copy_(src_tensor, *args[2:], **kwargs)
            dst._invalidate_cache()
            return dst

        cfg: Optional[dict[str, Any]] = None
        is_mutable = bool(getattr(getattr(func, "_schema", None), "is_mutable", False))

        def unwrap(t: WeightWithDynamicMXFP8CastTensor) -> torch.Tensor:
            nonlocal cfg
            t_cfg = t._config_kwargs()
            if cfg is None:
                cfg = t_cfg
            else:
                assert cfg == t_cfg
            if is_mutable:
                t._invalidate_cache()
            return t._tensor

        args_unwrapped, kwargs_unwrapped = pytree.tree_map_only(
            WeightWithDynamicMXFP8CastTensor, unwrap, (args, kwargs)
        )
        out = func(*args_unwrapped, **kwargs_unwrapped)
        if func not in _ops_to_preserve_subclass:
            return out
        assert cfg is not None
        return pytree.tree_map_only(
            torch.Tensor,
            lambda x: cls(x, **cfg),
            out,
        )

    def fsdp_pre_all_gather(
        self,
        mesh: DeviceMesh,
        outer_size: Optional[torch.Size] = None,
        outer_stride: Optional[Tuple[int, ...]] = None,
        module: Optional[nn.Module] = None,
        mp_policy: Optional[Any] = None,
    ) -> Tuple[Tuple[torch.Tensor, ...], Any]:
        world_size = mesh.size() if mesh is not None else None
        validate_mxfp8_fsdp_shard_alignment(
            self._tensor.shape,
            self._block_size,
            outer_size=outer_size,
            world_size=world_size,
            require_both_dims_aligned=True,
        )
        if not self._has_valid_cache():
            self.refresh_mxfp8_shards()

        assert (
            self._cache.row_qdata is not None and self._cache.row_scale_u8 is not None
        )
        assert (
            self._cache.col_qdata is not None and self._cache.col_scale_u8 is not None
        )

        inferred_outer = (
            (int(outer_size[0]), int(outer_size[1]))
            if outer_size is not None
            else (
                int(self._tensor.shape[0]) * (world_size or 1),
                int(self._tensor.shape[1]),
            )
        )

        param_group = _resolve_fsdp_param_group(self, module)
        reshard_after_forward = (
            bool(getattr(param_group, "_reshard_after_forward", True))
            if param_group is not None
            else True
        )

        if self._all_gather_both_orientations or not reshard_after_forward:
            all_gather_inputs = (
                self._cache.row_qdata,
                self._cache.row_scale_u8,
                self._cache.col_qdata,
                self._cache.col_scale_u8,
            )
            mode = "both"
        else:
            from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

            training_state = (
                getattr(param_group, "_training_state", None)
                if param_group is not None
                else None
            )
            if training_state == TrainingState.PRE_BACKWARD:
                all_gather_inputs = (self._cache.col_qdata, self._cache.col_scale_u8)
                mode = "col"
            else:
                all_gather_inputs = (self._cache.row_qdata, self._cache.row_scale_u8)
                mode = "row"

        metadata = (inferred_outer, mode, self._cache.row_wire_swizzled)
        return all_gather_inputs, metadata

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: Tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> Optional[Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]]:
        orig_shape, mode, row_wire_swizzled = metadata
        orig_rows, orig_cols = int(orig_shape[0]), int(orig_shape[1])

        row_qdata: Optional[torch.Tensor] = None
        row_scale_e8m0: Optional[torch.Tensor] = None
        col_qdata: Optional[torch.Tensor] = None
        col_scale_u8: Optional[torch.Tensor] = None
        extra_tensors: list[torch.Tensor] = []
        first_dev = all_gather_outputs[0].device
        swizzled = _resolve_is_swizzled_scales(
            self._is_swizzled_scales,
            self._kernel_preference,
            first_dev,
        )

        if mode == "row":
            row_qdata, row_scale_wire = all_gather_outputs
            row_scale_e8m0, extra = _unpack_scale_from_wire(
                row_scale_wire,
                orig_rows,
                orig_cols,
                self._block_size,
                swizzled,
                row_wire_swizzled,
            )
            extra_tensors.extend(extra)
            device = row_qdata.device
        elif mode == "col":
            col_qdata, col_scale_u8 = all_gather_outputs
            col_scale_u8 = col_scale_u8.reshape(
                orig_rows // self._block_size, orig_cols
            )
            device = col_qdata.device
        elif mode == "both":
            row_qdata, row_scale_wire, col_qdata, col_scale_u8 = all_gather_outputs
            row_scale_e8m0, extra = _unpack_scale_from_wire(
                row_scale_wire,
                orig_rows,
                orig_cols,
                self._block_size,
                swizzled,
                row_wire_swizzled,
            )
            extra_tensors.extend(extra)
            col_scale_u8 = col_scale_u8.reshape(
                orig_rows // self._block_size, orig_cols
            )
            device = row_qdata.device
        else:
            raise ValueError(f"Unexpected MXFP8 FSDP all-gather mode: {mode!r}")

        if out is not None:
            target = out._local_tensor if isinstance(out, DTensor) else out
            if not isinstance(target, MXFP8AllGatherWeightTensor):
                raise RuntimeError(
                    f"Expected MXFP8AllGatherWeightTensor or DTensor(_local_tensor=MXFP8AllGatherWeightTensor), "
                    f"got {type(out)}"
                )
            if (
                extra_tensors
                and target._views.persistent_row_scale_e8m0 is not None
                and row_scale_e8m0 is not None
            ):
                target._views.persistent_row_scale_e8m0.view(torch.uint8).copy_(
                    row_scale_e8m0.view(torch.uint8)
                )
                row_scale_e8m0 = target._views.persistent_row_scale_e8m0
            target.update_from_all_gather(
                row_qdata=row_qdata,
                row_scale_e8m0=row_scale_e8m0,
                col_qdata=col_qdata,
                col_scale_u8=col_scale_u8,
            )
            return None

        persistent_row_scale_e8m0: Optional[torch.Tensor] = None
        if swizzled and not row_wire_swizzled:
            if extra_tensors and row_scale_e8m0 is not None:
                persistent_row_scale_e8m0 = row_scale_e8m0
            else:
                scale_m, scale_k = hp_data_dims_to_swizzled_scale_dims_mx(
                    orig_rows, orig_cols
                )
                persistent_u8 = torch.empty(
                    (scale_m, scale_k), dtype=torch.uint8, device=device
                )
                extra_tensors.append(persistent_u8)
                persistent_row_scale_e8m0 = persistent_u8.view(torch.float8_e8m0fnu)

        views = _MXFP8UnshardedViews(
            row_qdata=row_qdata,
            row_scale_e8m0=row_scale_e8m0,
            persistent_row_scale_e8m0=persistent_row_scale_e8m0,
            col_qdata=col_qdata,
            col_scale_u8=col_scale_u8,
        )
        unsharded = MXFP8AllGatherWeightTensor(
            (orig_rows, orig_cols),
            param_dtype,
            device,
            elem_dtype=self._elem_dtype,
            block_size=self._block_size,
            scaling_mode=self._scaling_mode,
            kernel_preference=self._kernel_preference,
            wgrad_with_hp=self._wgrad_with_hp,
            is_swizzled_scales=swizzled,
            views=views,
        )
        return unsharded, tuple(extra_tensors)


@torch.no_grad()
def precompute_mxfp8_shards_for_fsdp(module: nn.Module) -> int:
    """
    Pre-quantize local MXFP8 rowwise and colwise shards for all FSDP2-sharded
    :class:`WeightWithDynamicMXFP8CastTensor` parameters in ``module``.

    Mirrors :func:`torchao.float8.fsdp_utils.precompute_float8_dynamic_scale_for_fsdp`:
    call once after ``fully_shard(model)`` and optionally after each ``optimizer.step()``
    so ``fsdp_pre_all_gather`` transmits already-resident MXFP8 shards with zero
    online quantization during forward and backward.

    Returns:
        Number of sharded MXFP8 weight parameters refreshed.
    """
    refreshed = 0
    seen: set[int] = set()
    for param in module.parameters():
        local = param._local_tensor if isinstance(param, DTensor) else param
        if (
            isinstance(local, WeightWithDynamicMXFP8CastTensor)
            and id(local) not in seen
        ):
            seen.add(id(local))
            local.refresh_mxfp8_shards()
            refreshed += 1
    return refreshed


torch.serialization.add_safe_globals(
    [
        WeightWithDynamicMXFP8CastTensor,
        MXFP8AllGatherWeightTensor,
    ]
)
