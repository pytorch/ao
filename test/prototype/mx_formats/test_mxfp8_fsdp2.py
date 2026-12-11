# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import copy
import json
import os
from contextlib import contextmanager
from typing import Any, Sequence

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed._tensor import DTensor
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather
from torch.utils.checkpoint import checkpoint

import torchao.prototype.mx_formats.mx_tensor as mx_tensor_mod
from torchao.prototype.moe_training.config import (
    MXFP8TrainingOpConfig,
    MXFP8TrainingRecipe,
)
from torchao.prototype.moe_training.mxfp8_linear import MXFP8Linear
from torchao.prototype.mx_formats import (
    MXDynamicActivationMXWeightConfig,
    MXFP8AllGatherWeightTensor,
    MXTensor,
    ScaleCalculationMode,
    WeightWithDynamicMXFP8CastTensor,
    precompute_mxfp8_shards_for_fsdp,
    validate_mxfp8_fsdp_shard_alignment,
)
from torchao.quantization import quantize_
from torchao.quantization.quantize_.common.kernel_preference import KernelPreference
from torchao.utils import is_sm_at_least_100


class _FakeMesh:
    def __init__(self, world_size: int) -> None:
        self._world_size = world_size

    def size(self) -> int:
        return self._world_size


class _CountingAllGather(AllGather):
    """Wraps standard ``dist.all_gather_single`` to record actual collective wire bytes."""

    def __init__(self) -> None:
        self.output_bytes: list[int] = []
        self.input_bytes: list[int] = []

    def reset(self) -> None:
        self.output_bytes.clear()
        self.input_bytes.clear()

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.empty(size, dtype=dtype, device=device)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
    ) -> dist.Work | None:
        self.output_bytes.append(int(output_tensor.nbytes))
        self.input_bytes.append(int(input_tensor.nbytes))
        return dist.all_gather_single(
            output_tensor,
            input_tensor,
            group=group,
            async_op=async_op,
        )


@contextmanager
def _spy_mxfp8_conversions(weight_shapes: set[tuple[int, int]] | None = None):
    """Spy on ``MXTensor.dequantize``, ``to_dtype``, and ``MXTensor.to_mx`` calls."""
    counters = {
        "dequantize_calls": 0,
        "to_dtype_calls": 0,
        "to_mx_total_calls": 0,
        "to_mx_weight_calls": 0,
        "shard_refresh_calls": 0,
    }
    orig_dequantize = MXTensor.dequantize
    orig_to_dtype = mx_tensor_mod.to_dtype
    orig_to_mx = MXTensor.to_mx
    orig_refresh = WeightWithDynamicMXFP8CastTensor.refresh_mxfp8_shards

    def wrapped_dequantize(self, *args, **kwargs):
        counters["dequantize_calls"] += 1
        return orig_dequantize(self, *args, **kwargs)

    def wrapped_to_dtype(*args, **kwargs):
        counters["to_dtype_calls"] += 1
        return orig_to_dtype(*args, **kwargs)

    def wrapped_to_mx(data_hp, *args, **kwargs):
        counters["to_mx_total_calls"] += 1
        shape_2d = (
            (int(data_hp.shape[0]), int(data_hp.shape[1]))
            if data_hp.ndim == 2
            else None
        )
        if weight_shapes is not None and shape_2d in weight_shapes:
            counters["to_mx_weight_calls"] += 1
        return orig_to_mx(data_hp, *args, **kwargs)

    def wrapped_refresh(self, *args, **kwargs):
        counters["shard_refresh_calls"] += 1
        return orig_refresh(self, *args, **kwargs)

    MXTensor.dequantize = wrapped_dequantize  # type: ignore[method-assign]
    mx_tensor_mod.to_dtype = wrapped_to_dtype
    MXTensor.to_mx = staticmethod(wrapped_to_mx)  # type: ignore[assignment]
    WeightWithDynamicMXFP8CastTensor.refresh_mxfp8_shards = wrapped_refresh  # type: ignore[method-assign]
    try:
        yield counters
    finally:
        MXTensor.dequantize = orig_dequantize  # type: ignore[method-assign]
        mx_tensor_mod.to_dtype = orig_to_dtype
        MXTensor.to_mx = orig_to_mx  # type: ignore[assignment]
        WeightWithDynamicMXFP8CastTensor.refresh_mxfp8_shards = orig_refresh  # type: ignore[method-assign]


def _collect_tensor_storage_bytes(obj: Any, seen_ptrs: set[int]) -> int:
    """Sum unique non-zero untyped storage bytes across ``obj`` and any nested views."""
    if obj is None:
        return 0
    if isinstance(obj, DTensor):
        return _collect_tensor_storage_bytes(obj._local_tensor, seen_ptrs)
    if isinstance(obj, MXFP8AllGatherWeightTensor):
        total = 0
        for val in vars(obj._views).values():
            total += _collect_tensor_storage_bytes(val, seen_ptrs)
        return total
    if isinstance(obj, MXTensor):
        return _collect_tensor_storage_bytes(
            obj.qdata, seen_ptrs
        ) + _collect_tensor_storage_bytes(obj.scale, seen_ptrs)
    if isinstance(obj, torch.Tensor):
        st = obj.untyped_storage()
        nbytes = int(st.nbytes())
        if nbytes == 0:
            return 0
        key = int(st.data_ptr())
        if key in seen_ptrs:
            return 0
        seen_ptrs.add(key)
        return nbytes
    if isinstance(obj, (list, tuple)):
        return sum(_collect_tensor_storage_bytes(x, seen_ptrs) for x in obj)
    return 0


def _live_unsharded_param_bytes(module: nn.Module) -> int:
    """Return total live unsharded storage bytes across all ``FSDPParam`` instances in ``module``."""
    from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

    seen_ptrs: set[int] = set()
    total = 0
    visited_mods: set[int] = set()
    for submod in module.modules():
        if id(submod) in visited_mods:
            continue
        visited_mods.add(id(submod))
        state = _get_module_fsdp_state(submod)
        if state is None:
            continue
        pg = getattr(state, "_fsdp_param_group", None)
        if pg is None:
            continue
        for fsdp_param in getattr(pg, "fsdp_params", ()):
            total += _collect_tensor_storage_bytes(
                getattr(fsdp_param, "all_gather_outputs", ()), seen_ptrs
            )
            total += _collect_tensor_storage_bytes(
                getattr(fsdp_param, "_unsharded_inner_tensors", ()), seen_ptrs
            )
            if hasattr(fsdp_param, "_unsharded_param"):
                total += _collect_tensor_storage_bytes(
                    fsdp_param._unsharded_param, seen_ptrs
                )
    return total


# ---------------------------------------------------------------------------
# Unit tests (CPU / single-process)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("elem_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("is_swizzled_scales", [False, True])
@pytest.mark.parametrize(
    "rows,cols,world_size", [(128, 256, 2), (256, 128, 2), (128, 128, 2)]
)
def test_mxtensor_fsdp_hooks_roundtrip_and_wire_bytes(
    elem_dtype: torch.dtype,
    is_swizzled_scales: bool,
    rows: int,
    cols: int,
    world_size: int,
):
    torch.manual_seed(0)
    hp = torch.randn(rows, cols, dtype=torch.bfloat16)
    full_mx = MXTensor.to_mx(
        hp,
        elem_dtype,
        block_size=32,
        scaling_mode=ScaleCalculationMode.RCEIL,
        kernel_preference=KernelPreference.EMULATED,
        is_swizzled_scales=is_swizzled_scales,
    )

    shards = torch.chunk(full_mx, world_size, dim=0)
    fake_mesh = _FakeMesh(world_size)
    outer_size = torch.Size([rows, cols])

    with _spy_mxfp8_conversions(
        weight_shapes={(rows, cols), (rows // world_size, cols)}
    ) as spy:
        pre_results = [
            shard.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size)
            for shard in shards
        ]
        qdata_parts = [res[0][0] for res in pre_results]
        scale_parts = [res[0][1] for res in pre_results]
        metadata = pre_results[0][1]

        # Wire byte accounting: 1 B/el FP8 + 1/32 B/el E8M0 = 1.03125 B/el (-48.4375% vs BF16 2.0 B/el)
        shard_elems = (rows // world_size) * cols
        shard_wire_bytes = qdata_parts[0].nbytes + scale_parts[0].nbytes
        bytes_per_elem = shard_wire_bytes / shard_elems
        bf16_bytes_per_elem = 2.0
        reduction_pct = (1.0 - bytes_per_elem / bf16_bytes_per_elem) * 100.0
        assert bytes_per_elem == pytest.approx(1.03125)
        assert reduction_pct == pytest.approx(48.4375)
        assert qdata_parts[0].dtype == elem_dtype
        assert scale_parts[0].dtype == torch.uint8

        # Simulate FSDP2 dim-0 all-gather concatenation
        all_gather_outputs = (
            torch.cat(qdata_parts, dim=0),
            torch.cat(scale_parts, dim=0),
        )
        reconstructed, extra = shards[0].fsdp_post_all_gather(
            all_gather_outputs,
            metadata,
            torch.bfloat16,
        )

        # Step 1+ out= in-place update path
        reconstructed_param = nn.Parameter(
            torch.as_strided(reconstructed, outer_size, (cols, 1), 0),
            requires_grad=False,
        )
        ret = shards[0].fsdp_post_all_gather(
            all_gather_outputs,
            metadata,
            torch.bfloat16,
            out=reconstructed_param,
        )
        assert ret is None

    assert spy["dequantize_calls"] == 0
    assert spy["to_dtype_calls"] == 0
    assert spy["to_mx_total_calls"] == 0

    assert isinstance(reconstructed_param, MXTensor)
    assert reconstructed_param.shape == full_mx.shape
    assert reconstructed_param.qdata.dtype == elem_dtype
    assert reconstructed_param.scale.dtype == torch.float8_e8m0fnu
    assert torch.equal(
        reconstructed_param.qdata.view(torch.uint8),
        full_mx.qdata.view(torch.uint8),
    )
    assert torch.equal(
        reconstructed_param.scale.view(torch.uint8),
        full_mx.scale.view(torch.uint8),
    )
    assert len(extra) in (0, 1)


@pytest.mark.parametrize("mode_check", ["row", "col", "both"])
def test_weight_subclass_fsdp_roundtrip_exact_bits_and_zero_requant(mode_check: str):
    torch.manual_seed(7)
    rows, cols, world_size = 128, 192, 2
    full_hp = torch.randn(rows, cols, dtype=torch.bfloat16)

    ref_row_mx = MXTensor.to_mx(
        full_hp,
        torch.float8_e4m3fn,
        block_size=32,
        scaling_mode=ScaleCalculationMode.RCEIL,
        kernel_preference=KernelPreference.EMULATED,
    )
    ref_col_mx = MXTensor.to_mx(
        full_hp.t().contiguous(),
        torch.float8_e4m3fn,
        block_size=32,
        scaling_mode=ScaleCalculationMode.RCEIL,
        kernel_preference=KernelPreference.EMULATED,
    )

    both_flag = mode_check == "both"
    wrapped_shards = [
        WeightWithDynamicMXFP8CastTensor(
            chunk.contiguous(),
            scaling_mode=ScaleCalculationMode.RCEIL,
            kernel_preference=KernelPreference.EMULATED,
            all_gather_both_orientations=both_flag,
        )
        for chunk in torch.chunk(full_hp, world_size, dim=0)
    ]
    for s in wrapped_shards:
        s.refresh_mxfp8_shards()

    fake_mesh = _FakeMesh(world_size)
    outer_size = torch.Size([rows, cols])

    with _spy_mxfp8_conversions(
        weight_shapes={
            (rows, cols),
            (cols, rows),
            (rows // world_size, cols),
            (cols, rows // world_size),
        }
    ) as spy:
        if mode_check == "col":
            # Simulate PRE_BACKWARD state via a lightweight param_group stub
            from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

            class _StubPG:
                _reshard_after_forward = True
                _training_state = TrainingState.PRE_BACKWARD

            import weakref

            stub_pg = _StubPG()
            for s in wrapped_shards:
                s._fsdp_param_group_ref = weakref.ref(stub_pg)

        pre = [
            s.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size)
            for s in wrapped_shards
        ]
        metadata = pre[0][1]
        assert metadata[1] == mode_check

        if mode_check in ("row", "col"):
            shard_elems = (rows // world_size) * cols
            wire_bytes = sum(t.nbytes for t in pre[0][0])
            assert wire_bytes / shard_elems == pytest.approx(1.03125)

        gathered = tuple(
            torch.cat([pre_r[0][i] for pre_r in pre], dim=0)
            for i in range(len(pre[0][0]))
        )
        unsharded, _ = wrapped_shards[0].fsdp_post_all_gather(
            gathered,
            metadata,
            torch.bfloat16,
        )
        assert isinstance(unsharded, MXFP8AllGatherWeightTensor)

        if mode_check in ("row", "both"):
            got_row = unsharded.row_mx()
            assert torch.equal(
                got_row.qdata.view(torch.uint8),
                ref_row_mx.qdata.view(torch.uint8),
            )
            assert torch.equal(
                got_row.scale.view(torch.uint8),
                ref_row_mx.scale.view(torch.uint8),
            )
        if mode_check in ("col", "both"):
            got_col = unsharded.col_mx()
            assert torch.equal(
                got_col.qdata.view(torch.uint8),
                ref_col_mx.qdata.view(torch.uint8),
            )
            assert torch.equal(
                got_col.scale.view(torch.uint8),
                ref_col_mx.scale.view(torch.uint8),
            )

    # Zero dequant and zero requant across pre_all_gather + post_all_gather + row_mx/col_mx
    assert spy["dequantize_calls"] == 0
    assert spy["to_dtype_calls"] == 0
    assert spy["to_mx_total_calls"] == 0
    assert spy["to_mx_weight_calls"] == 0


def test_mxfp8_fsdp_shard_alignment_checks():
    # Valid aligned shard succeeds
    validate_mxfp8_fsdp_shard_alignment(
        (64, 128), block_size=32, outer_size=(128, 128), world_size=2
    )

    # Unsharded (96, 64) is divisible by 32, but across world_size=2 local shard is (48, 64) -> 48 % 32 != 0
    unaligned_dim0 = WeightWithDynamicMXFP8CastTensor(
        torch.randn(48, 64, dtype=torch.bfloat16),
        kernel_preference=KernelPreference.EMULATED,
    )
    with pytest.raises(
        ValueError, match="local shard dim 0 \\(48\\) to be divisible by block_size=32"
    ):
        unaligned_dim0.fsdp_pre_all_gather(
            _FakeMesh(2), outer_size=torch.Size([96, 64])
        )

    # Unaligned dim 1 local shard (64, 48)
    unaligned_dim1 = WeightWithDynamicMXFP8CastTensor(
        torch.randn(64, 48, dtype=torch.bfloat16),
        kernel_preference=KernelPreference.EMULATED,
    )
    with pytest.raises(
        ValueError, match="local shard dim 1 \\(48\\) to be divisible by block_size=32"
    ):
        unaligned_dim1.fsdp_pre_all_gather(
            _FakeMesh(2), outer_size=torch.Size([128, 48])
        )

    # MXTensor local shard (48, 64) also raises clear block_size=32 alignment error
    mx_unaligned = MXTensor.to_mx(
        torch.randn(48, 64, dtype=torch.bfloat16),
        torch.float8_e4m3fn,
        block_size=32,
    )
    with pytest.raises(ValueError, match="divisible by block_size=32"):
        mx_unaligned.fsdp_pre_all_gather(_FakeMesh(2), outer_size=torch.Size([96, 64]))

    # Uneven FSDP padding across ranks (outer 96 across world_size=2 with padded 64 != 96/2)
    with pytest.raises(ValueError, match="even sharding"):
        validate_mxfp8_fsdp_shard_alignment(
            (64, 64), block_size=32, outer_size=(96, 64), world_size=2
        )

    # Invalid block_size != 32
    with pytest.raises(ValueError, match="block_size=32"):
        validate_mxfp8_fsdp_shard_alignment((64, 64), block_size=16)

    # Non-2D shard
    with pytest.raises(ValueError, match="2D"):
        validate_mxfp8_fsdp_shard_alignment((4, 64, 64), block_size=32)


def test_unsharded_views_do_not_retain_col_mx_allocations():
    """Verify ``col_mx()`` and ``row_mx()`` leave zero live bytes once FSDP2 frees buffers."""
    torch.manual_seed(11)
    rows, cols, world_size = 128, 256, 2
    shards = [
        WeightWithDynamicMXFP8CastTensor(
            chunk.contiguous(),
            kernel_preference=KernelPreference.EMULATED,
            is_swizzled_scales=True,
            all_gather_both_orientations=True,
        )
        for chunk in torch.chunk(
            torch.randn(rows, cols, dtype=torch.bfloat16), world_size, dim=0
        )
    ]
    fake_mesh = _FakeMesh(world_size)
    outer_size = torch.Size([rows, cols])
    pre = [s.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size) for s in shards]
    ag_outputs = tuple(
        torch.cat([p[0][i] for p in pre], dim=0) for i in range(len(pre[0][0]))
    )
    unsharded, extra = shards[0].fsdp_post_all_gather(
        ag_outputs, pre[0][1], torch.bfloat16
    )
    _ = unsharded.row_mx()
    _ = unsharded.col_mx()

    # Simulate FSDPParam.free_unsharded_param()
    for t in (*ag_outputs, *extra):
        t.untyped_storage().resize_(0)
    assert _collect_tensor_storage_bytes(unsharded, set()) == 0


def test_step1_plus_extra_tensors_no_storage_leak_non128_and_transposed():
    """Verify Step 1+ ``out=`` reuses ``_unsharded_inner_tensors`` with zero leaked bytes."""
    import weakref

    from torch.distributed.fsdp._fully_shard._fsdp_common import TrainingState

    # 1. Non-128-multiple local shard rows (64, 256) with swizzled=True:
    # Step 0 row -> reshard -> Step 0 col (clears row_scale_e8m0) -> reshard -> Step 1 row -> reshard
    torch.manual_seed(21)
    rows, cols, world_size = 128, 256, 2
    hp0 = torch.randn(rows, cols, dtype=torch.bfloat16)
    hp1 = torch.randn(rows, cols, dtype=torch.bfloat16)
    shards = [
        WeightWithDynamicMXFP8CastTensor(
            c.contiguous(),
            kernel_preference=KernelPreference.EMULATED,
            is_swizzled_scales=True,
        )
        for c in torch.chunk(hp0, world_size, dim=0)
    ]

    class _StubPG:
        _reshard_after_forward = True
        _training_state = TrainingState.FORWARD

    stub_pg = _StubPG()
    for s in shards:
        s._fsdp_param_group_ref = weakref.ref(stub_pg)

    fake_mesh = _FakeMesh(world_size)
    outer_size = torch.Size([rows, cols])

    # Step 0 forward (out=None, mode='row')
    pre0_fwd = [s.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size) for s in shards]
    ag_flat = [
        torch.cat([p[0][i].reshape(-1) for p in pre0_fwd], dim=0)
        for i in range(len(pre0_fwd[0][0]))
    ]
    ag_nbytes = [t.untyped_storage().nbytes() for t in ag_flat]
    unsharded, inner_tensors = shards[0].fsdp_post_all_gather(
        tuple(
            ag_flat[i].view(-1, *pre0_fwd[0][0][i].shape[1:])
            for i in range(len(ag_flat))
        ),
        pre0_fwd[0][1],
        torch.bfloat16,
    )
    assert len(inner_tensors) == 1
    inner_nbytes = [t.untyped_storage().nbytes() for t in inner_tensors]
    unsharded_param = nn.Parameter(
        torch.as_strided(unsharded, outer_size, (cols, 1), 0), requires_grad=False
    )
    for t in (*ag_flat, *inner_tensors):
        t.untyped_storage().resize_(0)
    assert _collect_tensor_storage_bytes(unsharded_param, set()) == 0

    # Step 0 backward (out=unsharded_param, mode='col')
    stub_pg._training_state = TrainingState.PRE_BACKWARD
    pre0_bwd = [s.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size) for s in shards]
    for t, nb in zip(ag_flat, ag_nbytes):
        t.untyped_storage().resize_(nb)
    for t, nb in zip(inner_tensors, inner_nbytes):
        t.untyped_storage().resize_(nb)
    for i in range(2):
        ag_flat[i].copy_(torch.cat([p[0][i].reshape(-1) for p in pre0_bwd], dim=0))
    shards[0].fsdp_post_all_gather(
        tuple(
            ag_flat[i].view(-1, *pre0_bwd[0][0][i].shape[1:])
            for i in range(len(ag_flat))
        ),
        pre0_bwd[0][1],
        torch.bfloat16,
        out=unsharded_param,
    )
    _ = unsharded_param.col_mx()
    for t in (*ag_flat, *inner_tensors):
        t.untyped_storage().resize_(0)
    assert _collect_tensor_storage_bytes(unsharded_param, set()) == 0

    # Step 1 forward with updated master weights (out=unsharded_param, mode='row')
    stub_pg._training_state = TrainingState.FORWARD
    for s, new_c in zip(shards, torch.chunk(hp1, world_size, dim=0)):
        s.copy_(new_c.contiguous())
    pre1_fwd = [s.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size) for s in shards]
    for t, nb in zip(ag_flat, ag_nbytes):
        t.untyped_storage().resize_(nb)
    for t, nb in zip(inner_tensors, inner_nbytes):
        t.untyped_storage().resize_(nb)
    for i in range(2):
        ag_flat[i].copy_(torch.cat([p[0][i].reshape(-1) for p in pre1_fwd], dim=0))
    shards[0].fsdp_post_all_gather(
        tuple(
            ag_flat[i].view(-1, *pre1_fwd[0][0][i].shape[1:])
            for i in range(len(ag_flat))
        ),
        pre1_fwd[0][1],
        torch.bfloat16,
        out=unsharded_param,
    )
    ref_row1 = MXTensor.to_mx(
        hp1,
        torch.float8_e4m3fn,
        block_size=32,
        scaling_mode=ScaleCalculationMode.RCEIL,
        kernel_preference=KernelPreference.EMULATED,
        is_swizzled_scales=True,
    )
    got_row1 = unsharded_param.row_mx()
    assert torch.equal(
        got_row1.qdata.view(torch.uint8), ref_row1.qdata.view(torch.uint8)
    )
    assert torch.equal(
        got_row1.scale.view(torch.uint8), ref_row1.scale.view(torch.uint8)
    )
    for t in (*ag_flat, *inner_tensors):
        t.untyped_storage().resize_(0)
    assert _collect_tensor_storage_bytes(unsharded_param, set()) == 0

    # 2. Transposed MXTensor across Step 0 (out=None) and Step 1 (out=mx_unsharded)
    mx_t0 = MXTensor.to_mx(
        hp0.t().contiguous(),
        torch.float8_e4m3fn,
        block_size=32,
        kernel_preference=KernelPreference.EMULATED,
        is_swizzled_scales=False,
    ).t()
    mx_t1 = MXTensor.to_mx(
        hp1.t().contiguous(),
        torch.float8_e4m3fn,
        block_size=32,
        kernel_preference=KernelPreference.EMULATED,
        is_swizzled_scales=False,
    ).t()
    t_shards0 = torch.chunk(mx_t0, world_size, dim=0)
    t_shards1 = torch.chunk(mx_t1, world_size, dim=0)
    t_pre0 = [
        s.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size) for s in t_shards0
    ]
    t_ag = [torch.cat([p[0][i] for p in t_pre0], dim=0) for i in range(2)]
    t_ag_nb = [t.untyped_storage().nbytes() for t in t_ag]
    mx_unsharded, t_inner = t_shards0[0].fsdp_post_all_gather(
        tuple(t_ag), t_pre0[0][1], torch.bfloat16
    )
    assert len(t_inner) == 2
    t_inner_nb = [t.untyped_storage().nbytes() for t in t_inner]
    for t in (*t_ag, *t_inner):
        t.untyped_storage().resize_(0)
    assert _collect_tensor_storage_bytes(mx_unsharded, set()) == 0

    # Step 1 out=mx_unsharded
    t_pre1 = [
        s.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size) for s in t_shards1
    ]
    for t, nb in zip(t_ag, t_ag_nb):
        t.untyped_storage().resize_(nb)
    for t, nb in zip(t_inner, t_inner_nb):
        t.untyped_storage().resize_(nb)
    for i in range(2):
        t_ag[i].copy_(torch.cat([p[0][i] for p in t_pre1], dim=0))
    t_shards1[0].fsdp_post_all_gather(
        tuple(t_ag), t_pre1[0][1], torch.bfloat16, out=mx_unsharded
    )
    assert torch.equal(
        mx_unsharded.dequantize(torch.float32), mx_t1.dequantize(torch.float32)
    )
    for t in (*t_ag, *t_inner):
        t.untyped_storage().resize_(0)
    assert _collect_tensor_storage_bytes(mx_unsharded, set()) == 0


def test_shard_cache_version_and_view_invalidation():
    """Verify in-place mutations via ``view`` / ``as_strided`` / ``_tensor`` invalidate cached shards."""
    torch.manual_seed(31)
    w = WeightWithDynamicMXFP8CastTensor(
        torch.randn(64, 128, dtype=torch.bfloat16),
        kernel_preference=KernelPreference.EMULATED,
    )
    fake_mesh = _FakeMesh(2)
    outer_size = torch.Size([128, 128])
    w.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size)
    assert w._has_valid_cache()

    # 1. Mutation through aten.view.default (same path used by DTensor.to_local())
    w_view = w.view(w.shape)
    assert w_view._cache is w._cache
    w_view.zero_()
    assert not w._has_valid_cache()
    (row_q, _), _ = w.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size)
    assert int(row_q.view(torch.uint8).abs().max().item()) == 0

    # 2. Mutation directly on underlying _tensor (pure _version counter invalidation)
    w._tensor.fill_(2.0)
    assert not w._has_valid_cache()
    (row_q2, _), _ = w.fsdp_pre_all_gather(fake_mesh, outer_size=outer_size)
    assert int(row_q2.view(torch.uint8).abs().max().item()) > 0

    # 3. Mutation through identity as_strided
    w_strided = torch.as_strided(w, w.shape, w.stride(), w.storage_offset())
    assert w_strided._cache is w._cache
    w_strided.zero_()
    assert not w._has_valid_cache()


def test_from_float_idempotent_no_double_wrap_and_config_both_orientations():
    """Verify ``MXFP8Linear.from_float`` does not double-wrap and plumbs ``fsdp_all_gather_both_orientations``."""
    base = nn.Linear(64, 64, bias=False, dtype=torch.bfloat16)
    m1 = MXFP8Linear.from_float(
        base,
        kernel_preference=KernelPreference.EMULATED,
        enable_fsdp_mxfp8_all_gather=True,
        fsdp_all_gather_both_orientations=False,
    )
    assert isinstance(m1.weight, WeightWithDynamicMXFP8CastTensor)
    assert not isinstance(m1.weight._tensor, WeightWithDynamicMXFP8CastTensor)
    assert m1.weight._all_gather_both_orientations is False

    # Calling from_float again on an already-wrapped module must not nest wrappers
    m2 = MXFP8Linear.from_float(
        m1,
        kernel_preference=KernelPreference.EMULATED,
        enable_fsdp_mxfp8_all_gather=True,
        fsdp_all_gather_both_orientations=True,
    )
    assert isinstance(m2.weight, WeightWithDynamicMXFP8CastTensor)
    assert not isinstance(m2.weight._tensor, WeightWithDynamicMXFP8CastTensor)
    assert m2.weight._all_gather_both_orientations is True

    # MXFP8TrainingOpConfig.from_recipe plumbs fsdp_all_gather_both_orientations through quantize_
    seq = nn.Sequential(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16))
    cfg = MXFP8TrainingOpConfig.from_recipe(
        MXFP8TrainingRecipe.MXFP8_EMULATED_RCEIL,
        enable_fsdp_mxfp8_all_gather=True,
        fsdp_all_gather_both_orientations=True,
    )
    quantize_(seq, cfg)
    assert isinstance(seq[0].weight, WeightWithDynamicMXFP8CastTensor)
    assert seq[0].weight._all_gather_both_orientations is True

    # Actionable error message when row_mx() is called without rowwise data
    empty_unsharded = MXFP8AllGatherWeightTensor(
        (64, 64), torch.bfloat16, torch.device("cpu")
    )
    with pytest.raises(RuntimeError, match="fsdp_all_gather_both_orientations=True"):
        empty_unsharded.row_mx()


# ---------------------------------------------------------------------------
# Distributed 2-rank FSDP2 verification (torchrun --nproc_per_node=2)
# ---------------------------------------------------------------------------


def _run_distributed_fsdp2_suite(device: torch.device) -> dict[str, Any]:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 2, f"Expected world_size=2, got {world_size}"

    kernel_pref = (
        KernelPreference.AUTO
        if (device.type == "cuda" and is_sm_at_least_100())
        else KernelPreference.EMULATED
    )
    mesh = init_device_mesh(device.type, (world_size,))

    # ------------------------------------------------------------------
    # 1. Wire bytes + zero unpack/requant across reshard_after_forward=True & False
    # ------------------------------------------------------------------
    in_features, hidden_features, out_features = 256, 512, 256
    weight_shapes = {
        (hidden_features, in_features),
        (in_features, hidden_features),
        (hidden_features // world_size, in_features),
        (in_features, hidden_features // world_size),
        (out_features, hidden_features),
        (hidden_features, out_features),
        (out_features // world_size, hidden_features),
        (hidden_features, out_features // world_size),
    }

    wire_metrics: dict[str, Any] = {}
    for reshard_after_forward in (True, False):
        torch.manual_seed(42)
        model = nn.Sequential(
            MXFP8Linear(
                in_features,
                hidden_features,
                bias=False,
                device=device,
                dtype=torch.bfloat16,
                kernel_preference=kernel_pref,
                enable_fsdp_mxfp8_all_gather=True,
            ),
            nn.GELU(),
            MXFP8Linear(
                hidden_features,
                out_features,
                bias=False,
                device=device,
                dtype=torch.bfloat16,
                kernel_preference=kernel_pref,
                enable_fsdp_mxfp8_all_gather=True,
            ),
        )
        ag_counter = _CountingAllGather()
        fully_shard(model[0], mesh=mesh, reshard_after_forward=reshard_after_forward)
        fully_shard(model[2], mesh=mesh, reshard_after_forward=reshard_after_forward)
        fully_shard(model, mesh=mesh, reshard_after_forward=reshard_after_forward)
        model[0].set_custom_all_gather(ag_counter)
        model[2].set_custom_all_gather(ag_counter)
        model.set_custom_all_gather(ag_counter)

        refreshed = precompute_mxfp8_shards_for_fsdp(model)
        assert refreshed == 2

        torch.manual_seed(100 + rank)
        # Use batch_size=384 (multiple of 128 for SM100 F.scaled_mm, distinct from weight shard shapes)
        x = torch.randn(
            384, in_features, device=device, dtype=torch.bfloat16, requires_grad=True
        )

        ag_counter.reset()
        with _spy_mxfp8_conversions(weight_shapes=weight_shapes) as spy:
            out = model(x)
            if reshard_after_forward:
                assert _live_unsharded_param_bytes(model) == 0, (
                    "Expected 0 live unsharded weight bytes after forward reshard"
                )
            fwd_ag_bytes = list(ag_counter.output_bytes)
            loss = out.square().mean()
            loss.backward()
            assert _live_unsharded_param_bytes(model) == 0, (
                "Expected 0 live unsharded weight bytes after backward reshard"
            )
            total_ag_bytes = list(ag_counter.output_bytes)

        total_weight_elems = (
            hidden_features * in_features + out_features * hidden_features
        )
        if reshard_after_forward:
            # 2 layers x (fwd + bwd) = 4 collectives, each 1.03125 B/el
            assert len(fwd_ag_bytes) == 2
            assert len(total_ag_bytes) == 4
            fwd_bpe = sum(fwd_ag_bytes) / total_weight_elems
            bwd_bpe = sum(total_ag_bytes[2:]) / total_weight_elems
            assert fwd_bpe == pytest.approx(1.03125)
            assert bwd_bpe == pytest.approx(1.03125)
            wire_reduction_pct = (1.0 - fwd_bpe / 2.0) * 100.0
            assert wire_reduction_pct > 47.5
            wire_metrics["reshard_true"] = {
                "fwd_bytes_per_elem": fwd_bpe,
                "bwd_bytes_per_elem": bwd_bpe,
                "bf16_bytes_per_elem": 2.0,
                "wire_reduction_pct": wire_reduction_pct,
                "to_mx_weight_calls": spy["to_mx_weight_calls"],
                "dequantize_calls": spy["dequantize_calls"],
                "to_dtype_calls": spy["to_dtype_calls"],
            }
        else:
            # Only 1 all-gather per layer (in forward), reused in backward with zero requant
            assert len(fwd_ag_bytes) == 2
            assert len(total_ag_bytes) == 2
            wire_metrics["reshard_false"] = {
                "ag_calls": len(total_ag_bytes),
                "to_mx_weight_calls": spy["to_mx_weight_calls"],
                "dequantize_calls": spy["dequantize_calls"],
                "to_dtype_calls": spy["to_dtype_calls"],
            }

        # Zero receive-side / online weight requantization in both modes
        assert spy["to_mx_weight_calls"] == 0
        assert spy["shard_refresh_calls"] == 0
        if kernel_pref == KernelPreference.AUTO:
            # On SM100 hardware GEMMs, zero dequantization anywhere in fwd + bwd
            assert spy["dequantize_calls"] == 0
            assert spy["to_dtype_calls"] == 0

    # ------------------------------------------------------------------
    # 2. Forward, dX, dW numerical parity + multi-step AdamW optimizer.step()
    # ------------------------------------------------------------------
    torch.manual_seed(1234)
    ref_linear = MXFP8Linear(
        in_features,
        hidden_features,
        bias=True,
        device=device,
        dtype=torch.bfloat16,
        kernel_preference=kernel_pref,
        enable_fsdp_mxfp8_all_gather=False,
    )
    fsdp_linear = copy.deepcopy(ref_linear)
    fsdp_linear = MXFP8Linear.from_float(
        fsdp_linear,
        kernel_preference=kernel_pref,
        enable_fsdp_mxfp8_all_gather=True,
    )
    fully_shard(
        fsdp_linear,
        mesh=mesh,
        reshard_after_forward=True,
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        ),
    )
    precompute_mxfp8_shards_for_fsdp(fsdp_linear)

    torch.manual_seed(500 + rank)
    x_local = torch.randn(384, in_features, device=device, dtype=torch.bfloat16)
    dy_local = torch.randn(384, hidden_features, device=device, dtype=torch.bfloat16)

    x_ref = x_local.clone().detach().requires_grad_(True)
    x_fsdp = x_local.clone().detach().requires_grad_(True)

    y_ref = ref_linear(x_ref)
    y_fsdp = fsdp_linear(x_fsdp)

    y_ref.backward(dy_local)
    y_fsdp.backward(dy_local)

    assert ref_linear.weight.grad is not None
    ref_dw = ref_linear.weight.grad.float().clone()
    dist.all_reduce(ref_dw, op=dist.ReduceOp.AVG)
    ref_dw = ref_dw.to(ref_linear.weight.dtype).float()
    ref_db = ref_linear.bias.grad.float().clone()
    dist.all_reduce(ref_db, op=dist.ReduceOp.AVG)
    ref_db = ref_db.to(ref_linear.bias.dtype).float()

    assert isinstance(fsdp_linear.weight.grad, DTensor)
    fsdp_dw = fsdp_linear.weight.grad.full_tensor().float()
    fsdp_db = fsdp_linear.bias.grad.full_tensor().float()

    fwd_max_abs = (y_fsdp.float() - y_ref.float()).abs().max().item()
    fwd_rel_err = (
        (y_fsdp.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-12)
    ).item()
    dx_max_abs = (x_fsdp.grad.float() - x_ref.grad.float()).abs().max().item()
    dx_rel_err = (
        (x_fsdp.grad.float() - x_ref.grad.float()).norm()
        / x_ref.grad.float().norm().clamp_min(1e-12)
    ).item()
    dw_max_abs = (fsdp_dw - ref_dw).abs().max().item()
    dw_rel_err = ((fsdp_dw - ref_dw).norm() / ref_dw.norm().clamp_min(1e-12)).item()
    db_rel_err = ((fsdp_db - ref_db).norm() / ref_db.norm().clamp_min(1e-12)).item()

    # Forward and dX use bit-identical all-gathered MXFP8 weights on identical local inputs
    assert fwd_max_abs == 0.0, f"Expected exact 0.0 fwd diff, got {fwd_max_abs}"
    assert dx_max_abs == 0.0, f"Expected exact 0.0 dX diff, got {dx_max_abs}"
    assert dw_rel_err < 1e-2, f"Expected dW rel err < 1e-2, got {dw_rel_err}"
    assert db_rel_err < 5e-3, f"Expected db rel err < 5e-3, got {db_rel_err}"

    # Multi-step training with AdamW + quantize_(..., MXFP8TrainingOpConfig(enable_fsdp_mxfp8_all_gather=True))
    torch.manual_seed(777)
    recipe = (
        MXFP8TrainingRecipe.MXFP8_RCEIL
        if kernel_pref == KernelPreference.AUTO
        else MXFP8TrainingRecipe.MXFP8_EMULATED_RCEIL
    )
    ref_mlp = nn.Sequential(
        nn.Linear(
            in_features,
            hidden_features,
            bias=False,
            device=device,
            dtype=torch.bfloat16,
        ),
        nn.GELU(),
        nn.Linear(
            hidden_features,
            out_features,
            bias=False,
            device=device,
            dtype=torch.bfloat16,
        ),
    )
    fsdp_mlp = copy.deepcopy(ref_mlp)

    quantize_(
        ref_mlp,
        MXFP8TrainingOpConfig.from_recipe(recipe, enable_fsdp_mxfp8_all_gather=False),
    )
    quantize_(
        fsdp_mlp,
        MXFP8TrainingOpConfig.from_recipe(recipe, enable_fsdp_mxfp8_all_gather=True),
    )

    fully_shard(fsdp_mlp[0], mesh=mesh, reshard_after_forward=True)
    fully_shard(fsdp_mlp[2], mesh=mesh, reshard_after_forward=True)
    fully_shard(fsdp_mlp, mesh=mesh, reshard_after_forward=True)

    ref_opt = torch.optim.AdamW(ref_mlp.parameters(), lr=1e-2)
    fsdp_opt = torch.optim.AdamW(fsdp_mlp.parameters(), lr=1e-2)

    w0_before = fsdp_mlp[0].weight.to_local()._tensor.clone()
    step_losses: list[tuple[float, float]] = []
    for step in range(5):
        ref_opt.zero_grad(set_to_none=True)
        fsdp_opt.zero_grad(set_to_none=True)
        torch.manual_seed(900 + step * 10 + rank)
        xb = torch.randn(384, in_features, device=device, dtype=torch.bfloat16)

        loss_ref = ref_mlp(xb).square().mean()
        loss_ref.backward()
        for p in ref_mlp.parameters():
            assert p.grad is not None
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        ref_opt.step()

        loss_fsdp = fsdp_mlp(xb).square().mean()
        assert _live_unsharded_param_bytes(fsdp_mlp) == 0
        loss_fsdp.backward()
        assert _live_unsharded_param_bytes(fsdp_mlp) == 0
        fsdp_opt.step()
        # Exercise both automatic _version invalidation (even steps) and explicit precompute (odd steps)
        if step % 2 == 1:
            precompute_mxfp8_shards_for_fsdp(fsdp_mlp)

        step_losses.append((loss_ref.item(), loss_fsdp.item()))
        torch.testing.assert_close(loss_fsdp, loss_ref, atol=2e-3, rtol=2e-3)

    w0_after = fsdp_mlp[0].weight.to_local()._tensor.clone()
    weight_update_norm = (w0_after.float() - w0_before.float()).norm().item()
    assert weight_update_norm > 0.0, (
        "Expected optimizer.step() to update sharded weights"
    )

    # ------------------------------------------------------------------
    # 3. Direct MXTensor FSDP2 all-gather (inference workflow)
    # ------------------------------------------------------------------
    torch.manual_seed(2026)
    inf_ref = nn.Sequential(
        nn.Linear(
            in_features,
            hidden_features,
            bias=False,
            device=device,
            dtype=torch.bfloat16,
        ),
    )
    inf_cfg = MXDynamicActivationMXWeightConfig(
        block_size=32,
        kernel_preference=kernel_pref,
        scaling_mode=ScaleCalculationMode.RCEIL,
    )
    quantize_(inf_ref, inf_cfg)
    inf_fsdp = copy.deepcopy(inf_ref)
    inf_ag = _CountingAllGather()
    fully_shard(inf_fsdp, mesh=mesh, reshard_after_forward=True)
    inf_fsdp.set_custom_all_gather(inf_ag)

    x_inf = torch.randn(384, in_features, device=device, dtype=torch.bfloat16)
    with (
        torch.no_grad(),
        _spy_mxfp8_conversions(weight_shapes=weight_shapes) as inf_spy,
    ):
        y_inf_ref = inf_ref(x_inf)
        y_inf_0 = inf_fsdp(x_inf)
        y_inf_1 = inf_fsdp(x_inf)  # exercises out=_unsharded_param reuse path

    assert torch.equal(y_inf_0, y_inf_ref)
    assert torch.equal(y_inf_1, y_inf_ref)
    inf_bpe = inf_ag.output_bytes[0] / (hidden_features * in_features)
    assert inf_bpe == pytest.approx(1.03125)
    assert inf_spy["to_mx_weight_calls"] == 0
    if kernel_pref == KernelPreference.AUTO:
        assert inf_spy["dequantize_calls"] == 0
    assert _live_unsharded_param_bytes(inf_fsdp) == 0

    # ------------------------------------------------------------------
    # 4. Non-128-multiple local shard (128 // 2 = 64) + param.to_local() mutation + transposed MXTensor
    # ------------------------------------------------------------------
    torch.manual_seed(3030)
    non128_mod = MXFP8Linear(
        256,
        128,
        bias=False,
        device=device,
        dtype=torch.bfloat16,
        kernel_preference=kernel_pref,
        enable_fsdp_mxfp8_all_gather=True,
    )
    fully_shard(non128_mod, mesh=mesh, reshard_after_forward=True)
    for step_idx in range(3):
        x_n128 = torch.randn(
            256, 256, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        y_n128 = non128_mod(x_n128)
        assert _live_unsharded_param_bytes(non128_mod) == 0, (
            f"Leaked unsharded bytes after forward on step {step_idx}"
        )
        y_n128.sum().backward()
        assert _live_unsharded_param_bytes(non128_mod) == 0, (
            f"Leaked unsharded bytes after backward on step {step_idx}"
        )
        non128_mod.zero_grad(set_to_none=True)

    # In-place mutation via param.to_local().zero_() must immediately invalidate cached shards
    with torch.no_grad():
        non128_mod.weight.to_local().zero_()
    x_zero_chk = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    y_zero_chk = non128_mod(x_zero_chk)
    assert float(y_zero_chk.abs().max().item()) == 0.0, (
        f"Expected 0.0 output after weight.to_local().zero_(), got {y_zero_chk.abs().max().item()}"
    )
    assert _live_unsharded_param_bytes(non128_mod) == 0

    # Transposed MXTensor multi-step FSDP2 all-gather storage check
    trans_lin = nn.Linear(256, 128, bias=False, device=device, dtype=torch.bfloat16)
    quantize_(trans_lin, inf_cfg)
    fully_shard(trans_lin, mesh=mesh, reshard_after_forward=True)
    local_mx = trans_lin.weight.to_local()
    raw_col_mx = MXTensor.to_mx(
        local_mx.dequantize(torch.bfloat16).t().contiguous(),
        torch.float8_e4m3fn,
        block_size=32,
        kernel_preference=KernelPreference.EMULATED,
        is_swizzled_scales=False,
    )
    local_mx.qdata = raw_col_mx.qdata.t()
    local_mx.scale = raw_col_mx.scale.t()
    local_mx.is_swizzled_scales = False
    with torch.no_grad():
        for _ in range(2):
            _ = trans_lin(x_zero_chk)
            assert _live_unsharded_param_bytes(trans_lin) == 0

    # ------------------------------------------------------------------
    # 5. Activation checkpointing (torch.utils.checkpoint) + reshard_after_forward=True
    # ------------------------------------------------------------------
    ckpt_default_mod = MXFP8Linear(
        in_features,
        hidden_features,
        bias=False,
        device=device,
        dtype=torch.bfloat16,
        kernel_preference=kernel_pref,
        enable_fsdp_mxfp8_all_gather=True,
        fsdp_all_gather_both_orientations=False,
    )
    fully_shard(ckpt_default_mod, mesh=mesh, reshard_after_forward=True)
    x_ckpt_err = torch.randn(
        384, in_features, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    out_ckpt_err = checkpoint(ckpt_default_mod, x_ckpt_err, use_reentrant=False)
    with pytest.raises(RuntimeError, match="fsdp_all_gather_both_orientations=True"):
        out_ckpt_err.sum().backward()

    torch.manual_seed(4040)
    ckpt_ref = nn.Linear(
        in_features, hidden_features, bias=False, device=device, dtype=torch.bfloat16
    )
    ckpt_fsdp = copy.deepcopy(ckpt_ref)
    quantize_(
        ckpt_ref,
        MXFP8TrainingOpConfig.from_recipe(
            recipe,
            enable_fsdp_mxfp8_all_gather=False,
        ),
    )
    quantize_(
        ckpt_fsdp,
        MXFP8TrainingOpConfig.from_recipe(
            recipe,
            enable_fsdp_mxfp8_all_gather=True,
            fsdp_all_gather_both_orientations=True,
        ),
    )
    fully_shard(ckpt_fsdp, mesh=mesh, reshard_after_forward=True)
    ckpt_opt_ref = torch.optim.AdamW(ckpt_ref.parameters(), lr=1e-2)
    ckpt_opt_fsdp = torch.optim.AdamW(ckpt_fsdp.parameters(), lr=1e-2)
    for step_idx in range(2):
        ckpt_opt_ref.zero_grad(set_to_none=True)
        ckpt_opt_fsdp.zero_grad(set_to_none=True)
        torch.manual_seed(4100 + step_idx * 10 + rank)
        x_c_ref = torch.randn(
            384, in_features, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        x_c_fsdp = x_c_ref.detach().clone().requires_grad_(True)
        y_c_ref = ckpt_ref(x_c_ref)
        y_c_fsdp = checkpoint(ckpt_fsdp, x_c_fsdp, use_reentrant=False)
        assert _live_unsharded_param_bytes(ckpt_fsdp) == 0
        assert (y_c_fsdp.float() - y_c_ref.float()).abs().max().item() == 0.0
        y_c_ref.square().mean().backward()
        dist.all_reduce(ckpt_ref.weight.grad, op=dist.ReduceOp.AVG)
        y_c_fsdp.square().mean().backward()
        assert _live_unsharded_param_bytes(ckpt_fsdp) == 0
        assert (x_c_fsdp.grad.float() - x_c_ref.grad.float()).abs().max().item() == 0.0
        ckpt_opt_ref.step()
        ckpt_opt_fsdp.step()

    # ------------------------------------------------------------------
    # 6. Distributed unaligned local shard check (96 // 2 = 48 % 32 != 0)
    # ------------------------------------------------------------------
    bad_mod = MXFP8Linear(
        64,
        96,
        bias=False,
        device=device,
        dtype=torch.bfloat16,
        kernel_preference=kernel_pref,
        enable_fsdp_mxfp8_all_gather=True,
    )
    fully_shard(bad_mod, mesh=mesh)
    with pytest.raises(ValueError, match="divisible by block_size=32"):
        bad_mod(torch.randn(64, 64, device=device, dtype=torch.bfloat16))

    return {
        "world_size": world_size,
        "device": str(device),
        "kernel_preference": kernel_pref.value,
        "wire_metrics": wire_metrics,
        "mxtensor_inference_bytes_per_elem": inf_bpe,
        "parity": {
            "fwd_max_abs_err": fwd_max_abs,
            "fwd_rel_err": fwd_rel_err,
            "dx_max_abs_err": dx_max_abs,
            "dx_rel_err": dx_rel_err,
            "dw_max_abs_err": dw_max_abs,
            "dw_rel_err": dw_rel_err,
            "db_rel_err": db_rel_err,
            "optimizer_weight_update_norm": weight_update_norm,
            "five_step_losses_ref_vs_fsdp": step_losses,
        },
    }


@pytest.mark.skipif(
    int(os.environ.get("WORLD_SIZE", "1")) < 2,
    reason="Launch with torchrun --nproc_per_node=2 for 2-rank FSDP2 tests",
)
def test_distributed_fsdp2_mxfp8_under_torchrun():
    created_pg = False
    if not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group(backend=backend)
        created_pg = True
    try:
        device = (
            torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        _run_distributed_fsdp2_suite(device)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=str, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    args = parser.parse_args()

    use_cuda = args.device == "cuda"
    backend = "nccl" if use_cuda else "gloo"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if use_cuda:
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)
    try:
        device = torch.device("cuda", local_rank) if use_cuda else torch.device("cpu")
        summary = _run_distributed_fsdp2_suite(device)
        dist.barrier()
        if dist.get_rank() == 0:
            print(json.dumps(summary, indent=2))
            if args.json_out:
                with open(args.json_out, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
