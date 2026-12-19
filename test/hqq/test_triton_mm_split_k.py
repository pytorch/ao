# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
import pytest
import torch

triton = pytest.importorskip(
    "triton", minversion="3.0.0", reason="Triton >= 3.0.0 required to run this test"
)

from torchao.prototype.hqq import pack_2xint4, triton_mixed_mm
from torchao.prototype.hqq.kernels import mixed_mm_kernel_max_autotune

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required to run Triton HQQ tests"
)


def _run_with_pinned_config(
    x,
    packed_w,
    scales,
    zeros,
    group_size,
    transposed,
    block_m,
    block_n,
    block_k,
    split_k,
):
    kernel = mixed_mm_kernel_max_autotune
    orig_configs = kernel.configs
    orig_cache = dict(kernel.cache)
    has_best = hasattr(kernel, "best_config")
    orig_best = getattr(kernel, "best_config", None)
    matching = [
        c
        for c in orig_configs
        if c.kwargs["BLOCK_M"] == block_m
        and c.kwargs["BLOCK_N"] == block_n
        and c.kwargs["BLOCK_K"] == block_k
        and c.kwargs["SPLIT_K"] == split_k
    ]
    assert matching, (
        f"No autotune config found for BLOCK_M={block_m}, BLOCK_N={block_n}, "
        f"BLOCK_K={block_k}, SPLIT_K={split_k}"
    )
    try:
        kernel.configs = [matching[0]]
        kernel.cache.clear()
        return triton_mixed_mm(
            x,
            packed_w,
            scales,
            zeros,
            group_size=group_size,
            transposed=transposed,
            kernel_type="max_autotune",
        )
    finally:
        kernel.configs = orig_configs
        kernel.cache.clear()
        kernel.cache.update(orig_cache)
        if has_best:
            kernel.best_config = orig_best
        elif hasattr(kernel, "best_config"):
            delattr(kernel, "best_config")


def _make_quantized_inputs(M, N, K, group_size, dtype, transposed, contiguous_scales):
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(0)
    num_groups = K // group_size

    codes = torch.randint(
        0, 16, (N, K), generator=gen, dtype=torch.uint8, device=device
    )
    scales_nk = (
        torch.randn((N, num_groups), generator=gen, dtype=dtype, device=device) * 0.5
        + 1.0
    )
    zeros_nk = (
        torch.randn((N, num_groups), generator=gen, dtype=dtype, device=device) * 0.5
    )

    w_dq = (
        (codes.to(dtype).view(N, num_groups, group_size) - zeros_nk[..., None])
        * scales_nk[..., None]
    ).view(N, K)
    packed = pack_2xint4(codes.t().contiguous())

    scales = scales_nk.t().contiguous() if contiguous_scales else scales_nk.t()
    zeros = zeros_nk.t().contiguous() if contiguous_scales else zeros_nk.t()

    if transposed:
        x = torch.randn((M, N), generator=gen, dtype=dtype, device=device) * 0.1
        expected = (x.float() @ w_dq.float()).to(dtype)
    else:
        x = torch.randn((M, K), generator=gen, dtype=dtype, device=device) * 0.1
        expected = (x.float() @ w_dq.float().t()).to(dtype)

    return x, packed, scales, zeros, expected


def test_triton_mixed_mm_split_k_exact_repro():
    """Exact reproduction from https://github.com/pytorch/ao/issues/5132."""
    device = "cuda"
    dtype = torch.float16
    x = torch.ones((16, 256), dtype=dtype, device=device)
    codes = torch.ones((256, 256), dtype=torch.uint8, device=device)
    scales = (
        torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=dtype, device=device)
        .repeat(256, 1)
        .t()
    )
    zeros = torch.zeros_like(scales)
    packed = pack_2xint4(codes.t().contiguous())
    weights = codes.float() * scales.t().repeat_interleave(64, dim=1)
    expected = (x.float() @ weights.t()).to(dtype)

    actual = _run_with_pinned_config(
        x,
        packed,
        scales,
        zeros,
        group_size=64,
        transposed=False,
        block_m=16,
        block_n=64,
        block_k=32,
        split_k=4,
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("split_k", [1, 2, 4])
@pytest.mark.parametrize("group_size,block_k", [(64, 32), (128, 64)])
@pytest.mark.parametrize("contiguous_scales", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (16, 256, 256),  # EVEN_K = True
        (16, 256, 384),  # EVEN_K = False for transposed=False (block_k=64, split_k=4)
        (16, 160, 256),  # EVEN_K = False with partial tile for transposed=True
    ],
)
def test_triton_mixed_mm_split_k_matrix(
    transposed, split_k, group_size, block_k, contiguous_scales, shape
):
    M, N, K = shape
    x, packed, scales, zeros, expected = _make_quantized_inputs(
        M, N, K, group_size, torch.float16, transposed, contiguous_scales
    )
    actual = _run_with_pinned_config(
        x,
        packed,
        scales,
        zeros,
        group_size=group_size,
        transposed=transposed,
        block_m=16,
        block_n=64,
        block_k=block_k,
        split_k=split_k,
    )
    torch.testing.assert_close(actual, expected, atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("transposed", [False, True])
def test_triton_mixed_mm_split_k_bfloat16_override(transposed):
    """Verify BF16 SPLIT_K->1 heuristic override and post-override EVEN_K path."""
    M, N, K = (16, 160, 256) if transposed else (16, 256, 384)
    x, packed, scales, zeros, expected = _make_quantized_inputs(
        M, N, K, 128, torch.bfloat16, transposed, contiguous_scales=True
    )
    actual = _run_with_pinned_config(
        x,
        packed,
        scales,
        zeros,
        group_size=128,
        transposed=transposed,
        block_m=16,
        block_n=64,
        block_k=64,
        split_k=4,
    )
    torch.testing.assert_close(actual, expected, atol=5e-2, rtol=2e-2)


@pytest.mark.parametrize("transposed", [False, True])
def test_triton_mixed_mm_split_k_uneven_nan_guard(transposed):
    """Ensure masked tail split-K iterations do not read OOB NaN scales/zeros."""
    device = "cuda"
    dtype = torch.float16
    M, N, K = (16, 160, 256) if transposed else (16, 256, 384)
    group_size = 128
    num_groups = K // group_size
    x, packed, scales_valid, zeros_valid, expected = _make_quantized_inputs(
        M, N, K, group_size, dtype, transposed, contiguous_scales=True
    )

    scales_buf = torch.full(
        (num_groups + 4, N + 64), float("nan"), dtype=dtype, device=device
    )
    zeros_buf = torch.full(
        (num_groups + 4, N + 64), float("nan"), dtype=dtype, device=device
    )
    scales_buf[:num_groups, :N] = scales_valid
    zeros_buf[:num_groups, :N] = zeros_valid
    scales = scales_buf[:num_groups, :N]
    zeros = zeros_buf[:num_groups, :N]

    actual = _run_with_pinned_config(
        x,
        packed,
        scales,
        zeros,
        group_size=group_size,
        transposed=transposed,
        block_m=16,
        block_n=64,
        block_k=64,
        split_k=4,
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=5e-2, rtol=2e-2)
