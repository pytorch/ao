# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

triton = pytest.importorskip("triton", reason="Triton required to run this test")

from packaging import version
from torchao.float8.config import e4m3_dtype
from torchao.float8.float8_utils import compute_error
from torchao.prototype.blockwise_fp8_training.kernels import (
    torch_blockwise_scale_act_quant_lhs,
    torch_blockwise_scale_act_quant_rhs,
    torch_blockwise_scale_weight_quant,
    triton_fp8_blockwise_act_quant_lhs,
    triton_fp8_blockwise_act_quant_rhs,
    triton_fp8_blockwise_act_quant_transposed_lhs,
    triton_fp8_blockwise_weight_quant_rhs,
    triton_fp8_blockwise_weight_quant_transposed_rhs,
    triton_fp8_gemm_1x128_128x1,
    triton_fp8_gemm_1x128_128x128,
)
from torchao.utils import (
    is_MI300,
    is_MI350,
    is_ROCM,
    is_sm_at_least_89,
    is_sm_at_least_90,
)

BLOCKWISE_SIZE_MNK = [
    # (128, 128, 128),
    (2, 512, 128),
    (2, 5120, 1280),
    (3, 2048, 2048),
    (4, 3584, 640),
    (13, 8704, 8576),
    (26, 18944, 1664),
    (67, 6656, 1408),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_90() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM90+, MI300, or MI350)",
)
@pytest.mark.skipif(is_ROCM(), reason="Blockwise FP8 GEMM has numerical issues on ROCm")
@pytest.mark.skipif(
    version.parse(triton.__version__) < version.parse("3.3.0"),
    reason="Triton version < 3.3.0, test skipped",
)
@pytest.mark.parametrize("M, N, K", BLOCKWISE_SIZE_MNK)
@pytest.mark.parametrize("dtype", [e4m3_dtype])
def test_triton_fp8_gemm_1x128_128x128(M, N, K, dtype):
    A = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
    C = A @ B.T
    A_q, A_s = triton_fp8_blockwise_act_quant_lhs(A, dtype=dtype)
    B_t_q, B_t_s = triton_fp8_blockwise_weight_quant_transposed_rhs(B, dtype=dtype)
    C_q = triton_fp8_gemm_1x128_128x128(
        A_q, B_t_q, A_s, B_t_s, out_dtype=torch.bfloat16
    )
    assert not C_q.isnan().any(), "C_q must not contain NaNs"

    sqnr = compute_error(C, C_q)
    min_sqnr = 28.0
    assert sqnr >= min_sqnr, f"SQNR {sqnr:.2f} must be >= {min_sqnr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_90() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM90+, MI300, or MI350)",
)
@pytest.mark.skipif(is_ROCM(), reason="Blockwise FP8 GEMM has numerical issues on ROCm")
@pytest.mark.skipif(
    version.parse(triton.__version__) < version.parse("3.3.0"),
    reason="Triton version < 3.3.0, test skipped",
)
@pytest.mark.parametrize("M, N, K", BLOCKWISE_SIZE_MNK)
@pytest.mark.parametrize("dtype", [e4m3_dtype])
def test_triton_fp8_gemm_1x128_128x1(M, N, K, dtype):
    A = torch.randn(K, M, dtype=torch.bfloat16, device="cuda")
    B = torch.randn(K, N, dtype=torch.bfloat16, device="cuda")
    C = A.T @ B
    A_t_q, A_t_s = triton_fp8_blockwise_act_quant_transposed_lhs(A, dtype=dtype)
    B_q, B_s = triton_fp8_blockwise_act_quant_rhs(B, dtype=dtype)
    C_q = triton_fp8_gemm_1x128_128x1(A_t_q, B_q, A_t_s, B_s, out_dtype=torch.bfloat16)

    assert not C_q.isnan().any(), "C_q must not contain NaNs"
    assert C.dtype == torch.bfloat16
    assert C_q.dtype == torch.bfloat16

    sqnr = compute_error(C, C_q)
    min_sqnr = 28.0
    assert sqnr >= min_sqnr, f"SQNR {sqnr:.2f} must be >= {min_sqnr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_90() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM90+, MI300, or MI350)",
)
@pytest.mark.parametrize("block_size", [128, 256])
def test_triton_quantize_fp8_act_quant_lhs(block_size):
    device = "cuda"
    M, K = 4096, 1024
    x = torch.randn(M, K, device=device)

    x[0, :block_size] = 0.0

    triton_fp8, triton_scale = triton_fp8_blockwise_act_quant_lhs(
        x,
        block_size=block_size,
    )

    ref_fp8, ref_scale = torch_blockwise_scale_act_quant_lhs(x, tile_size=block_size)

    assert not triton_fp8.isnan().any(), "fp8 output must not contain NaNs"
    assert not ref_fp8.isnan().any(), "fp8 output must not contain NaNs"

    triton_fp32 = triton_fp8.to(torch.float32)
    ref_fp32 = ref_fp8.to(torch.float32)

    torch.testing.assert_close(
        triton_fp32,
        ref_fp32,
        atol=0,
        rtol=0,
        msg=f"Quantized tensors differ: max diff = {(triton_fp32 - ref_fp32).abs().max().item()}",
    )

    torch.testing.assert_close(
        triton_scale,
        ref_scale,
        atol=0,
        rtol=0,
        msg=f"Scales differ: max diff = {(triton_scale - ref_scale).abs().max().item()}",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_90() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM90+, MI300, or MI350)",
)
@pytest.mark.parametrize("block_size", [128, 256])
def test_triton_quantize_fp8_act_quant_rhs(block_size: int):
    device = "cuda"
    M, K = 4096, 1024
    x = torch.randn(M, K, device=device)

    x[:block_size, :block_size] = 0.0

    triton_fp8, triton_scale = triton_fp8_blockwise_act_quant_rhs(
        x,
        block_size=block_size,
    )

    ref_fp8, ref_scale = torch_blockwise_scale_act_quant_rhs(x, block_size=block_size)

    assert not triton_fp8.isnan().any(), "fp8 output must not contain NaNs"
    assert not ref_fp8.isnan().any(), "fp8 output must not contain NaNs"

    triton_fp32 = triton_fp8.to(torch.float32)
    ref_fp32 = ref_fp8.to(torch.float32)

    torch.testing.assert_close(
        triton_fp32,
        ref_fp32,
        atol=0,
        rtol=0,
        msg=f"Quantized tensors differ: max diff = {(triton_fp32 - ref_fp32).abs().max().item()}",
    )

    torch.testing.assert_close(
        triton_scale,
        ref_scale,
        atol=0,
        rtol=0,
        msg=f"Scales differ: max diff = {(triton_scale - ref_scale).abs().max().item()}",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_90() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM90+, MI300, or MI350)",
)
@pytest.mark.parametrize("block_size", [128, 256])
@pytest.mark.parametrize("M,K", [(4096, 1024), (4096, 4 * 4096)])
def test_triton_quantize_fp8_act_quant_transposed_lhs(M, K, block_size: int):
    device = "cuda"
    x = torch.randn(M, K, device=device)

    x[0, :block_size] = 0.0

    triton_fp8, triton_scale = triton_fp8_blockwise_act_quant_transposed_lhs(
        x,
        block_size=block_size,
    )

    ref_fp8, ref_scale = torch_blockwise_scale_act_quant_lhs(
        x.t().contiguous(), tile_size=block_size
    )

    assert not triton_fp8.isnan().any(), "fp8 output must not contain NaNs"
    assert not ref_fp8.isnan().any(), "fp8 output must not contain NaNs"

    triton_fp32 = triton_fp8.to(torch.float32)
    ref_fp32 = ref_fp8.to(torch.float32)

    torch.testing.assert_close(
        triton_fp32,
        ref_fp32,
        atol=0,
        rtol=0,
        msg=f"Quantized tensors differ: max diff = {(triton_fp32 - ref_fp32).abs().max().item()}",
    )

    torch.testing.assert_close(
        triton_scale,
        ref_scale,
        atol=0,
        rtol=0,
        msg=f"Scales differ: max diff = {(triton_scale - ref_scale).abs().max().item()}",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_90() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM90+, MI300, or MI350)",
)
@pytest.mark.parametrize("block_size", [128, 256])
@pytest.mark.parametrize("M,K", [(4096, 1024), (4096, 4 * 4096)])
def test_triton_quantize_fp8_weight_quant_rhs(M, K, block_size: int):
    device = "cuda"
    x = torch.randn(M, K, device=device)

    x[:block_size, :block_size] = 0.0

    triton_fp8, triton_scale = triton_fp8_blockwise_weight_quant_rhs(
        x,
        block_size=block_size,
    )
    ref_fp8, ref_scale = torch_blockwise_scale_weight_quant(x, tile_size=block_size)

    assert not ref_fp8.isnan().any(), "fp8 output must not contain NaNs"
    assert not triton_fp8.isnan().any(), "fp8 output must not contain NaNs"

    triton_fp32 = triton_fp8.to(torch.float32)
    ref_fp32 = ref_fp8.to(torch.float32)

    torch.testing.assert_close(
        triton_fp32,
        ref_fp32,
        atol=0,
        rtol=0,
        msg=f"Quantized tensors differ: max diff = {(triton_fp32 - ref_fp32).abs().max().item()}",
    )

    torch.testing.assert_close(
        triton_scale,
        ref_scale,
        atol=0,
        rtol=0,
        msg=f"Scales differ: max diff = {(triton_scale - ref_scale).abs().max().item()}",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_90() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM90+, MI300, or MI350)",
)
@pytest.mark.parametrize("block_size", [128, 256])
def test_triton_quantize_fp8_weight_quant_transposed_rhs(block_size: int):
    device = "cuda"
    M = 512
    K = 2048
    x = torch.randn(M, K, device=device)

    x[:block_size, :block_size] = 0.0

    triton_fp8, triton_scale = triton_fp8_blockwise_weight_quant_transposed_rhs(
        x,
        block_size=block_size,
    )
    ref_fp8, ref_scale = torch_blockwise_scale_weight_quant(
        x.t().contiguous(), tile_size=block_size
    )

    assert not ref_fp8.isnan().any(), "fp8 output must not contain NaNs"
    assert not triton_fp8.isnan().any(), "fp8 output must not contain NaNs"

    triton_fp32 = triton_fp8.to(torch.float32)
    ref_fp32 = ref_fp8.to(torch.float32)

    torch.testing.assert_close(
        triton_fp32,
        ref_fp32,
        atol=0,
        rtol=0,
        msg=f"Quantized tensors differ: max diff = {(triton_fp32 - ref_fp32).abs().max().item()}",
    )

    torch.testing.assert_close(
        triton_scale,
        ref_scale,
        atol=0,
        rtol=0,
        msg=f"Scales differ: max diff = {(triton_scale - ref_scale).abs().max().item()}",
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.skipif(
    not (is_sm_at_least_89() or is_MI300() or is_MI350()),
    reason="Requires FP8-capable GPU (CUDA SM89+, MI300, or MI350)",
)
@pytest.mark.skipif(is_ROCM(), reason="Blockwise FP8 GEMM has numerical issues on ROCm")
@pytest.mark.skipif(
    version.parse(triton.__version__) < version.parse("3.3.0"),
    reason="Triton version < 3.3.0, test skipped",
)
@pytest.mark.parametrize("K", [64, 200, 300])
def test_triton_fp8_gemm_non_divisible_k(K):
    M, N, block_size = 256, 256, 128
    k_blocks = triton.cdiv(K, block_size)

    a_q = torch.full((M, K), 100.0, device="cuda", dtype=e4m3_dtype)
    a_q[0, :] = 1.0
    b_q = torch.ones((N, K), device="cuda", dtype=e4m3_dtype).T  # col-major (K, N)

    # Distinct per-K-block reciprocal scales
    k_scales = torch.arange(1, k_blocks + 1, device="cuda", dtype=torch.float32)
    a_s = (
        k_scales[:, None].expand(k_blocks, M).contiguous().T
    )  # col-major (M, k_blocks)
    b_s_1 = torch.ones((k_blocks, N), device="cuda", dtype=torch.float32)
    b_s_128 = torch.ones(
        (N // block_size, k_blocks), device="cuda", dtype=torch.float32
    ).T  # col-major (k_blocks, N // block_size)

    c_128x1 = triton_fp8_gemm_1x128_128x1(
        a_q, b_q, a_s, b_s_1, block_size=block_size, out_dtype=torch.float32
    )
    c_128x128 = triton_fp8_gemm_1x128_128x128(
        a_q, b_q, a_s, b_s_128, block_size=block_size, out_dtype=torch.float32
    )

    # Reference blockwise accumulation
    ref = torch.zeros((M, N), device="cuda", dtype=torch.float32)
    for kb in range(k_blocks):
        k0 = kb * block_size
        k1 = min(k0 + block_size, K)
        ref += (
            (a_q[:, k0:k1].float() @ b_q[k0:k1, :].float())
            * a_s[:, kb : kb + 1]
            * b_s_1[kb : kb + 1, :]
        )

    torch.testing.assert_close(c_128x1, ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(c_128x128, ref, rtol=1e-3, atol=1e-3)
