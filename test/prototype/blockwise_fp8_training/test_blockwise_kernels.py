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
@pytest.mark.skipif(not is_sm_at_least_89(), reason="requires sm89+")
@pytest.mark.parametrize("K", [128, 129, 200])
@pytest.mark.parametrize("rhs_block_size", [(128, 1), (128, 128)])
def test_triton_fp8_gemm_partial_k_tile(K, rhs_block_size):
    # Regression test: when K is not divisible by BLOCK_SIZE_K (128), the
    # K-tail mask must advance with the K-loop instead of reloading
    # out-of-bounds elements in later iterations.
    torch.manual_seed(0)
    M, N = 128, 128
    k_blocks = (K + 127) // 128
    a = torch.randn(M, K, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(N, K, device="cuda").to(torch.float8_e4m3fn).t()
    # Unit scales; a_s is column-major and b is column-major, as required
    # by the GEMM wrappers.
    a_s = torch.ones(k_blocks, M, device="cuda").t()
    if rhs_block_size == (128, 1):
        b_s = torch.ones(k_blocks, N, device="cuda")
        gemm = triton_fp8_gemm_1x128_128x1
    else:
        b_s = torch.ones(k_blocks, (N + 127) // 128, device="cuda")
        gemm = triton_fp8_gemm_1x128_128x128
    out = gemm(a, b, a_s, b_s, out_dtype=torch.float32)
    ref = a.float() @ b.float()
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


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
