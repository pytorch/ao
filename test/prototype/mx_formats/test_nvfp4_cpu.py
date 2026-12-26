# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
import torch.nn.functional as F

from torchao.prototype.mx_formats.kernels import pack_uint4
from torchao.prototype.mx_formats.nvfp4_tensor import (
    NVFP4Tensor,
    QuantizeTensorToNVFP4Kwargs,
    per_tensor_amax_to_scale,
)
from torchao.prototype.mx_formats.utils import to_blocked

_HAS_NVFP4_CPU = (
    hasattr(torch.ops.torchao, "nvfp4_linear_cpu")
    and hasattr(torch.ops.torchao, "nvfp4_scaled_mm_cpu")
    and torch._C._dispatch_has_kernel_for_dispatch_key(
        "torchao::nvfp4_linear_cpu", "CPU"
    )
    and torch._C._dispatch_has_kernel_for_dispatch_key(
        "torchao::nvfp4_scaled_mm_cpu", "CPU"
    )
)

skip_if_no_nvfp4_cpu = pytest.mark.skipif(
    not _HAS_NVFP4_CPU, reason="nvfp4 CPU kernels not built"
)


def _e2m1_ref_values() -> torch.Tensor:
    return torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=torch.float32,
    )


def _assert_close_for_dtype(actual: torch.Tensor, expected: torch.Tensor, dtype):
    assert actual.shape == expected.shape
    assert actual.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    elif dtype == torch.float16:
        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    else:
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("is_swizzled_scales", [False, True])
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_all_256_e4m3fn_scale_bytes_linear_cpu(is_swizzled_scales, in_dtype):
    """Verify all 256 float8_e4m3fn scale bytes (0x00..0xFF) including NaN, -0.0,
    all subnormals (0x01..0x07, 0x81..0x87), and +/-448.0 match PyTorch exactly.
    """
    # Part 1: All 256 scale bytes isolated per row (K=16, N=256) and in K=128
    # (8 blocks/row where 0x7F and 0xFF live in dedicated rows so 0.0 * NaN = NaN
    # IEEE-754 propagation does not mask sibling finite blocks in the same row).
    for K in [16, 128]:
        nb = K // 16
        # Pack weight = +1.0 (E2M1 code 2) in every element so each block dot
        # product against a 1-hot activation vector extracts the exact scale byte.
        finite_bytes = [b for b in range(256) if b not in (0x7F, 0xFF)]
        # Pad finite_bytes to a multiple of nb with 0x00
        pad = (-len(finite_bytes)) % nb
        finite_padded = finite_bytes + [0] * pad
        n_finite_rows = len(finite_padded) // nb
        # Add 2 dedicated rows for +NaN (0x7F) and -NaN (0xFF)
        N = n_finite_rows + 2
        scale_u8 = torch.zeros((N, nb), dtype=torch.uint8)
        scale_u8[:n_finite_rows] = torch.tensor(finite_padded, dtype=torch.uint8).view(
            n_finite_rows, nb
        )
        scale_u8[n_finite_rows, :] = 0x7F
        scale_u8[n_finite_rows + 1, :] = 0xFF

        w_nibs = torch.full((N, K), 2, dtype=torch.uint8)
        w_qdata = pack_uint4(w_nibs)
        scale_f8 = scale_u8.view(torch.float8_e4m3fn)
        scale_arg = to_blocked(scale_f8) if is_swizzled_scales else scale_f8

        # Build M=nb one-hot activation rows where row b has 1.0 in block b col 0.
        x = torch.zeros((nb, K), dtype=in_dtype)
        for b in range(nb):
            x[b, b * 16] = 1.0

        out = torch.ops.torchao.nvfp4_linear_cpu(
            x, w_qdata, scale_arg, None, is_swizzled_scales, None, torch.float32
        )
        # out.t() has shape [N, nb] matching scale_f8[n, b].
        got_2d = out.t().contiguous()
        ref_2d = scale_f8.to(torch.float32)

        # All 254 finite scale bytes must match PyTorch bit-for-bit.
        got_fin = got_2d[:n_finite_rows].view(-1)[: len(finite_bytes)]
        ref_fin = ref_2d[:n_finite_rows].view(-1)[: len(finite_bytes)]
        assert torch.equal(got_fin, ref_fin)

        # Spot-check key boundary values across finite_bytes
        fin_map = {b: got_fin[i].item() for i, b in enumerate(finite_bytes)}
        assert fin_map[0x00] == 0.0
        assert fin_map[0x80] == 0.0
        assert fin_map[0x01] == 2.0**-9
        assert fin_map[0x07] == 7.0 * (2.0**-9)
        assert fin_map[0x7E] == 448.0
        assert fin_map[0xFE] == -448.0

        # NaN rows (0x7F and 0xFF) must produce NaN everywhere (and preserve sign
        # when K=16 where no other block's NaN overwrites the lane).
        assert torch.all(torch.isnan(got_2d[n_finite_rows]))
        assert torch.all(torch.isnan(got_2d[n_finite_rows + 1]))
        if K == 16:
            assert (got_2d[n_finite_rows, 0].view(torch.int32).item() & 0x80000000) == 0
            assert (
                got_2d[n_finite_rows + 1, 0].view(torch.int32).item() & 0x80000000
            ) != 0

        # Also verify IEEE-754 0.0 * NaN = NaN propagation matches PyTorch dequantize
        if K == 128:
            mix_u8 = torch.zeros((8, nb), dtype=torch.uint8)
            mix_u8[:, :] = 0x38  # 1.0
            mix_u8[0, 7] = 0x7F  # +NaN in last block of row 0
            mix_u8[7, 7] = 0xFF  # -NaN in last block of row 7
            mix_f8 = mix_u8.view(torch.float8_e4m3fn)
            mix_w = pack_uint4(torch.full((8, K), 2, dtype=torch.uint8))
            mix_out = torch.ops.torchao.nvfp4_linear_cpu(
                x[:1],
                mix_w,
                to_blocked(mix_f8) if is_swizzled_scales else mix_f8,
                None,
                is_swizzled_scales,
                None,
                torch.float32,
            )
            assert torch.isnan(mix_out[0, 0])
            assert torch.isnan(mix_out[0, 7])
            assert torch.equal(mix_out[0, 1:7], torch.ones(6, dtype=torch.float32))


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("act_swizzled", [False, True])
@pytest.mark.parametrize("weight_swizzled", [False, True])
def test_all_256_e4m3fn_scale_bytes_scaled_mm_cpu(act_swizzled, weight_swizzled):
    """Verify all 256 E4M3FN scale bytes in both act_scale and weight_scale of
    nvfp4_scaled_mm_cpu across main (K=128) and tail (K=16) paths.
    """
    finite_bytes = [b for b in range(256) if b not in (0x7F, 0xFF)]
    for K in [16, 128]:
        nb = K // 16
        pad = (-len(finite_bytes)) % nb
        finite_padded = finite_bytes + [0] * pad
        n_finite_rows = len(finite_padded) // nb
        rows = n_finite_rows + 2

        scale_u8 = torch.zeros((rows, nb), dtype=torch.uint8)
        scale_u8[:n_finite_rows] = torch.tensor(finite_padded, dtype=torch.uint8).view(
            n_finite_rows, nb
        )
        scale_u8[n_finite_rows, :] = 0x7F
        scale_u8[n_finite_rows + 1, :] = 0xFF
        scale_f8 = scale_u8.view(torch.float8_e4m3fn)

        # Pack +1.0 (code 2) in element 0 of each block, 0.0 elsewhere -> dot = 1.0 per block
        nibs_one = torch.zeros((rows, K), dtype=torch.uint8)
        nibs_one[:, 0::16] = 2
        qdata_rows = pack_uint4(nibs_one)

        nibs_sel = torch.zeros((nb, K), dtype=torch.uint8)
        for b in range(nb):
            nibs_sel[b, b * 16] = 2
        qdata_sel = pack_uint4(nibs_sel)
        ones_f8 = torch.ones((nb, nb), dtype=torch.float32).to(torch.float8_e4m3fn)
        ref_2d = scale_f8.to(torch.float32)

        # Case 1: all 256 scale bytes in weight_scale
        out_w = torch.ops.torchao.nvfp4_scaled_mm_cpu(
            qdata_sel,
            to_blocked(ones_f8) if act_swizzled else ones_f8,
            qdata_rows,
            to_blocked(scale_f8) if weight_swizzled else scale_f8,
            None,
            act_swizzled,
            weight_swizzled,
            None,
            torch.float32,
        )
        got_w = out_w.t().contiguous()
        assert torch.equal(
            got_w[:n_finite_rows].view(-1)[: len(finite_bytes)],
            ref_2d[:n_finite_rows].view(-1)[: len(finite_bytes)],
        )
        assert torch.all(torch.isnan(got_w[n_finite_rows:]))

        # Case 2: all 256 scale bytes in act_scale
        out_a = torch.ops.torchao.nvfp4_scaled_mm_cpu(
            qdata_rows,
            to_blocked(scale_f8) if act_swizzled else scale_f8,
            qdata_sel,
            to_blocked(ones_f8) if weight_swizzled else ones_f8,
            None,
            act_swizzled,
            weight_swizzled,
            None,
            torch.float32,
        )
        assert torch.equal(
            out_a[:n_finite_rows].view(-1)[: len(finite_bytes)],
            ref_2d[:n_finite_rows].view(-1)[: len(finite_bytes)],
        )
        assert torch.all(torch.isnan(out_a[n_finite_rows:]))


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [16, 128, 144])
def test_all_16_e2m1_nibbles_even_and_odd(in_dtype, K):
    """Verify all 16 E2M1 nibble codes in both low (even) and high (odd)
    positions across main (K=128), tail (K=16), and mixed (K=144) paths.
    """
    N = 16
    nb = K // 16
    # Row n contains every code 0..15 shifted by n across all 16 positions in each block
    cols = torch.arange(K, dtype=torch.uint8)
    rows = torch.arange(N, dtype=torch.uint8).unsqueeze(1)
    nibs = (rows + cols) & 0x0F
    w_qdata = pack_uint4(nibs)
    w_scale = torch.ones((N, nb), dtype=torch.float32).to(torch.float8_e4m3fn)

    # Identity activation [K, K] reads out every single individual weight element
    x = torch.eye(K, dtype=in_dtype)
    out = torch.ops.torchao.nvfp4_linear_cpu(
        x, w_qdata, w_scale, None, False, None, torch.float32
    )
    e2m1 = _e2m1_ref_values()
    ref = e2m1[nibs.long()].t()
    assert torch.equal(out, ref)

    # Also verify exact NVFP4 x NVFP4 for all 16 x 16 pairs of E2M1 codes
    a_nibs = torch.arange(16, dtype=torch.uint8).repeat_interleave(16).view(16, 16)
    b_nibs = torch.arange(16, dtype=torch.uint8).repeat(16).view(16, 16)
    # Repeat across K//16 blocks so both main and tail are covered
    a_nibs = a_nibs.repeat(1, nb)
    b_nibs = b_nibs.repeat(1, nb)
    a_q = pack_uint4(a_nibs)
    b_q = pack_uint4(b_nibs)
    sc = torch.ones((16, nb), dtype=torch.float32).to(torch.float8_e4m3fn)
    mm_out = torch.ops.torchao.nvfp4_scaled_mm_cpu(
        a_q, sc, b_q, sc, None, False, False, None, torch.float32
    )
    mm_ref = e2m1[a_nibs.long()] @ e2m1[b_nibs.long()].t()
    assert torch.equal(mm_out, mm_ref)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize(
    "M,N,K",
    [
        (1, 1, 16),
        (1, 7, 32),
        (1, 8, 48),
        (1, 32, 64),
        (1, 128, 128),
        (1, 135, 144),
        (2, 7, 144),
        (5, 32, 512),
        (17, 135, 512),
        (64, 256, 512),
        (1, 256, 4096),
        (2, 128, 4096),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("is_swizzled_scales", [False, True])
def test_nvfp4_linear_cpu_shapes_and_dtypes(M, N, K, dtype, is_swizzled_scales):
    torch.manual_seed(42 + M + N + K)
    x = torch.randn(M, K, dtype=dtype)
    w_hp = torch.randn(N, K, dtype=torch.bfloat16 if dtype == torch.float16 else dtype)
    w_nvfp4 = NVFP4Tensor.to_nvfp4(w_hp, is_swizzled_scales=is_swizzled_scales)
    if dtype == torch.float16:
        w_nvfp4 = w_nvfp4.to(torch.float16)

    out = F.linear(x, w_nvfp4)
    ref = F.linear(x.float(), w_nvfp4.dequantize(torch.float32)).to(dtype)
    _assert_close_for_dtype(out, ref, dtype)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("is_swizzled_scales", [False, True])
@pytest.mark.parametrize("use_per_tensor_scale", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_nvfp4_linear_cpu_scales_bias_and_3d(
    dtype, is_swizzled_scales, use_per_tensor_scale, use_bias
):
    torch.manual_seed(123)
    B, S, K, N = 2, 5, 144, 135
    x = torch.randn(B, S, K, dtype=dtype)
    w_hp = torch.randn(N, K, dtype=torch.float32 if dtype == torch.float16 else dtype)
    pts = torch.tensor(1.75, dtype=torch.float32) if use_per_tensor_scale else None
    w_nvfp4 = NVFP4Tensor.to_nvfp4(
        w_hp, per_tensor_scale=pts, is_swizzled_scales=is_swizzled_scales
    )
    if dtype == torch.float16:
        w_nvfp4 = w_nvfp4.to(torch.float16)
    bias = torch.randn(N, dtype=dtype) if use_bias else None

    out = F.linear(x, w_nvfp4, bias)
    ref = F.linear(
        x.float(),
        w_nvfp4.dequantize(torch.float32),
        bias.float() if bias is not None else None,
    ).to(dtype)
    _assert_close_for_dtype(out, ref, dtype)

    # Also test 1D input [K] -> [N]
    x1d = x[0, 0]
    out1d = F.linear(x1d, w_nvfp4, bias)
    ref1d = F.linear(
        x1d.float(),
        w_nvfp4.dequantize(torch.float32),
        bias.float() if bias is not None else None,
    ).to(dtype)
    _assert_close_for_dtype(out1d, ref1d, dtype)

    # Also test non-contiguous input slice
    x_nc = torch.randn(B, S * 2, K, dtype=dtype)[:, ::2, :]
    assert not x_nc.is_contiguous()
    out_nc = F.linear(x_nc, w_nvfp4, bias)
    ref_nc = F.linear(
        x_nc.float(),
        w_nvfp4.dequantize(torch.float32),
        bias.float() if bias is not None else None,
    ).to(dtype)
    _assert_close_for_dtype(out_nc, ref_nc, dtype)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("is_swizzled_scales", [False, True])
@pytest.mark.parametrize("use_per_tensor_scale", [False, True])
def test_nvfp4_mm_and_addmm_cpu(dtype, is_swizzled_scales, use_per_tensor_scale):
    torch.manual_seed(77)
    M, K, N = 17, 144, 135
    x = torch.randn(M, K, dtype=dtype)
    w_hp = torch.randn(N, K, dtype=torch.float32 if dtype == torch.float16 else dtype)
    pts = torch.tensor(1.75, dtype=torch.float32) if use_per_tensor_scale else None
    w_nvfp4 = NVFP4Tensor.to_nvfp4(
        w_hp, per_tensor_scale=pts, is_swizzled_scales=is_swizzled_scales
    )
    if dtype == torch.float16:
        w_nvfp4 = w_nvfp4.to(torch.float16)
    w_t = w_nvfp4.t()
    bias = torch.randn(N, dtype=dtype)

    out_mm = torch.mm(x, w_t)
    ref_mm = torch.mm(x.float(), w_t.dequantize(torch.float32)).to(dtype)
    _assert_close_for_dtype(out_mm, ref_mm, dtype)

    out_addmm = torch.addmm(bias, x, w_t)
    ref_addmm = torch.addmm(bias.float(), x.float(), w_t.dequantize(torch.float32)).to(
        dtype
    )
    _assert_close_for_dtype(out_addmm, ref_addmm, dtype)

    # 3D matmul
    x3d = torch.randn(2, 5, K, dtype=dtype)
    out_matmul = torch.matmul(x3d, w_t)
    ref_matmul = torch.matmul(x3d.float(), w_t.dequantize(torch.float32)).to(dtype)
    _assert_close_for_dtype(out_matmul, ref_matmul, dtype)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize(
    "M,N,K",
    [
        (1, 1, 16),
        (1, 7, 48),
        (1, 8, 128),
        (1, 135, 144),
        (5, 32, 144),
        (17, 135, 512),
        (64, 256, 512),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("act_swizzled", [False, True])
@pytest.mark.parametrize("weight_swizzled", [False, True])
@pytest.mark.parametrize("use_pts", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_nvfp4_dynamic_scaled_mm_cpu(
    M, N, K, dtype, act_swizzled, weight_swizzled, use_pts, use_bias
):
    """Test dynamic NVFP4 x NVFP4 via F.linear, torch.mm, torch.addmm, and
    pre-quantized NVFP4Tensor activations against exact FP32 dequantized reference.
    """
    # Keep test count fast while covering every axis thoroughly
    if (M, N, K) not in [(1, 135, 144), (17, 135, 512)] and (
        act_swizzled != weight_swizzled or use_pts or use_bias
    ):
        return

    torch.manual_seed(99 + M + N + K)
    x = torch.randn(M, K, dtype=dtype)
    w_hp = torch.randn(N, K, dtype=dtype)
    w_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(w_hp))) if use_pts else None
    bias = torch.randn(N, dtype=dtype) if use_bias else None

    act_kwargs = QuantizeTensorToNVFP4Kwargs(
        is_swizzled_scales=act_swizzled,
        use_dynamic_per_tensor_scale=use_pts,
    )
    w_nvfp4 = NVFP4Tensor.to_nvfp4(
        w_hp,
        per_tensor_scale=w_pts,
        is_swizzled_scales=weight_swizzled,
        act_quant_kwargs=act_kwargs,
    )

    # Exact reference: quantize x the same way and compute FP32 matmul of dequantized tensors
    x_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(x))) if use_pts else None
    x_nvfp4 = NVFP4Tensor.to_nvfp4(
        x, per_tensor_scale=x_pts, is_swizzled_scales=act_swizzled
    )
    ref = F.linear(
        x_nvfp4.dequantize(torch.float32),
        w_nvfp4.dequantize(torch.float32),
        bias.float() if bias is not None else None,
    ).to(dtype)

    # 1. Dynamic quantization inside F.linear
    out_dyn = F.linear(x, w_nvfp4, bias)
    _assert_close_for_dtype(out_dyn, ref, dtype)

    # 2. Pre-quantized NVFP4 activation in F.linear
    out_preq = F.linear(x_nvfp4, w_nvfp4, bias)
    _assert_close_for_dtype(out_preq, ref, dtype)

    # 3. torch.mm / torch.addmm
    if bias is None:
        out_mm = torch.mm(x_nvfp4, w_nvfp4.t())
        _assert_close_for_dtype(out_mm, ref, dtype)
    else:
        out_addmm = torch.addmm(bias, x_nvfp4, w_nvfp4.t())
        _assert_close_for_dtype(out_addmm, ref, dtype)


@skip_if_no_nvfp4_cpu
def test_nvfp4_scaled_mm_cpu_direct_float16_and_3d_linear():
    torch.manual_seed(55)
    B, S, K, N = 2, 5, 144, 135
    x = torch.randn(B, S, K, dtype=torch.bfloat16)
    w_hp = torch.randn(N, K, dtype=torch.bfloat16)
    w_nvfp4 = NVFP4Tensor.to_nvfp4(
        w_hp,
        per_tensor_scale=torch.tensor(1.75, dtype=torch.float32),
        is_swizzled_scales=True,
        act_quant_kwargs=QuantizeTensorToNVFP4Kwargs(
            is_swizzled_scales=True, use_dynamic_per_tensor_scale=True
        ),
    )
    bias = torch.randn(N, dtype=torch.bfloat16)
    out = F.linear(x, w_nvfp4, bias)

    x_2d = x.view(-1, K)
    x_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(x_2d)))
    x_nvfp4 = NVFP4Tensor.to_nvfp4(
        x_2d, per_tensor_scale=x_pts, is_swizzled_scales=True
    )
    ref = (
        F.linear(
            x_nvfp4.dequantize(torch.float32),
            w_nvfp4.dequantize(torch.float32),
            bias.float(),
        )
        .view(B, S, N)
        .to(torch.bfloat16)
    )
    _assert_close_for_dtype(out, ref, torch.bfloat16)

    # Direct op call with float16 output
    scale_res = x_pts * w_nvfp4.per_tensor_scale
    out_f16 = torch.ops.torchao.nvfp4_scaled_mm_cpu(
        x_nvfp4.qdata,
        x_nvfp4.scale,
        w_nvfp4.qdata,
        w_nvfp4.scale,
        scale_res,
        True,
        True,
        bias.half(),
        torch.float16,
    )
    ref_f16 = F.linear(
        x_nvfp4.dequantize(torch.float32),
        w_nvfp4.dequantize(torch.float32),
        bias.half().float(),
    ).to(torch.float16)
    _assert_close_for_dtype(out_f16, ref_f16, torch.float16)


@skip_if_no_nvfp4_cpu
def test_nvfp4_cpu_fake_tensor_and_empty():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty((2, 5, 128), dtype=torch.bfloat16)
        wq = torch.empty((64, 64), dtype=torch.uint8)
        ws = torch.empty((64, 8), dtype=torch.float8_e4m3fn)
        y = torch.ops.torchao.nvfp4_linear_cpu(
            x, wq, ws, None, False, None, torch.bfloat16
        )
        assert y.shape == (2, 5, 64)
        assert y.dtype == torch.bfloat16

        aq = torch.empty((10, 64), dtype=torch.uint8)
        asc = torch.empty((10, 8), dtype=torch.float8_e4m3fn)
        z = torch.ops.torchao.nvfp4_scaled_mm_cpu(
            aq, asc, wq, ws, None, False, False, None, torch.float32
        )
        assert z.shape == (10, 64)
        assert z.dtype == torch.float32

    # Empty M=0 and N=0 handling
    x0 = torch.empty((0, 128), dtype=torch.float32)
    wq = torch.zeros((16, 64), dtype=torch.uint8)
    ws = torch.zeros((16, 8), dtype=torch.float8_e4m3fn)
    y0 = torch.ops.torchao.nvfp4_linear_cpu(
        x0, wq, ws, None, False, None, torch.float32
    )
    assert y0.shape == (0, 16)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("is_swizzled_scales", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_nvfp4_3d_prequantized_activation_linear_cpu(is_swizzled_scales, dtype):
    """Verify 3D pre-quantized NVFP4Tensor activation in F.linear with both
    unswizzled (3D scale tensor) and swizzled scale layouts.
    """
    torch.manual_seed(2026)
    K, N = 144, 135
    shapes = (
        [(2, 5, K), (2, 128, K)] if not is_swizzled_scales else [(1, 5, K), (2, 128, K)]
    )
    w_hp = torch.randn(N, K, dtype=dtype)
    w_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(w_hp)))
    w_nvfp4 = NVFP4Tensor.to_nvfp4(
        w_hp,
        per_tensor_scale=w_pts,
        is_swizzled_scales=is_swizzled_scales,
        act_quant_kwargs=QuantizeTensorToNVFP4Kwargs(
            is_swizzled_scales=is_swizzled_scales,
            use_dynamic_per_tensor_scale=True,
        ),
    )
    bias = torch.randn(N, dtype=dtype)

    for B, S, _ in shapes:
        x = torch.randn(B, S, K, dtype=dtype)
        x_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(x)))
        x_nvfp4 = NVFP4Tensor.to_nvfp4(
            x, per_tensor_scale=x_pts, is_swizzled_scales=is_swizzled_scales
        )
        assert x_nvfp4.scale.dim() == 3

        out = F.linear(x_nvfp4, w_nvfp4, bias)
        ref = F.linear(
            x_nvfp4.dequantize(torch.float32),
            w_nvfp4.dequantize(torch.float32),
            bias.float(),
        ).to(dtype)
        _assert_close_for_dtype(out, ref, dtype)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_swizzled", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_nvfp4_cpu_k_zero(dtype, is_swizzled, use_bias):
    """Verify K=0 with M>0, N>0 initializes output deterministically, honors
    bias, and preserves IEEE-754 0.0 * NaN = NaN for global scale.
    """
    x = torch.empty((2, 3, 0), dtype=dtype)
    wq = torch.empty((8, 0), dtype=torch.uint8)
    ws = (
        torch.empty((0,), dtype=torch.float8_e4m3fn)
        if is_swizzled
        else torch.empty((8, 0), dtype=torch.float8_e4m3fn)
    )
    bias = torch.arange(1, 9, dtype=dtype) if use_bias else None

    out = torch.ops.torchao.nvfp4_linear_cpu(x, wq, ws, None, is_swizzled, bias, dtype)
    expected = (
        bias.view(1, 1, 8).expand(2, 3, 8).contiguous()
        if use_bias
        else torch.zeros((2, 3, 8), dtype=dtype)
    )
    assert out.shape == (2, 3, 8)
    assert out.dtype == dtype
    assert torch.equal(out, expected)

    # Global scale NaN: 0.0 * NaN = NaN even when K=0
    nan_scale = torch.tensor(float("nan"), dtype=torch.float32)
    out_nan = torch.ops.torchao.nvfp4_linear_cpu(
        x, wq, ws, nan_scale, is_swizzled, bias, dtype
    )
    assert out_nan.shape == (2, 3, 8)
    assert torch.all(torch.isnan(out_nan))

    # Same checks for nvfp4_scaled_mm_cpu
    aq = torch.empty((6, 0), dtype=torch.uint8)
    asc = (
        torch.empty((0,), dtype=torch.float8_e4m3fn)
        if is_swizzled
        else torch.empty((6, 0), dtype=torch.float8_e4m3fn)
    )
    mm_out = torch.ops.torchao.nvfp4_scaled_mm_cpu(
        aq, asc, wq, ws, None, is_swizzled, is_swizzled, bias, dtype
    )
    mm_expected = (
        bias.view(1, 8).expand(6, 8).contiguous()
        if use_bias
        else torch.zeros((6, 8), dtype=dtype)
    )
    assert mm_out.shape == (6, 8)
    assert mm_out.dtype == dtype
    assert torch.equal(mm_out, mm_expected)

    mm_nan = torch.ops.torchao.nvfp4_scaled_mm_cpu(
        aq, asc, wq, ws, nan_scale, is_swizzled, is_swizzled, bias, dtype
    )
    assert mm_nan.shape == (6, 8)
    assert torch.all(torch.isnan(mm_nan))


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nvfp4_cpu_bias_requires_grad_and_dtype_fallback(dtype):
    """Verify bias.requires_grad=True preserves autograd in dynamic and
    weight-only NVFP4 CPU dispatch, and non-fp32/bf16/fp16 bias dtypes fall
    back cleanly without failing C++ dtype checks.
    """
    torch.manual_seed(314)
    M, K, N = 5, 144, 32
    x = torch.randn(M, K, dtype=dtype)
    w_hp = torch.randn(N, K, dtype=dtype)
    grad_out = torch.randn(M, N, dtype=dtype)

    # 1. Dynamic NVFP4 F.linear with bias.requires_grad=True
    w_dyn = NVFP4Tensor.to_nvfp4(
        w_hp,
        is_swizzled_scales=False,
        act_quant_kwargs=QuantizeTensorToNVFP4Kwargs(is_swizzled_scales=False),
    )
    bias_dyn = torch.randn(N, dtype=dtype, requires_grad=True)
    out_dyn = F.linear(x, w_dyn, bias_dyn)
    assert out_dyn.requires_grad
    (out_dyn * grad_out).sum().backward()
    assert bias_dyn.grad is not None
    _assert_close_for_dtype(bias_dyn.grad, grad_out.sum(dim=0), dtype)

    # 2. Dynamic NVFP4 torch.addmm with pre-quantized activation and bias.requires_grad=True
    x_nvfp4 = NVFP4Tensor.to_nvfp4(x, is_swizzled_scales=False)
    bias_addmm = torch.randn(N, dtype=dtype, requires_grad=True)
    out_addmm = torch.addmm(bias_addmm, x_nvfp4, w_dyn.t())
    assert out_addmm.requires_grad
    (out_addmm * grad_out).sum().backward()
    assert bias_addmm.grad is not None
    _assert_close_for_dtype(bias_addmm.grad, grad_out.sum(dim=0), dtype)

    # 3. Dynamic NVFP4 with float64 bias falls back cleanly via bias_1d=None
    bias_f64 = torch.randn(N, dtype=torch.float64)
    out_f64 = F.linear(x_nvfp4, w_dyn, bias_f64)
    ref_f64 = F.linear(
        x_nvfp4.dequantize(torch.float32),
        w_dyn.dequantize(torch.float32),
        bias_f64.to(dtype).float(),
    ).to(dtype)
    _assert_close_for_dtype(out_f64, ref_f64, dtype)

    # 4. Weight-only NVFP4 F.linear with bias.requires_grad=True
    w_wo = NVFP4Tensor.to_nvfp4(w_hp, is_swizzled_scales=False)
    bias_wo = torch.randn(N, dtype=dtype, requires_grad=True)
    out_wo = F.linear(x, w_wo, bias_wo)
    assert out_wo.requires_grad
    (out_wo * grad_out).sum().backward()
    assert bias_wo.grad is not None
    _assert_close_for_dtype(bias_wo.grad, grad_out.sum(dim=0), dtype)
