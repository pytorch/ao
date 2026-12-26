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
_E2M1_VALS = torch.tensor(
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
_FINITE_E4M3 = [b for b in range(256) if b not in (0x7F, 0xFF)]


def _assert_close(actual: torch.Tensor, expected: torch.Tensor, dtype):
    assert actual.shape == expected.shape and actual.dtype == dtype
    tol = 1e-4 if dtype == torch.float32 else (1e-2 if dtype == torch.float16 else 2e-2)
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def _linear_cpu(x, wq, ws, pts=None, swiz=False, bias=None, out_dtype=torch.float32):
    return torch.ops.torchao.nvfp4_linear_cpu(x, wq, ws, pts, swiz, bias, out_dtype)


def _scaled_mm_cpu(
    aq,
    asc,
    wq,
    ws,
    sr=None,
    a_swiz=False,
    w_swiz=False,
    bias=None,
    out_dtype=torch.float32,
):
    return torch.ops.torchao.nvfp4_scaled_mm_cpu(
        aq, asc, wq, ws, sr, a_swiz, w_swiz, bias, out_dtype
    )


def _make_weight(N, K, dtype, is_swizzled=False, pts=None, act_kwargs=None):
    src_dtype = torch.float32 if dtype == torch.float16 else dtype
    w = NVFP4Tensor.to_nvfp4(
        torch.randn(N, K, dtype=src_dtype),
        per_tensor_scale=pts,
        is_swizzled_scales=is_swizzled,
        act_quant_kwargs=act_kwargs,
    )
    return w.to(torch.float16) if dtype == torch.float16 else w


def _all_256_e4m3_scales(nb: int):
    pad = (-len(_FINITE_E4M3)) % nb
    n_fin = (len(_FINITE_E4M3) + pad) // nb
    u8 = torch.zeros((n_fin + 2, nb), dtype=torch.uint8)
    u8[:n_fin] = torch.tensor(_FINITE_E4M3 + [0] * pad, dtype=torch.uint8).view(
        n_fin, nb
    )
    u8[n_fin, :], u8[n_fin + 1, :] = 0x7F, 0xFF
    return u8.view(torch.float8_e4m3fn), n_fin


def _ref_linear(x, w, bias, dtype):
    b_f32 = bias.float() if bias is not None else None
    x_f32 = x.dequantize(torch.float32) if isinstance(x, NVFP4Tensor) else x.float()
    return F.linear(x_f32, w.dequantize(torch.float32), b_f32).to(dtype)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("is_swizzled", [False, True])
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_all_256_e4m3fn_scale_bytes_linear_cpu(is_swizzled, in_dtype):
    for K in [16, 128]:
        nb = K // 16
        scale_f8, n_fin = _all_256_e4m3_scales(nb)
        w_qdata = pack_uint4(torch.full((n_fin + 2, K), 2, dtype=torch.uint8))
        scale_arg = to_blocked(scale_f8) if is_swizzled else scale_f8
        x = torch.zeros((nb, K), dtype=in_dtype)
        for b in range(nb):
            x[b, b * 16] = 1.0

        got = _linear_cpu(x, w_qdata, scale_arg, swiz=is_swizzled).t().contiguous()
        ref = scale_f8.to(torch.float32)
        got_fin = got[:n_fin].view(-1)[: len(_FINITE_E4M3)]
        assert torch.equal(got_fin, ref[:n_fin].view(-1)[: len(_FINITE_E4M3)])

        fin_map = {b: got_fin[i].item() for i, b in enumerate(_FINITE_E4M3)}
        assert fin_map[0x00] == 0.0 and fin_map[0x80] == 0.0
        assert fin_map[0x01] == 2.0**-9 and fin_map[0x07] == 7.0 * (2.0**-9)
        assert fin_map[0x7E] == 448.0 and fin_map[0xFE] == -448.0
        assert torch.all(torch.isnan(got[n_fin:]))
        if K == 16:
            assert (got[n_fin, 0].view(torch.int32).item() & 0x80000000) == 0
            assert (got[n_fin + 1, 0].view(torch.int32).item() & 0x80000000) != 0
        else:
            mix = torch.full((8, nb), 0x38, dtype=torch.uint8)
            mix[0, 7], mix[7, 7] = 0x7F, 0xFF
            mix_f8 = mix.view(torch.float8_e4m3fn)
            mix_out = _linear_cpu(
                x[:1],
                pack_uint4(torch.full((8, K), 2, dtype=torch.uint8)),
                to_blocked(mix_f8) if is_swizzled else mix_f8,
                swiz=is_swizzled,
            )
            assert torch.isnan(mix_out[0, 0]) and torch.isnan(mix_out[0, 7])
            assert torch.equal(mix_out[0, 1:7], torch.ones(6, dtype=torch.float32))


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("act_swiz", [False, True])
@pytest.mark.parametrize("w_swiz", [False, True])
def test_all_256_e4m3fn_scale_bytes_scaled_mm_cpu(act_swiz, w_swiz):
    for K in [16, 128]:
        nb = K // 16
        scale_f8, n_fin = _all_256_e4m3_scales(nb)
        rows = n_fin + 2
        nibs_one = torch.zeros((rows, K), dtype=torch.uint8)
        nibs_one[:, 0::16] = 2
        nibs_sel = torch.zeros((nb, K), dtype=torch.uint8)
        for b in range(nb):
            nibs_sel[b, b * 16] = 2
        q_rows, q_sel = pack_uint4(nibs_one), pack_uint4(nibs_sel)
        ones_f8 = torch.ones((nb, nb), dtype=torch.float32).to(torch.float8_e4m3fn)
        ref_fin = scale_f8.to(torch.float32)[:n_fin].view(-1)[: len(_FINITE_E4M3)]

        out_w = (
            _scaled_mm_cpu(
                q_sel,
                to_blocked(ones_f8) if act_swiz else ones_f8,
                q_rows,
                to_blocked(scale_f8) if w_swiz else scale_f8,
                a_swiz=act_swiz,
                w_swiz=w_swiz,
            )
            .t()
            .contiguous()
        )
        assert torch.equal(out_w[:n_fin].view(-1)[: len(_FINITE_E4M3)], ref_fin)
        assert torch.all(torch.isnan(out_w[n_fin:]))

        out_a = _scaled_mm_cpu(
            q_rows,
            to_blocked(scale_f8) if act_swiz else scale_f8,
            q_sel,
            to_blocked(ones_f8) if w_swiz else ones_f8,
            a_swiz=act_swiz,
            w_swiz=w_swiz,
        )
        assert torch.equal(out_a[:n_fin].view(-1)[: len(_FINITE_E4M3)], ref_fin)
        assert torch.all(torch.isnan(out_a[n_fin:]))


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("in_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [16, 128, 144])
def test_all_16_e2m1_nibbles_even_and_odd(in_dtype, K):
    N, nb = 16, K // 16
    nibs = (
        torch.arange(N, dtype=torch.uint8).unsqueeze(1)
        + torch.arange(K, dtype=torch.uint8)
    ) & 0x0F
    sc = torch.ones((N, nb), dtype=torch.float32).to(torch.float8_e4m3fn)
    out = _linear_cpu(torch.eye(K, dtype=in_dtype), pack_uint4(nibs), sc)
    assert torch.equal(out, _E2M1_VALS[nibs.long()].t())

    a_nibs = (
        torch.arange(16, dtype=torch.uint8)
        .repeat_interleave(16)
        .view(16, 16)
        .repeat(1, nb)
    )
    b_nibs = torch.arange(16, dtype=torch.uint8).repeat(16).view(16, 16).repeat(1, nb)
    mm_out = _scaled_mm_cpu(pack_uint4(a_nibs), sc, pack_uint4(b_nibs), sc)
    assert torch.equal(
        mm_out, _E2M1_VALS[a_nibs.long()] @ _E2M1_VALS[b_nibs.long()].t()
    )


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
@pytest.mark.parametrize("is_swizzled", [False, True])
def test_nvfp4_linear_cpu_shapes_and_dtypes(M, N, K, dtype, is_swizzled):
    torch.manual_seed(42 + M + N + K)
    x = torch.randn(M, K, dtype=dtype)
    w = _make_weight(N, K, dtype, is_swizzled=is_swizzled)
    _assert_close(F.linear(x, w), _ref_linear(x, w, None, dtype), dtype)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("is_swizzled", [False, True])
@pytest.mark.parametrize("use_pts", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_nvfp4_linear_mm_addmm_and_3d(dtype, is_swizzled, use_pts, use_bias):
    torch.manual_seed(123)
    B, S, K, N = 2, 5, 144, 135
    pts = torch.tensor(1.75, dtype=torch.float32) if use_pts else None
    w = _make_weight(N, K, dtype, is_swizzled=is_swizzled, pts=pts)
    bias = torch.randn(N, dtype=dtype) if use_bias else None

    x3d = torch.randn(B, S, K, dtype=dtype)
    x_nc = torch.randn(B, S * 2, K, dtype=dtype)[:, ::2, :]
    assert not x_nc.is_contiguous()
    for inp in (x3d, x3d[0, 0], x_nc):
        _assert_close(F.linear(inp, w, bias), _ref_linear(inp, w, bias, dtype), dtype)

    w_t = w.t()
    w_t_f32 = w_t.dequantize(torch.float32)
    x2d = torch.randn(17, K, dtype=dtype)
    if use_bias:
        ref = torch.addmm(bias.float(), x2d.float(), w_t_f32).to(dtype)
        _assert_close(torch.addmm(bias, x2d, w_t), ref, dtype)
    else:
        _assert_close(
            torch.mm(x2d, w_t), torch.mm(x2d.float(), w_t_f32).to(dtype), dtype
        )
        _assert_close(
            torch.matmul(x3d, w_t), torch.matmul(x3d.float(), w_t_f32).to(dtype), dtype
        )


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
@pytest.mark.parametrize("act_swiz", [False, True])
@pytest.mark.parametrize("w_swiz", [False, True])
@pytest.mark.parametrize("use_pts", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_nvfp4_dynamic_scaled_mm_cpu(
    M, N, K, dtype, act_swiz, w_swiz, use_pts, use_bias
):
    if (M, N, K) not in [(1, 135, 144), (17, 135, 512)] and (
        act_swiz != w_swiz or use_pts or use_bias
    ):
        return
    torch.manual_seed(99 + M + N + K)
    x = torch.randn(M, K, dtype=dtype)
    w_hp = torch.randn(N, K, dtype=dtype)
    w_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(w_hp))) if use_pts else None
    bias = torch.randn(N, dtype=dtype) if use_bias else None
    w = NVFP4Tensor.to_nvfp4(
        w_hp,
        per_tensor_scale=w_pts,
        is_swizzled_scales=w_swiz,
        act_quant_kwargs=QuantizeTensorToNVFP4Kwargs(
            is_swizzled_scales=act_swiz, use_dynamic_per_tensor_scale=use_pts
        ),
    )
    x_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(x))) if use_pts else None
    x_q = NVFP4Tensor.to_nvfp4(x, per_tensor_scale=x_pts, is_swizzled_scales=act_swiz)
    ref = _ref_linear(x_q, w, bias, dtype)

    _assert_close(F.linear(x, w, bias), ref, dtype)
    _assert_close(F.linear(x_q, w, bias), ref, dtype)
    out_mm = torch.mm(x_q, w.t()) if bias is None else torch.addmm(bias, x_q, w.t())
    _assert_close(out_mm, ref, dtype)


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("is_swizzled", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_nvfp4_3d_prequantized_and_direct_fp16(is_swizzled, dtype):
    torch.manual_seed(2026)
    K, N = 144, 135
    w_hp = torch.randn(N, K, dtype=dtype)
    w = NVFP4Tensor.to_nvfp4(
        w_hp,
        per_tensor_scale=per_tensor_amax_to_scale(torch.amax(torch.abs(w_hp))),
        is_swizzled_scales=is_swizzled,
        act_quant_kwargs=QuantizeTensorToNVFP4Kwargs(
            is_swizzled_scales=is_swizzled, use_dynamic_per_tensor_scale=True
        ),
    )
    bias = torch.randn(N, dtype=dtype)
    shapes = [(2, 5, K), (2, 128, K)] if not is_swizzled else [(1, 5, K), (2, 128, K)]
    for B, S, _ in shapes:
        x = torch.randn(B, S, K, dtype=dtype)
        x_pts = per_tensor_amax_to_scale(torch.amax(torch.abs(x)))
        x_q = NVFP4Tensor.to_nvfp4(
            x, per_tensor_scale=x_pts, is_swizzled_scales=is_swizzled
        )
        assert x_q.scale.dim() == 3
        _assert_close(F.linear(x_q, w, bias), _ref_linear(x_q, w, bias, dtype), dtype)
        if is_swizzled and dtype == torch.bfloat16 and (B, S) == (1, 5):
            x_2d = x.view(-1, K)
            x2_q = NVFP4Tensor.to_nvfp4(
                x_2d, per_tensor_scale=x_pts, is_swizzled_scales=True
            )
            _assert_close(
                F.linear(x, w, bias),
                _ref_linear(x2_q, w, bias, dtype).view(B, S, N),
                dtype,
            )
            out_f16 = _scaled_mm_cpu(
                x2_q.qdata,
                x2_q.scale,
                w.qdata,
                w.scale,
                x_pts * w.per_tensor_scale,
                True,
                True,
                bias.half(),
                torch.float16,
            )
            _assert_close(
                out_f16, _ref_linear(x2_q, w, bias.half(), torch.float16), torch.float16
            )


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("is_swizzled", [False, True])
@pytest.mark.parametrize("use_bias", [False, True])
def test_nvfp4_cpu_k_zero_fake_and_empty(dtype, is_swizzled, use_bias):
    if dtype == torch.float32 and not is_swizzled and not use_bias:
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode():
            wq = torch.empty((64, 64), dtype=torch.uint8)
            ws = torch.empty((64, 8), dtype=torch.float8_e4m3fn)
            y = _linear_cpu(
                torch.empty((2, 5, 128), dtype=torch.bfloat16),
                wq,
                ws,
                out_dtype=torch.bfloat16,
            )
            assert y.shape == (2, 5, 64) and y.dtype == torch.bfloat16
            z = _scaled_mm_cpu(
                torch.empty((10, 64), dtype=torch.uint8),
                torch.empty((10, 8), dtype=torch.float8_e4m3fn),
                wq,
                ws,
                out_dtype=torch.float32,
            )
            assert z.shape == (10, 64) and z.dtype == torch.float32
        assert _linear_cpu(
            torch.empty((0, 128)),
            torch.zeros((16, 64), dtype=torch.uint8),
            torch.zeros((16, 8), dtype=torch.float8_e4m3fn),
        ).shape == (0, 16)

    wq = torch.empty((8, 0), dtype=torch.uint8)
    ws = torch.empty((0,) if is_swizzled else (8, 0), dtype=torch.float8_e4m3fn)
    aq = torch.empty((6, 0), dtype=torch.uint8)
    asc = torch.empty((0,) if is_swizzled else (6, 0), dtype=torch.float8_e4m3fn)
    bias = torch.arange(1, 9, dtype=dtype) if use_bias else None
    nan_s = torch.tensor(float("nan"), dtype=torch.float32)

    out = _linear_cpu(
        torch.empty((2, 3, 0), dtype=dtype), wq, ws, None, is_swizzled, bias, dtype
    )
    exp = (
        bias.view(1, 1, 8).expand(2, 3, 8).contiguous()
        if use_bias
        else torch.zeros((2, 3, 8), dtype=dtype)
    )
    assert out.shape == (2, 3, 8) and out.dtype == dtype and torch.equal(out, exp)
    assert torch.all(
        torch.isnan(
            _linear_cpu(
                torch.empty((2, 3, 0), dtype=dtype),
                wq,
                ws,
                nan_s,
                is_swizzled,
                bias,
                dtype,
            )
        )
    )

    mm = _scaled_mm_cpu(aq, asc, wq, ws, None, is_swizzled, is_swizzled, bias, dtype)
    assert mm.shape == (6, 8) and mm.dtype == dtype and torch.equal(mm, exp.view(6, 8))
    assert torch.all(
        torch.isnan(
            _scaled_mm_cpu(
                aq, asc, wq, ws, nan_s, is_swizzled, is_swizzled, bias, dtype
            )
        )
    )


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nvfp4_cpu_bias_requires_grad_and_dtype_fallback(dtype):
    torch.manual_seed(314)
    M, K, N = 5, 144, 32
    x, w_hp, grad_out = (
        torch.randn(M, K, dtype=dtype),
        torch.randn(N, K, dtype=dtype),
        torch.randn(M, N, dtype=dtype),
    )
    w_dyn = NVFP4Tensor.to_nvfp4(w_hp, act_quant_kwargs=QuantizeTensorToNVFP4Kwargs())
    w_wo = NVFP4Tensor.to_nvfp4(w_hp)
    x_q = NVFP4Tensor.to_nvfp4(x)

    for run in (
        lambda b: F.linear(x, w_dyn, b),
        lambda b: torch.addmm(b, x_q, w_dyn.t()),
        lambda b: F.linear(x, w_wo, b),
    ):
        bias = torch.randn(N, dtype=dtype, requires_grad=True)
        out = run(bias)
        assert out.requires_grad
        (out * grad_out).sum().backward()
        _assert_close(bias.grad, grad_out.sum(dim=0), dtype)

    bias_f64 = torch.randn(N, dtype=torch.float64)
    _assert_close(
        F.linear(x_q, w_dyn, bias_f64),
        _ref_linear(x_q, w_dyn, bias_f64.to(dtype), dtype),
        dtype,
    )


@skip_if_no_nvfp4_cpu
@pytest.mark.parametrize("is_swizzled", [False, True])
def test_nvfp4_cpu_torch_compile_fullgraph(is_swizzled):
    torch.manual_seed(77)
    x = torch.randn(5, 144, dtype=torch.bfloat16)
    bias = torch.randn(32, dtype=torch.bfloat16)
    w_wo = _make_weight(32, 144, torch.bfloat16, is_swizzled=is_swizzled)
    w_dyn = _make_weight(
        32,
        144,
        torch.bfloat16,
        is_swizzled=is_swizzled,
        act_kwargs=QuantizeTensorToNVFP4Kwargs(is_swizzled_scales=False),
    )
    compiled = torch.compile(lambda a, w, b: F.linear(a, w, b), fullgraph=True)
    _assert_close(compiled(x, w_wo, bias), F.linear(x, w_wo, bias), torch.bfloat16)
    _assert_close(compiled(x, w_dyn, bias), F.linear(x, w_dyn, bias), torch.bfloat16)


@skip_if_no_nvfp4_cpu
def test_nvfp4_cpu_validation_errors():
    x = torch.randn(4, 32, dtype=torch.float32)
    wq = torch.zeros((8, 16), dtype=torch.uint8)
    ws = torch.ones((8, 2), dtype=torch.float8_e4m3fn)
    aq = torch.zeros((4, 16), dtype=torch.uint8)
    asc = torch.ones((4, 2), dtype=torch.float8_e4m3fn)

    bad_calls = [
        lambda: _linear_cpu(
            torch.randn(4, 14), torch.zeros((8, 7), dtype=torch.uint8), ws
        ),
        lambda: _linear_cpu(torch.randn(4, 16), wq, ws),
        lambda: _linear_cpu(x, wq.t(), ws),
        lambda: _linear_cpu(x, wq.to(torch.int32), ws),
        lambda: _linear_cpu(x, wq, torch.ones((8, 3), dtype=torch.float8_e4m3fn)),
        lambda: _linear_cpu(x, wq, torch.ones((8, 2), dtype=torch.float32)),
        lambda: _linear_cpu(x, wq, ws, swiz=True),
        lambda: _linear_cpu(x.double(), wq, ws),
        lambda: _linear_cpu(x, wq, ws, out_dtype=torch.float64),
        lambda: _linear_cpu(x, wq, ws, pts=torch.ones(2)),
        lambda: _linear_cpu(x, wq, ws, bias=torch.zeros(7)),
        lambda: _linear_cpu(x, wq, ws, bias=torch.zeros(8, dtype=torch.float64)),
        lambda: _scaled_mm_cpu(aq, asc, torch.zeros((8, 8), dtype=torch.uint8), ws),
        lambda: _scaled_mm_cpu(aq.t(), asc, wq, ws),
        lambda: _scaled_mm_cpu(aq, asc, wq, ws, a_swiz=True),
        lambda: _scaled_mm_cpu(aq, asc, wq, ws, sr=torch.ones(2)),
        lambda: _scaled_mm_cpu(aq, asc, wq, ws, out_dtype=torch.float64),
    ]
    for fn in bad_calls:
        with pytest.raises(RuntimeError):
            fn()
