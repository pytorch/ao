# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""
Tests for FP8 SDPA inference prototype.
"""

import unittest

import torch
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)


def _is_fp8_quant_available():
    """Check if FP8 SDPA quantization Triton kernels can run (SM89+ CUDA)."""
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major, minor) >= (8, 9)


def _is_fp8_sdpa_available():
    """Check if FP8 SDPA is available (requires CUDA and FA3 support)."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    try:
        # Check for FA3 support
        from torch.nn.attention import activate_flash_attention_impl

        activate_flash_attention_impl("FA3")
        return True
    except Exception:
        return False


@common_utils.instantiate_parametrized_tests
class TestFP8SDPAInference(TestCase):
    """Test cases for FP8 SDPA inference."""

    @unittest.skipIf(not _is_fp8_sdpa_available(), "FP8 SDPA requires CUDA and FA3")
    @common_utils.parametrize(
        "shape",
        [
            (2, 8, 1024, 64),
            (1, 8, 4096, 64),
            (1, 16, 1024, 128),
        ],
    )
    @common_utils.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_numerical_accuracy(self, shape, dtype):
        """Test FP8 SDPA matches regular SDPA within acceptable SQNR."""
        from torch.nn.attention import (
            activate_flash_attention_impl,
            restore_flash_attention_impl,
        )

        from torchao.prototype.fp8_sdpa_inference import fp8_sdpa_parallel

        B, H, S, D = shape

        q = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
        k = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
        v = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
        with torch.no_grad():
            # Regular SDPA
            out_regular = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=False
            )

            # FP8 SDPA
            activate_flash_attention_impl("FA3")
            out_fp8 = fp8_sdpa_parallel(q, k, v, is_causal=False)
            restore_flash_attention_impl()

        # Compute SQNR
        sqnr = 10 * torch.log10(
            torch.mean(out_regular.pow(2)) / torch.mean((out_regular - out_fp8).pow(2))
        )

        self.assertGreater(
            sqnr.item(),
            25.0,
            f"SQNR {sqnr.item():.2f} dB is below threshold of 25 dB",
        )

    @unittest.skipIf(not _is_fp8_sdpa_available(), "FP8 SDPA requires CUDA and FA3")
    def test_different_qkv_shapes(self):
        """Test cross-attention case where Q sequence length differs from K/V."""
        from torch.nn.attention import (
            activate_flash_attention_impl,
            restore_flash_attention_impl,
        )

        from torchao.prototype.fp8_sdpa_inference import fp8_sdpa_parallel

        B, H, D = 2, 8, 64
        S_q = 256  # Query sequence length
        S_kv = 1024  # Key/Value sequence length (different from Q)

        q = torch.randn(B, H, S_q, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, S_kv, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, S_kv, D, device="cuda", dtype=torch.bfloat16)

        activate_flash_attention_impl("FA3")
        with torch.no_grad():
            out_fp8 = fp8_sdpa_parallel(q, k, v, is_causal=False)

        # Check output shape is correct
        self.assertEqual(out_fp8.shape, (B, H, S_q, D))

        # Check output is not NaN
        self.assertFalse(torch.isnan(out_fp8).any())
        restore_flash_attention_impl()

    @unittest.skipIf(not _is_fp8_sdpa_available(), "FP8 SDPA requires CUDA and FA3")
    def test_wrap_module_with_fp8_sdpa(self):
        """Test that wrap_module_with_fp8_sdpa correctly wraps a module."""
        from torchao.prototype.fp8_sdpa_inference import wrap_module_with_fp8_sdpa

        class SimpleAttentionModule(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        module = SimpleAttentionModule().cuda()
        wrapped_module = wrap_module_with_fp8_sdpa(module)

        # Check that module is returned
        self.assertIs(wrapped_module, module)

        # Check that forward still works
        B, H, S, D = 1, 4, 128, 64
        q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            out = wrapped_module(q, k, v)

        self.assertEqual(out.shape, (B, H, S, D))
        self.assertFalse(torch.isnan(out).any())

    @unittest.skipIf(not _is_fp8_sdpa_available(), "FP8 SDPA requires CUDA and FA3")
    def test_unsupported_attn_mask_raises(self):
        """Test that providing attn_mask raises ValueError."""
        from torchao.prototype.fp8_sdpa_inference import fp8_sdpa_parallel

        B, H, S, D = 1, 4, 128, 64
        q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        attn_mask = torch.ones(S, S, device="cuda", dtype=torch.bfloat16)

        with self.assertRaises(ValueError) as context:
            fp8_sdpa_parallel(q, k, v, attn_mask=attn_mask)

        self.assertIn("attn_mask", str(context.exception))

    @unittest.skipIf(not _is_fp8_sdpa_available(), "FP8 SDPA requires CUDA and FA3")
    def test_unsupported_dropout_raises(self):
        """Test that providing dropout_p != 0.0 raises ValueError."""
        from torchao.prototype.fp8_sdpa_inference import fp8_sdpa_parallel

        B, H, S, D = 1, 4, 128, 64
        q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)

        with self.assertRaises(ValueError) as context:
            fp8_sdpa_parallel(q, k, v, dropout_p=0.1)

        self.assertIn("dropout_p", str(context.exception))

    @unittest.skipIf(not _is_fp8_sdpa_available(), "FP8 SDPA requires CUDA and FA3")
    def test_causal_attention(self):
        """Test FP8 SDPA with causal masking."""
        from torch.nn.attention import (
            activate_flash_attention_impl,
            restore_flash_attention_impl,
        )

        from torchao.prototype.fp8_sdpa_inference import fp8_sdpa_parallel

        B, H, S, D = 2, 8, 512, 64

        q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)

        activate_flash_attention_impl("FA3")
        try:
            with torch.no_grad():
                # Regular SDPA with causal
                out_regular = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=True
                )

                # FP8 SDPA with causal
                out_fp8 = fp8_sdpa_parallel(q, k, v, is_causal=True)

            # Compute SQNR
            sqnr = 10 * torch.log10(
                torch.mean(out_regular.pow(2))
                / torch.mean((out_regular - out_fp8).pow(2))
            )

            self.assertGreater(
                sqnr.item(),
                25.0,
                f"SQNR {sqnr.item():.2f} dB is below threshold of 25 dB for causal attention",
            )
        finally:
            restore_flash_attention_impl()

    @unittest.skipIf(not _is_fp8_sdpa_available(), "FP8 SDPA requires CUDA and FA3")
    def test_wrap_module_with_compile(self):
        """Test that wrap_module_with_fp8_sdpa correctly wraps a module."""
        from torchao.prototype.fp8_sdpa_inference import wrap_module_with_fp8_sdpa

        class SimpleAttentionModule(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        module = SimpleAttentionModule().cuda()
        wrapped_module = wrap_module_with_fp8_sdpa(module)

        compiled_module = torch.compile(wrapped_module)

        # Check that forward still works
        B, H, S, D = 1, 4, 128, 64
        q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)

        with torch.no_grad():
            out = compiled_module(q, k, v)

        self.assertEqual(out.shape, (B, H, S, D))
        self.assertFalse(torch.isnan(out).any())

    @unittest.skipIf(
        not _is_fp8_quant_available(), "FP8 quantization requires CUDA SM89+"
    )
    def test_quantize_large_tensor_int64_offsets(self):
        """Regression test for #5251: >2^31 element offsets must not overflow int32."""
        from torchao.prototype.fp8_sdpa_inference.fp8_sdpa_quantization import (
            fp8_sdpa_quantize_func,
            kv_quantize_func,
            q_quantize_func,
        )

        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 8 * (1024**3):
            self.skipTest("Requires at least 8 GiB free CUDA memory")

        # Match the reported layout boundary: stride_b = 32 * 32768 * 128 = 134,217,728,
        # so pid_b = 16 reaches 16 * 134,217,728 = 2^31 (signed int32 overflow).
        x = torch.zeros((17, 32, 32768, 128), device="cuda", dtype=torch.bfloat16)
        x[0, 0, 0, 0] = 112.0
        x[16, 31, -1, -1] = -224.0

        x_fp8, x_descale = q_quantize_func(x)
        self.assertAlmostEqual(x_descale[0, 0].item(), 112.0 / 448.0, places=5)
        self.assertAlmostEqual(x_descale[16, 31].item(), 224.0 / 448.0, places=5)
        self.assertEqual(x_fp8[16, 31, -1, -1].float().item(), -448.0)
        del x, x_fp8, x_descale
        torch.cuda.empty_cache()

        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes >= 14 * (1024**3):
            # Test kv_quantize_func across >2^31 elements (257 * 4 * 16384 * 128 = 2,155,872,256)
            shape_kv = (257, 4, 16384, 128)
            k = torch.zeros(shape_kv, device="cuda", dtype=torch.bfloat16)
            v = torch.zeros(shape_kv, device="cuda", dtype=torch.bfloat16)
            k[256, 3, -1, -1] = 224.0
            v[256, 3, -1, -1] = -112.0
            k_fp8, v_fp8, k_descale, v_descale = kv_quantize_func(k, v)
            self.assertAlmostEqual(k_descale[256, 3].item(), 224.0 / 448.0, places=5)
            self.assertAlmostEqual(v_descale[256, 3].item(), 112.0 / 448.0, places=5)
            self.assertEqual(k_fp8[256, 3, -1, -1].float().item(), 448.0)
            self.assertEqual(v_fp8[256, 3, -1, -1].float().item(), -448.0)
            del k, v, k_fp8, v_fp8, k_descale, v_descale
            torch.cuda.empty_cache()

        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes >= 20 * (1024**3):
            # Test fused qkv_quantize_func via fp8_sdpa_quantize_func across >2^31 elements
            shape_qkv = (257, 4, 16384, 128)
            q = torch.zeros(shape_qkv, device="cuda", dtype=torch.bfloat16)
            k = torch.zeros(shape_qkv, device="cuda", dtype=torch.bfloat16)
            v = torch.zeros(shape_qkv, device="cuda", dtype=torch.bfloat16)
            q[256, 3, -1, 0] = 448.0
            k[256, 3, -1, 1] = -224.0
            v[256, 3, -1, 2] = 112.0
            q_fp8, k_fp8, v_fp8, q_d, k_d, v_d = fp8_sdpa_quantize_func(q, k, v)
            self.assertAlmostEqual(q_d[256, 3].item(), 1.0, places=5)
            self.assertAlmostEqual(k_d[256, 3].item(), 0.5, places=5)
            self.assertAlmostEqual(v_d[256, 3].item(), 0.25, places=5)
            self.assertEqual(q_fp8[256, 3, -1, 0].float().item(), 448.0)
            self.assertEqual(k_fp8[256, 3, -1, 1].float().item(), -448.0)
            self.assertEqual(v_fp8[256, 3, -1, 2].float().item(), 448.0)
            del q, k, v, q_fp8, k_fp8, v_fp8, q_d, k_d, v_d
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run_tests()
