# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchao.prototype.quantization.gguf import (
    GGUFQuantizedTensor,
    GGUFWeightOnlyConfig,
)
from torchao.quantization import quantize_
from torchao.quantization.quant_primitives import _choose_qparams_gguf
from torchao.quantization.utils import compute_error


class TestGGUFQuantization(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.input = torch.randn(2, 256, dtype=torch.float32)
        self.n_blocks_per_superblock = 8
        self.block_size = (1, 32)
        self.dtype = torch.uint4

    def test_choose_qparams_gguf(self):
        (
            super_block_scale_scale,
            super_block_min_scale,
            quantized_block_scale,
            quantized_block_min,
        ) = _choose_qparams_gguf(self.input, self.block_size, self.dtype)

        assert super_block_scale_scale.shape, (2, 8)
        assert super_block_min_scale.shape, (2, 8)
        assert quantized_block_scale.shape, (2, 32)

    def test_gguf_quantized_tensor_from_float(self):
        gqt = GGUFQuantizedTensor.from_float(
            self.input,
            self.n_blocks_per_superblock,
            self.dtype,
        )

        dequant = gqt.dequantize()

        # 4-bit quantization is lossy: Q4_K on randn data gives ~22 dB SQNR
        sqnr = compute_error(dequant, self.input)
        self.assertGreater(sqnr, 18)
        self.assertLess(sqnr, 30)

    def test_gguf_quantized_values_in_range(self):
        gqt = GGUFQuantizedTensor.from_float(
            self.input,
            self.n_blocks_per_superblock,
            self.dtype,
        )

        # 4-bit codes are integers in [0, 15]
        int_data = gqt.int_data.float()
        self.assertTrue(torch.equal(int_data, int_data.round()))
        self.assertGreaterEqual(int_data.min().item(), 0)
        self.assertLessEqual(int_data.max().item(), 15)

        # 6-bit block scales and mins are integers in [0, 63]
        for qparam in (gqt.quantized_block_scale, gqt.quantized_block_min):
            qparam = qparam.float()
            self.assertTrue(torch.equal(qparam, qparam.round()))
            self.assertGreaterEqual(qparam.min().item(), 0)
            self.assertLessEqual(qparam.max().item(), 63)

    def test_gguf_block_min_offset(self):
        (
            _,
            super_block_min_scale,
            _,
            quantized_block_min,
        ) = _choose_qparams_gguf(self.input, self.block_size, self.dtype)

        # Q4_K stores m = -min(block_min, 0) as a non-negative offset
        block_min = super_block_min_scale.view(2, 1) * quantized_block_min.view(2, 8)
        true_min = self.input.view(2, 8, 32).amin(dim=-1).clamp(max=0)
        max_step = super_block_min_scale.view(2, 1).expand(2, 8)
        self.assertTrue(torch.all((block_min + true_min).abs() <= max_step))

    def test_quantize_api(self):
        m = torch.nn.Sequential(torch.nn.Linear(256, 64))
        quantize_(m, GGUFWeightOnlyConfig())
        assert type(m[0].weight) == GGUFQuantizedTensor


if __name__ == "__main__":
    unittest.main()
