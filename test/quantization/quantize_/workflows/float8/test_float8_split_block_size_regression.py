# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

"""Regression test for Float8Tensor aten.split.Tensor block_size handling."""

import torch

from torchao.quantization.granularity import PerRow
from torchao.quantization.quantize_.workflows.float8.float8_tensor import Float8Tensor


def test_float8_tensor_split_preserves_original_and_sets_chunk_block_sizes():
    """torch.split on Float8Tensor must not mutate original block_size and must set each chunk's block_size."""
    torch.manual_seed(0)
    fp8 = Float8Tensor.from_hp(
        torch.randn(16, 64, dtype=torch.bfloat16), granularity=PerRow()
    )

    chunks = torch.split(fp8, 32, dim=-1)
    assert list(fp8.block_size) == [1, 64]
    assert [list(c.block_size) for c in chunks] == [[1, 32], [1, 32]]

    uneven = torch.split(fp8, 48, dim=-1)
    assert list(fp8.block_size) == [1, 64]
    assert [list(c.block_size) for c in uneven] == [[1, 48], [1, 16]]

    t_chunks = torch.split(fp8.t(), 32, dim=0)
    assert [list(c.block_size) for c in t_chunks] == [[32, 1], [32, 1]]
    assert torch.equal(t_chunks[0].dequantize(), fp8.t().dequantize()[:32])
