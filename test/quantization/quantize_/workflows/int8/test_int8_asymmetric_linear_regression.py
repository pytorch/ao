"""Regression test for Int8Tensor weight-only F.linear with asymmetric zero_point and multi-row blocks."""

import pytest
import torch
import torch.nn.functional as F

from torchao.quantization.granularity import PerBlock, PerRow, PerTensor
from torchao.quantization.quant_primitives import MappingType
from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor


@pytest.mark.parametrize("gran", [PerRow(), PerTensor(), PerBlock((4, 32))])
def test_int8_tensor_asymmetric_weight_only_linear_matches_dequantize(gran):
    """Weight-only F.linear on asymmetric Int8Tensor must subtract zero_point and support PerBlock."""
    torch.manual_seed(0)
    x = torch.randn(4, 32, dtype=torch.float32)
    w = torch.rand(16, 32, dtype=torch.float32) + 2.0
    w_q = Int8Tensor.from_hp(w, granularity=gran, mapping_type=MappingType.ASYMMETRIC)
    out = F.linear(x, w_q)
    ref = F.linear(x, w_q.dequantize())
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
