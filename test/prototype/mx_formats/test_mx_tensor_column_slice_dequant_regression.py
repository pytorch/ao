"""Regression test for MXTensor non-contiguous row-major column slices."""

import pytest
import torch

from torchao.prototype.mx_formats.mx_tensor import MXTensor


@pytest.mark.parametrize("elem_dtype", [torch.float8_e4m3fn, torch.float4_e2m1fn_x2])
def test_mx_tensor_column_slice_shape_and_dequantize(elem_dtype):
    """Non-contiguous row-major column slices must not be misclassified as transposed."""
    torch.manual_seed(0)
    x = torch.randn(16, 128, dtype=torch.bfloat16)
    mx = MXTensor.to_mx(x, elem_dtype, block_size=32)
    ref = mx.dequantize()

    mx_col = mx[:, :64]
    assert mx_col.shape == (16, 64)
    assert torch.equal(mx_col.dequantize(), ref[:, :64])
    assert torch.equal(mx_col.t().dequantize(), ref[:, :64].t())
