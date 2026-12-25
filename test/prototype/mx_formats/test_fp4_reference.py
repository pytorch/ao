# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchao.prototype.mx_formats.kernels import pack_uint4, unpack_uint4
from torchao.prototype.mx_formats.mx_tensor import MXTensor
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def test_uint4_all_byte_encodings(device):
    # Enumerate every pair independently of the packing implementation.
    codes = torch.arange(16, dtype=torch.uint8, device=device)
    low = codes.repeat(16)
    high = codes.repeat_interleave(16)
    pairs = torch.stack((low, high), dim=1).reshape(16, 32)
    packed = torch.arange(256, device=device).to(torch.uint8).reshape(16, 16)

    torch.testing.assert_close(pack_uint4(pairs), packed)
    torch.testing.assert_close(unpack_uint4(packed), pairs)


@pytest.mark.parametrize("block_size", [32, 16], ids=["mxfp4", "nvfp4"])
@pytest.mark.parametrize("swizzled", [False, True])
def test_fp4_reference_block_scales(device, block_size, swizzled):
    # E2M1 codes 0 through 15, including both signed zeros.
    positive = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    block = torch.cat((positive, -positive)).repeat(block_size // 16)
    # Each block has amax = 6 * scale, exactly representable in both formats.
    scales = torch.tensor([[0.5, 2.0], [4.0, 1.0]], device=device)
    x = (scales.unsqueeze(-1) * block).flatten(1)

    if block_size == 32:
        quantized = MXTensor.to_mx(
            x,
            torch.float4_e2m1fn_x2,
            block_size=block_size,
            is_swizzled_scales=swizzled,
        )
    else:
        quantized = NVFP4Tensor.to_nvfp4(
            x, block_size=block_size, is_swizzled_scales=swizzled
        )

    # The first value in each pair occupies the low nibble.
    expected = torch.tensor(
        [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE],
        dtype=torch.uint8,
        device=device,
    ).repeat(2, x.shape[1] // 16)
    torch.testing.assert_close(quantized.qdata.view(torch.uint8), expected)
    if not swizzled:
        torch.testing.assert_close(quantized.scale.float().reshape_as(scales), scales)
    torch.testing.assert_close(quantized.dequantize(torch.float32), x, rtol=0, atol=0)
