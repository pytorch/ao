# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# Import this module for its side effect: registering the
# torch.ops.quantized_decomposed.* ops. Their Python home is moving from
# torch.ao.quantization.fx._decomposed to torch._quantized_decomposed
# (pytorch/pytorch#208928).
try:
    import torch._quantized_decomposed  # noqa: F401
except ImportError:
    import torch.ao.quantization.fx._decomposed  # noqa: F401
