# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# Import this module for its side effect: making sure the
# torch.ops.quantized_decomposed.* ops are registered. Do not depend on the
# Python module that defines them, it is moving out of torch.ao.
try:
    import torch.ao.quantization.fx._decomposed  # noqa: F401  registers quantized_decomposed ops on older torch
except ImportError:
    pass  # newer torch registers them itself
