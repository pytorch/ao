# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
import torch

from torchao.optim.cpu_offload import CPUOffloadOptimizer


def test_lr_updates_reach_on_device_groups_after_load_state_dict():
    param = torch.nn.Parameter(torch.zeros(2))
    d_opt = torch.optim.AdamW([param], lr=0.1)
    stale_groups = d_opt.param_groups

    optimizer = CPUOffloadOptimizer.__new__(CPUOffloadOptimizer)
    optimizer.d_opt = d_opt
    optimizer.optim_dict = {}
    optimizer.d_param_groups = stale_groups

    d_opt.load_state_dict(d_opt.state_dict())
    assert d_opt.param_groups is not stale_groups

    optimizer.param_groups[0]["lr"] = 0.5

    assert d_opt.param_groups[0]["lr"] == 0.5
