# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
import pytest
import torch

from torchao.optim import AdamW4bit
from torchao.utils import get_available_devices


@pytest.mark.parametrize("device", get_available_devices())
def test_cautious_2d_only(device):
    # A first step builds positive momentum. On the second step only one
    # coordinate in four agrees with it, except for the fully masked tensor.
    weight = torch.ones(64, 64, device=device)
    bias = torch.ones(64, device=device)
    higher_rank = torch.ones(2, 4, 8, device=device)
    masked = weight.clone()
    flags = ("is_embedding", "is_router", "is_gate", "cautious_exempt")
    exempt = [weight.clone() for _ in flags]
    groups = [{"params": [weight, bias, higher_rank, masked]}]
    groups.extend({"params": [p], flag: True} for p, flag in zip(exempt, flags))
    opt = AdamW4bit(groups, lr=0.01, weight_decay=0.1, cautious_2d_only=True)
    params = [weight, bias, higher_rank, masked, *exempt]
    refs = [p.clone() for p in params]
    standard = AdamW4bit(refs, lr=0.01, weight_decay=0.1)
    assert opt.defaults == standard.defaults

    for p in params + refs:
        p.grad = torch.ones_like(p)
    opt.step()
    standard.step()
    for p, ref in zip(params, refs):
        assert torch.equal(p, ref)
        p.grad.fill_(-0.25)
        if p is not masked:
            p.grad.view(-1)[::4] = 0.25
        ref.grad.copy_(p.grad)
    before = [p.clone() for p in params]
    opt.step()
    standard.step()

    for p, ref, old in zip(params, refs, before):
        if p is bias or any(p is other for other in exempt):
            assert torch.equal(p, ref)
        else:
            decayed = old * (1 - 0.01 * 0.1)
            expected = decayed + (ref - decayed) * (p.grad > 0) * 4
            torch.testing.assert_close(p, expected, atol=1e-6, rtol=0)
