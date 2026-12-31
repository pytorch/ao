# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
import pytest
import torch
from torch.distributed.tensor import Shard

from torchao.optim import AdamW4bit
from torchao.optim.subclass_4bit import (
    OptimState4bit,
    _quantize_dyn4_sqrt,
    get_qmap_dyn4,
)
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


@pytest.mark.parametrize("device", get_available_devices())
def test_default_off(device):
    p = torch.ones(64, 128, device=device)
    q = p.clone()
    default = AdamW4bit([p])
    explicit = AdamW4bit([q], cautious_2d_only=False, second_moment_sr="default")
    for sign in (1, -1, 1):
        p.grad = q.grad = (
            torch.linspace(-1, 1, p.numel(), device=device).view_as(p) * sign
        )
        default.step()
        explicit.step()
        assert torch.equal(p, q)
        for name in ("exp_avg", "exp_avg_sq"):
            a, b = default.state[p][name], explicit.state[q][name]
            for attr in ("codes", "scale", "qmap"):
                assert torch.equal(getattr(a, attr), getattr(b, attr))
    assert torch.equal(
        default.state[p]["exp_avg_sq"].qmap, torch.arange(1, 17, device=device) / 16
    )


def test_invalid_second_moment_sr():
    with pytest.raises(ValueError, match="second_moment_sr"):
        AdamW4bit([torch.ones(1)], second_moment_sr="sqrt")
    with pytest.raises(ValueError, match="second_moment_sr"):
        OptimState4bit.zeros(128, signed=False, second_moment_sr="sqrt")
    with pytest.raises(ValueError, match="unsigned"):
        OptimState4bit.zeros(128, signed=True, second_moment_sr="dyn4_sqrt")


@pytest.mark.parametrize("device", get_available_devices())
def test_dyn4_sqrt_endpoints(device):
    state = OptimState4bit.zeros(
        (32, 128), signed=False, device=device, second_moment_sr="dyn4_sqrt"
    )
    scale = torch.logspace(-6, 3, 32, device=device)[:, None]
    values = state.qmap.repeat(8) * scale
    expected = (
        torch.arange(16, device=device, dtype=torch.uint8).repeat(8).expand_as(values)
    )
    # Includes the saturated maximum where the interval collapses.
    for quantize in (
        _quantize_dyn4_sqrt,
        torch.compile(_quantize_dyn4_sqrt, fullgraph=True),
    ):
        actual = quantize(values, state.qmap, scale, torch.zeros_like(values))
        assert torch.equal(actual, expected)
    state.copy_(values)
    result = state.dequantize()
    assert torch.isfinite(result).all()
    assert torch.equal(result, values)
    state.copy_(torch.zeros_like(values))
    assert not state.codes.any()
    assert not state.dequantize().any()


@pytest.mark.parametrize("device", get_available_devices())
def test_dyn4_sqrt_unbiased(device):
    qmap = torch.tensor(get_qmap_dyn4(), device=device)
    left, right = qmap[:-1].sqrt(), qmap[1:].sqrt()
    target = torch.lerp(left, right, torch.linspace(0.1, 0.9, 15, device=device))
    draws = torch.rand(
        32768,
        15,
        device=device,
        generator=torch.Generator(device=device).manual_seed(5261),
    )
    values = target.square().expand_as(draws)
    codes = _quantize_dyn4_sqrt(values, qmap, torch.ones((), device=device), draws)
    lo = torch.arange(15, device=device)
    assert ((codes == lo) | (codes == lo + 1)).all()
    # Compare in units of each sqrt interval. The largest standard error
    # of the sample mean is 0.5 / sqrt(32768) < 0.003 intervals.
    mean = qmap[codes.long()].sqrt().mean(0)
    assert ((mean - target).abs() < 0.02 * (right - left)).all()


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("amsgrad", [False, True])
def test_dyn4_optimizer_writeback(device, amsgrad):
    p = torch.ones(64, 128, device=device)
    opt = AdamW4bit(
        [p], second_moment_sr="dyn4_sqrt", cautious_2d_only=True, amsgrad=amsgrad
    )
    p.grad = torch.full_like(p, 0.5)
    p.grad[:, 0] = 1
    opt.step()
    state = opt.state[p]
    assert state["exp_avg"].signed
    assert state["exp_avg"].second_moment_sr == "default"
    v = state["exp_avg_sq"]
    if amsgrad:
        assert state["max_exp_avg_sq"].second_moment_sr == "dyn4_sqrt"
    assert v.second_moment_sr == "dyn4_sqrt"
    assert torch.equal(v.qmap, torch.tensor(get_qmap_dyn4(), device=device))
    # With a normalized second moment of 0.25 both neighboring levels occur.
    assert set((v.codes & 15).unique().tolist()) == {7, 8}
    assert v.detach().view(-1).to(torch.bfloat16).second_moment_sr == "dyn4_sqrt"
    opt.step()
    assert torch.isfinite(p).all()


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("mode", ["default", "dyn4_sqrt"])
def test_block_aligned_shard_zero(device, mode):
    # Rows are 1.5 blocks wide. Only even row boundaries are aligned.
    state = OptimState4bit.zeros(
        (16, 192),
        signed=False,
        block_size=128,
        device=device,
        dtype=torch.bfloat16,
        second_moment_sr=mode,
    )
    state.copy_(torch.rand(state.shape, device=device))
    shards, _ = Shard(0)._split_tensor(state, 2)
    for attr in ("codes", "scale"):
        assert torch.equal(
            torch.cat([getattr(s, attr) for s in shards]), getattr(state, attr)
        )
    for shard in shards:
        assert shard.dtype == state.dtype
        assert shard.block_size == 128
        assert shard.second_moment_sr == mode
        assert torch.equal(shard.qmap, state.qmap)
    assert torch.equal(torch.cat([s.dequantize() for s in shards]), state.dequantize())
    assert torch.equal(state[-8:].codes, shards[1].codes)
    with pytest.raises(ValueError, match="block boundary"):
        state[1:3]
    with pytest.raises(ValueError, match="step=1"):
        state[::2]


@pytest.mark.parametrize("device", get_available_devices())
def test_nonleading_shard_requantizes(device):
    state = OptimState4bit.zeros((16, 192), signed=False, device=device)
    state.copy_(torch.rand(state.shape, device=device))
    original = state.dequantize()
    shards, _ = Shard(1)._split_tensor(state, 2)
    for shard, values in zip(shards, original.chunk(2, dim=1)):
        expected = OptimState4bit.zeros(values.shape, signed=False, device=device)
        expected.copy_(values.contiguous())
        assert torch.equal(shard.codes, expected.codes)
        assert torch.equal(shard.scale, expected.scale)
        # The unsigned linear map floors at 1/16 of the new block maximum.
        assert (shard.dequantize() - values).abs().max() <= values.max() / 16 + 1e-7

    # Repacking an incomplete final block must not expose padding.
    partial = state[:, 1:8]
    assert partial.block_size == 128
    assert partial.shape == (16, 7)
    assert torch.equal(partial[:].codes, partial.codes)
    torch.testing.assert_close(
        partial.dequantize(), original[:, 1:8], atol=1 / 16, rtol=0
    )
    assert torch.equal(original, state.dequantize())


@pytest.mark.parametrize("device", get_available_devices())
def test_dyn4_column_slice(device):
    state = OptimState4bit.zeros(
        (8, 128), signed=False, device=device, second_moment_sr="dyn4_sqrt"
    )
    state.copy_(torch.rand(state.shape, device=device))
    values = state.dequantize()[:, 9:73]
    shard = state[:, 9:73]
    assert shard.second_moment_sr == "dyn4_sqrt"
    # Any draw must stay within the two adjacent levels of the new block.
    scale = values.reshape(-1, 128).amax(1, keepdim=True)
    levels = state.qmap * scale
    indices = torch.searchsorted(levels, values.reshape(-1, 128).contiguous())
    lower = levels.gather(1, (indices - 1).clamp_min(0))
    upper = levels.gather(1, indices)
    result = shard.dequantize().view_as(lower)
    assert ((result == lower) | (result == upper)).all()
