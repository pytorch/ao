# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.
import copy
import itertools
import threading
import unittest
from typing import Any, List, Optional

import pytest
import torch
import torch._dynamo.testing
import torch.distributed as dist
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.distributed._composable.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    fully_shard,
)
from torch.distributed._tensor import DTensor, init_device_mesh
from torch.distributed.device_mesh import DeviceMesh
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_fsdp import (
    MLP,
    FSDPTest,
    FSDPTestMultiThread,
    patch_all_gather,
)
from torch.testing._internal.common_utils import run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    ModelArgs,
    Transformer,
    TransformerBlock,
)
from torch.utils._python_dispatch import TorchDispatchMode

from torchao.float8.config import (
    CastConfig,
    Float8LinearConfig,
    ScalingType,
    e4m3_dtype,
)
from torchao.float8.float8_linear import Float8Linear
from torchao.float8.float8_linear_utils import convert_to_float8_training
from torchao.float8.float8_scaling_utils import hp_tensor_to_float8_dynamic
from torchao.float8.float8_training_tensor import GemmInputRole
from torchao.float8.fsdp_utils import (
    WeightWithDynamicFloat8CastTensor,
    precompute_float8_dynamic_scale_for_fsdp,
)
from torchao.testing.training.fsdp2_utils import (
    check_parity_bf16_mp,
    check_parity_no_mp,
)
from torchao.utils import is_MI300, is_MI350, is_sm_at_least_89

if not (is_sm_at_least_89() or is_MI300() or is_MI350()):
    pytest.skip(
        "Requires FP8-capable GPU (CUDA SM89+, MI300, or MI350)",
        allow_module_level=True,
    )


class TestFloat8Common:
    def broadcast_module(self, module: nn.Module) -> None:
        # Broadcast for multi-threaded process group tests since seed is per
        # process, not per thread
        for param in module.parameters():
            dist.broadcast(param, src=0)

    def init_single_module(self) -> nn.Module:
        torch.manual_seed(42)
        module = nn.Linear(16, 16, device="cuda")
        self.broadcast_module(module)
        return module

    def init_multi_module(self) -> nn.Module:
        torch.manual_seed(42)
        module = nn.Sequential(*[MLP(16, device="cuda") for _ in range(3)])
        self.broadcast_module(module)
        return module

    def init_transformer(
        self,
        weight_tying: bool,
        dtype: Optional[torch.dtype] = None,
        requires_grad: bool = True,
    ) -> nn.Module:
        torch.manual_seed(42)
        args = ModelArgs(
            n_layers=3,
            dim=768,
            n_heads=12,
            dropout_p=0.0,
            weight_tying=weight_tying,
            vocab_size=32,
        )
        module = Transformer(args).cuda()
        if dtype is not None:
            module = module.to(dtype=dtype)

        # if requires_grad=False, just set requires_grad to False
        # in the first layer to ensure we still train some params.
        if requires_grad is False:
            for param in module.layers[0].parameters():
                param.requires_grad = requires_grad

        self.broadcast_module(module)
        return module

    def get_local_inp(self, dtype: torch.dtype = torch.float32):
        torch.manual_seed(42)
        global_inp = torch.randn((16 * self.world_size, 16), device="cuda", dtype=dtype)
        dist.broadcast(global_inp, src=0)
        return global_inp.view(self.world_size, -1)[self.rank].view(16, 16)


class TestFloat8MultiProcess(FSDPTest, TestFloat8Common):
    @property
    def world_size(self) -> int:
        return min(torch.cuda.device_count(), 2)

    @skip_if_lt_x_gpu(2)
    def test_transformer_parity(self):
        self.run_subtests(
            {
                "enable_fsdp_float8_all_gather": [False, True],
                "precompute": [False, True],
                "scaling_type_weight": [
                    ScalingType.DYNAMIC,
                ],
                "compile_transformer_block": [False, True],
                "dtype": [torch.float32, torch.bfloat16],
                "requires_grad": [True, False],
            },
            self._test_transformer_parity,
        )

    def _test_transformer_parity(
        self,
        enable_fsdp_float8_all_gather: bool,
        precompute: bool,
        scaling_type_weight: ScalingType,
        compile_transformer_block: bool,
        requires_grad: bool,
        dtype: Optional[torch.dtype] = None,
    ):
        if not enable_fsdp_float8_all_gather and precompute:
            return

        # NOTE: Weight-tying does not compose with fp8 all-gather because the
        # embedding weight and output linear weight are tied but only the
        # latter uses fp8 compute. With fp8 all-gather, FSDP would pre-cast to
        # fp8 for that tied weight, incorrectly using fp8 for the embedding.
        weight_tying = not enable_fsdp_float8_all_gather
        module = self.init_transformer(
            weight_tying=weight_tying, dtype=dtype, requires_grad=requires_grad
        )

        ref_module = copy.deepcopy(module)
        float8_linear_config1 = Float8LinearConfig(
            cast_config_weight=CastConfig(scaling_type=scaling_type_weight),
        )
        convert_to_float8_training(
            ref_module,
            config=float8_linear_config1,
        )
        if compile_transformer_block:
            for layer_id, transformer_block in ref_module.layers.named_children():
                transformer_block = torch.compile(transformer_block, dynamic=False)
                ref_module.layers.register_module(layer_id, transformer_block)
        float8_linear_config2 = Float8LinearConfig(
            enable_fsdp_float8_all_gather=enable_fsdp_float8_all_gather,
            cast_config_weight=CastConfig(scaling_type=scaling_type_weight),
        )
        convert_to_float8_training(
            module,
            config=float8_linear_config2,
        )
        for layer_id, transformer_block in module.layers.named_children():
            if compile_transformer_block:
                transformer_block = torch.compile(transformer_block, dynamic=False)
            fully_shard(transformer_block)
            module.layers.register_module(layer_id, transformer_block)
        fully_shard(module)
        ref_optim = torch.optim.Adam(ref_module.parameters(), lr=1e-2)
        optim = torch.optim.Adam(module.parameters(), lr=1e-2, foreach=True)
        local_inp = torch.randint(
            0, ref_module.tok_embeddings.weight.size(0), (16, 16), device="cuda"
        )
        check_parity_no_mp(
            self,
            ref_module,
            ref_optim,
            module,
            optim,
            local_inp,
            config=float8_linear_config2,
            precompute=precompute,
            compile_transformer_block=compile_transformer_block,
        )

    @skip_if_lt_x_gpu(2)
    def test_transformer_memory(self):
        """Tests peak active memory in the forward and backward passes."""
        for enable_fsdp_float8_all_gather in [False, True]:
            self._test_transformer_memory(enable_fsdp_float8_all_gather)

    def _test_transformer_memory(self, enable_fsdp_float8_all_gather: bool):
        torch.manual_seed(42)
        # Pre-run a linear forward (gemm and bias) and backward (gemm) to
        # allocate the cuBLAS workspaces before measuring the memory usage
        # since the workspace size can differ between hardwares
        lin = torch.nn.Linear(768, 768, device="cuda")
        inp = torch.randn(1, 768, device="cuda")
        lin(inp).sum().backward()
        torch.cuda.empty_cache()
        base_mem_mb = self._get_peak_active_memory_mb()

        vocab_size = 32
        model_args = ModelArgs(
            vocab_size=vocab_size,
            n_layers=3,
            dim=768,
            n_heads=12,
            weight_tying=False,
        )
        model = Transformer(model_args)
        # Emulate the fp8 matmul to bypass the scaled matmul op's divisibility
        # requirement to use a smaller activation size
        float8_linear_config = Float8LinearConfig(
            enable_fsdp_float8_all_gather=enable_fsdp_float8_all_gather,
            emulate=True,
        )
        convert_to_float8_training(model, config=float8_linear_config)
        model_unsharded_numel = sum(p.numel() for p in model.parameters())
        model_sharded_numel = (model_unsharded_numel + 1) // 2
        block_lin_weight_numel = 0
        block_other_numel = 0
        for module in model.layers[0].modules():
            for param in module.parameters(recurse=False):
                if isinstance(module, nn.Linear):
                    block_lin_weight_numel += param.numel()
                else:
                    block_other_numel += param.numel()
        non_block_numel = round(
            sum(p.numel() for p in model.tok_embeddings.parameters())
            + sum(p.numel() for p in model.pos_embeddings.parameters())
            + sum(p.numel() for p in model.norm.parameters())
            + sum(p.numel() for p in model.output.parameters())
        )
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                fully_shard(module)
        fully_shard(model)

        # Init: Each module is moved to GPU before sharding parameters
        peak_mem_mb = self._get_peak_active_memory_mb()
        curr_mem_mb = self._get_curr_active_memory_mb()
        init_mem_mb = (
            (model_sharded_numel + block_lin_weight_numel + block_other_numel) * 4 / 1e6
        )
        # Allow for some buffer for the peak memory since original parameters
        # are not freed until a `fully_shard` call returns
        buffer_mb = 4
        self.assertLessEqual(peak_mem_mb - base_mem_mb, init_mem_mb + buffer_mb)
        self.assertLessEqual(curr_mem_mb - base_mem_mb, init_mem_mb)

        # Use a small input to minimize activation memory usage
        inp = torch.randint(0, vocab_size, (1, 4), device="cuda")

        # Forward:
        loss = model(inp)
        mem_mb = self._get_peak_active_memory_mb()
        # Allow for some buffer for fragmentation/activations (where this
        # number is kept much smaller than the actual memory usage, which is on
        # the order of 100-200+ MB)
        buffer_mb = 16
        if enable_fsdp_float8_all_gather:
            # Non-block parameters (fp32), 3x block non-linear-weight
            # parameters (fp32) and block linear-weight parameters (fp8)
            # (current all-gather, copy-out, and next all-gather), and other
            expected_mem_mb = (
                (non_block_numel * 4)
                + 3 * (block_lin_weight_numel + block_other_numel * 4)
            ) / 1e6 + buffer_mb
        else:
            # Non-block parameters (fp32), 3x block parameters (fp32)
            # (current all-gather, copy-out, and next all-gather), Nx block
            # linear-weight parameters (fp8) for N blocks (saved by autograd),
            # and other
            expected_mem_mb = (
                (non_block_numel + 3 * (block_lin_weight_numel + block_other_numel)) * 4
                + model_args.n_layers * block_lin_weight_numel
            ) / 1e6 + buffer_mb
        # Sharded parameters
        expected_mem_mb += model_sharded_numel * 4 / 1e6
        self.assertLessEqual(mem_mb, expected_mem_mb + base_mem_mb)

        # Backward:
        loss.sum().backward()
        mem_mb = self._get_peak_active_memory_mb()
        if enable_fsdp_float8_all_gather:
            # Non-block parameters (fp32), 2x block non-linear weight
            # parameters (fp32) and block linear-weight parameters (fp8)
            # (current copy-out and next all-gather), 1x block gradients (fp32)
            expected_mem_mb = (
                (non_block_numel * 4)
                + 2 * (block_lin_weight_numel + block_other_numel * 4)
                + 1 * (block_lin_weight_numel + block_other_numel) * 4
            ) / 1e6 + buffer_mb
        else:
            # Non-block parameters (fp32), 3x block parameters (fp32) (current
            # copy-out, next all-gather, current gradients)
            expected_mem_mb = (
                non_block_numel + 3 * (block_lin_weight_numel + block_other_numel) * 4
            ) * 4 / 1e6 + buffer_mb
        # 2x sharded parameters/gradients
        expected_mem_mb += 2 * model_sharded_numel * 4 / 1e6
        self.assertLessEqual(mem_mb, expected_mem_mb + base_mem_mb)

    def _get_peak_active_memory_mb(self) -> int:
        mem_stats = torch.cuda.memory_stats()
        return round(mem_stats["active_bytes.all.peak"] / 1e6)

    def _get_curr_active_memory_mb(self) -> int:
        mem_stats = torch.cuda.memory_stats()
        return round(mem_stats["active_bytes.all.current"] / 1e6)

    @skip_if_lt_x_gpu(2)
    def test_cpu_offload_preserves_precomputed_scale_and_fake_tensor(self):
        """
        Tests that CPUOffloadPolicy preserves `_precomputed_scale` across
        `.to(self.device, non_blocking=True)` in `FSDPParam.all_gather_inputs`
        (avoiding fallback per-layer `all_reduce`s) and that live sharded FSDP2
        `DTensor` params with `_precomputed_scale` roundtrip cleanly through
        `FakeTensorMode` and `__tensor_flatten__` / `__tensor_unflatten__`.
        """
        all_reduce_ops = {
            torch.ops._c10d_functional.all_reduce.default,
            torch.ops._c10d_functional.all_reduce_.default,
            torch.ops.c10d.allreduce_.default,
        }

        class _CountOpsMode(TorchDispatchMode):
            def __init__(self, target_ops):
                self.target_ops = target_ops
                self.count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in self.target_ops:
                    self.count += 1
                return func(*args, **(kwargs or {}))

        hybrid_pg = dist.new_group(backend="cpu:gloo,cuda:nccl")
        mesh = DeviceMesh.from_group(hybrid_pg, "cuda")
        config = Float8LinearConfig(enable_fsdp_float8_all_gather=True)

        base_module = self.init_multi_module().to(torch.bfloat16)
        ref_module = copy.deepcopy(base_module)
        offload_module = copy.deepcopy(base_module)

        convert_to_float8_training(ref_module, config=config)
        for mlp in ref_module:
            fully_shard(mlp, mesh=mesh)
        fully_shard(ref_module, mesh=mesh)
        precompute_float8_dynamic_scale_for_fsdp(ref_module)

        convert_to_float8_training(offload_module, config=config)
        for mlp in offload_module:
            fully_shard(mlp, mesh=mesh, offload_policy=CPUOffloadPolicy())
        fully_shard(offload_module, mesh=mesh, offload_policy=CPUOffloadPolicy())
        precompute_float8_dynamic_scale_for_fsdp(offload_module)

        local_inp = self.get_local_inp(dtype=torch.bfloat16)

        with _CountOpsMode(all_reduce_ops) as ref_counter:
            ref_out = ref_module(local_inp)
        self.assertEqual(ref_counter.count, 0)

        with _CountOpsMode(all_reduce_ops) as offload_counter:
            offload_out = offload_module(local_inp)
        self.assertEqual(
            offload_counter.count,
            0,
            "CPUOffloadPolicy dropped _precomputed_scale during H2D copy and fell back to per-layer all_reduce",
        )
        self.assertEqual(offload_out, ref_out)

        # Verify FakeTensorMode + flatten/unflatten + zero _local_scalar_dense on live FSDP2 params
        local_scalar_ops = {torch.ops.aten._local_scalar_dense.default}
        for model in (ref_module, offload_module):
            checked = 0
            for m in model.modules():
                if not isinstance(m, Float8Linear):
                    continue
                self.assertIsInstance(m.weight, DTensor)
                local_w = m.weight._local_tensor
                self.assertIsInstance(local_w, WeightWithDynamicFloat8CastTensor)
                self.assertIsNotNone(local_w._precomputed_scale)
                self.assertEqual(local_w._precomputed_scale.dtype, torch.float32)

                with _CountOpsMode(local_scalar_ops) as scalar_counter:
                    inner_names, ctx = local_w.__tensor_flatten__()
                self.assertEqual(scalar_counter.count, 0)
                self.assertEqual(inner_names, ["_tensor", "_precomputed_scale"])
                rebuilt = WeightWithDynamicFloat8CastTensor.__tensor_unflatten__(
                    {name: getattr(local_w, name) for name in inner_names},
                    ctx,
                    local_w.size(),
                    local_w.stride(),
                )
                self.assertIsNotNone(rebuilt._precomputed_scale)
                self.assertEqual(rebuilt._precomputed_scale, local_w._precomputed_scale)

                with FakeTensorMode() as fake_mode:
                    fake_dtensor = fake_mode.from_tensor(m.weight)
                    self.assertIsInstance(fake_dtensor, DTensor)
                    fake_local = fake_dtensor._local_tensor
                    self.assertIsInstance(fake_local, WeightWithDynamicFloat8CastTensor)
                    self.assertIsNotNone(fake_local._precomputed_scale)
                    f_names, f_ctx = fake_local.__tensor_flatten__()
                    self.assertEqual(f_names, ["_tensor", "_precomputed_scale"])
                    f_rebuilt = WeightWithDynamicFloat8CastTensor.__tensor_unflatten__(
                        {name: getattr(fake_local, name) for name in f_names},
                        f_ctx,
                        fake_local.size(),
                        fake_local.stride(),
                    )
                    self.assertIsNotNone(f_rebuilt._precomputed_scale)
                checked += 1
            self.assertGreater(checked, 0)


class Test2DParallelMultiThread(FSDPTestMultiThread, TestFloat8Common):
    @property
    def world_size(self) -> int:
        return 4

    def test_amax_allreduce_device_mesh(self):
        dp_size = 2
        pp_size = self.world_size // dp_size
        global_mesh = init_device_mesh(
            "cuda", (pp_size, dp_size), mesh_dim_names=("pp", "dp")
        )
        dp_mesh = global_mesh["dp"]

        if self.rank in [0, 1]:
            # rank 0 and 1 are the 1st stage in the pipeline
            # rank 2 and 4 are doing nothing but waiting for the 1st stage
            torch.manual_seed(42 + self.rank)
            hp_tensor = torch.randn(768, 32, device="cuda")
            hp_tensor_to_float8_dynamic(
                hp_tensor,
                e4m3_dtype,
                Float8LinearConfig(
                    cast_config_weight=CastConfig(scaling_type=ScalingType.DYNAMIC),
                ),
                gemm_input_role=GemmInputRole.WEIGHT,
                reduce_amax=True,
                device_mesh=dp_mesh,
            )


class TestFloat8MultiThread(FSDPTestMultiThread, TestFloat8Common):
    @property
    def world_size(self) -> int:
        return 2

    @unittest.skipIf(not TEST_CUDA, "no cuda")
    def test_weight_subclass_dynamic(self):
        tensor_cls = WeightWithDynamicFloat8CastTensor
        # Check for a single FSDP paramter group
        module_fp32 = self.init_single_module()
        float8_linear_config = Float8LinearConfig(
            enable_fsdp_float8_all_gather=True,
            emulate=True,
        )
        module = convert_to_float8_training(
            module_fp32,
            config=float8_linear_config,
        )
        self.assertIsInstance(module.weight, tensor_cls)
        fully_shard(module)
        for param_name, param in module.named_parameters():
            self.assertIsInstance(param, DTensor)
            if "weight" in param_name:
                self.assertIsInstance(param.to_local(), tensor_cls)

        # Check for multiple FSDP paramter groups
        module = self.init_multi_module()
        module = convert_to_float8_training(
            module,
            config=float8_linear_config,
        )
        for param_name, param in module.named_parameters():
            if "weight" in param_name:
                self.assertIsInstance(param, tensor_cls)
        for mlp in module:
            fully_shard(mlp)
        fully_shard(module)
        for param_name, param in module.named_parameters():
            self.assertIsInstance(param, DTensor)
            if "weight" in param_name:
                self.assertIsInstance(param.to_local(), tensor_cls)

    @unittest.skipIf(not TEST_CUDA, "no cuda")
    def test_fp8_fp32_all_gather_dynamic_comm_size(self):
        """
        Tests that fp8 all-gather with dynamic scaling communicates the
        expected number of bytes.
        """
        orig_all_gather = dist.all_gather_into_tensor
        all_gather_sizes: List[int] = []
        lock = threading.Lock()

        def all_gather(*args: Any, **kwargs: Any):
            nonlocal all_gather_sizes
            if len(args) > 0:
                output = args[0]
            elif "output_tensor" in kwargs:
                output = kwargs["output_tensor"]
            else:
                raise AssertionError(
                    f"Cannot get all-gather output from\nargs: {args}\nkwargs: {kwargs}"
                )
            with lock:
                all_gather_sizes.append(output.numel() * output.itemsize)
            return orig_all_gather(*args, **kwargs)

        def get_expected_all_gather_size(module: nn.Module):
            size = 0
            for param_name, param in module.named_parameters():
                bytes_per_numel = 1 if "weight" in param_name else param.itemsize
                size += param.numel() * bytes_per_numel
            return size

        # - Check for a single FSDP parameter group
        module_fp32 = self.init_single_module()
        ref_module = copy.deepcopy(module_fp32)
        float8_linear_config = Float8LinearConfig(
            enable_fsdp_float8_all_gather=True,
        )
        module_fp32 = convert_to_float8_training(
            module_fp32, config=float8_linear_config
        )
        module = module_fp32
        fully_shard(module)
        local_inp = self.get_local_inp()
        expected_all_gather_size = get_expected_all_gather_size(ref_module)
        with patch_all_gather(all_gather):
            out = module(local_inp)
        # For MPTG, one rank runs all all-gathers, each of the same size
        if all_gather_sizes:
            self.assertEqual(len(all_gather_sizes), self.world_size)
            self.assertEqual(
                all_gather_sizes, [expected_all_gather_size] * self.world_size
            )
        all_gather_sizes.clear()
        # Force-reshard the module to check the backward all-gather
        module.reshard()
        with patch_all_gather(all_gather):
            out.sum().backward()
        if all_gather_sizes:
            self.assertEqual(len(all_gather_sizes), self.world_size)
            self.assertEqual(
                all_gather_sizes, [expected_all_gather_size] * self.world_size
            )
        all_gather_sizes.clear()

        # - Check for multiple FSDP parameter groups
        module = self.init_multi_module()
        ref_module = copy.deepcopy(module)
        module = convert_to_float8_training(module, config=float8_linear_config)
        for submodule in module:
            fully_shard(submodule)
        fully_shard(module)
        expected_all_gather_sizes = (
            get_expected_all_gather_size(submodule) for submodule in module
        )
        with patch_all_gather(all_gather):
            out = module(local_inp)
        if all_gather_sizes:
            self.assertEqual(len(all_gather_sizes), self.world_size * len(module))
            self.assertEqual(
                all_gather_sizes,
                [s for s in expected_all_gather_sizes for _ in range(self.world_size)],
            )

    @unittest.skipIf(not TEST_CUDA, "no cuda")
    def test_fp32_fp8_single_module_parity(self):
        """
        Tests numeric parity for fp32 parameters with fp8 computation with a
        single module/FSDP communication group.
        """
        choices = itertools.product(
            [False, True],
            [ScalingType.DYNAMIC],
        )
        for enable_fsdp_float8_all_gather, scaling_type_weight in choices:
            cast_config_weight = CastConfig(scaling_type=scaling_type_weight)

            float8_linear_config1 = Float8LinearConfig(
                enable_fsdp_float8_all_gather=False,
                cast_config_weight=cast_config_weight,
            )
            float8_linear_config2 = Float8LinearConfig(
                enable_fsdp_float8_all_gather=enable_fsdp_float8_all_gather,
                cast_config_weight=cast_config_weight,
            )
            module_fp32 = self.init_single_module()
            ref_module = copy.deepcopy(module_fp32)
            ref_module = convert_to_float8_training(
                ref_module,
                config=float8_linear_config1,
            )
            ref_module = ref_module.cuda()
            module = convert_to_float8_training(
                module_fp32,
                config=float8_linear_config2,
            )
            fully_shard(module)
            ref_optim = torch.optim.Adam(ref_module.parameters(), lr=1e-2)
            optim = torch.optim.Adam(module.parameters(), lr=1e-2, foreach=True)
            local_inp = self.get_local_inp()
            check_parity_no_mp(
                self,
                ref_module,
                ref_optim,
                module,
                optim,
                local_inp,
                config=float8_linear_config2,
            )

    @unittest.skipIf(not TEST_CUDA, "no cuda")
    def test_fp32_fp8_multi_module_parity(self):
        """
        Tests numeric parity for fp32 parameters with fp8 computation with
        multiple modules/FSDP communication groups.
        """
        choices = itertools.product(
            [False, True],
            [ScalingType.DYNAMIC],
        )
        for enable_fsdp_float8_all_gather, scaling_type_weight in choices:
            float8_linear_config1 = Float8LinearConfig(
                enable_fsdp_float8_all_gather=False,
                cast_config_weight=CastConfig(scaling_type=scaling_type_weight),
            )
            float8_linear_config2 = Float8LinearConfig(
                enable_fsdp_float8_all_gather=enable_fsdp_float8_all_gather,
                cast_config_weight=CastConfig(scaling_type=scaling_type_weight),
            )
            module = self.init_multi_module().cuda()
            ref_module = copy.deepcopy(module)
            ref_module = convert_to_float8_training(
                ref_module,
                config=float8_linear_config1,
            )
            module = convert_to_float8_training(
                module,
                config=float8_linear_config2,
            )
            for submodule in module:
                fully_shard(submodule)
            fully_shard(module)
            ref_optim = torch.optim.Adam(ref_module.parameters(), lr=1e-2)
            optim = torch.optim.Adam(module.parameters(), lr=1e-2, foreach=True)
            local_inp = self.get_local_inp()
            check_parity_no_mp(
                self,
                ref_module,
                ref_optim,
                module,
                optim,
                local_inp,
                config=float8_linear_config2,
            )

    @unittest.skipIf(not TEST_CUDA, "no cuda")
    def test_bf16_mp_fp8_dynamic_multi_parity(self):
        """
        Tests numeric parity for fp32 parameters with FSDP's bf16 mixed
        precision and fp8 computation with multiple modules/FSDP communication
        groups. Parameters are all-gathered in bf16 before being cast to fp8.
        """
        # NOTE: We cannot test easily with fp8 all-gather because then the scale
        # is computed using the fp32 sharded parameters, not the bf16 unsharded
        # parameters, changing the numerics.
        module = self.init_multi_module()
        ref_module_bf16 = copy.deepcopy(module).to(torch.bfloat16)
        float8_config = Float8LinearConfig(emulate=True)
        ref_module_bf16 = convert_to_float8_training(
            ref_module_bf16,
            config=float8_config,
        )
        ref_module_fp32 = copy.deepcopy(module).cuda()
        module = convert_to_float8_training(module, config=float8_config)
        # pytorch/pytorch#194434 (merge cdfc25874c, 2026-10-01; PyTorch 2.15):
        # MixedPrecisionPolicy(reduce_dtype=None) no longer reduces in param_dtype.
        # It accumulates and reduce-scatters in the parameter grad_dtype, which
        # is the original dtype when unset. These params are fp32 with
        # param_dtype=bf16, so reduction moved from bf16 to fp32.
        # check_parity_bf16_mp all-reduces the reference grads in bf16, so pin
        # reduce_dtype=bf16 to keep that pre-2.15 comparison.
        # https://github.com/pytorch/pytorch/pull/194434
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
        )
        for mlp in module:
            fully_shard(mlp, mp_policy=mp_policy)
        fully_shard(module, mp_policy=mp_policy)
        check_parity_bf16_mp(
            self,
            ref_module_fp32,
            ref_module_bf16,
            torch.optim.Adam(ref_module_fp32.parameters(), lr=1e-2),
            module,
            torch.optim.Adam(module.parameters(), lr=1e-2, foreach=True),
            self.get_local_inp(torch.bfloat16),
        )


if __name__ == "__main__":
    run_tests()
