# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2025-2026 Arm Limited and/or its affiliates.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# Owner(s): ["oncall: quantization"]
# ruff: noqa: F841


import copy
import unittest
import warnings
from unittest.mock import patch

import torch
from torch import Tensor
from torch.ao.quantization import QConfigMapping
from torch.ao.quantization.qconfig import (
    QConfig,
    default_per_channel_symmetric_qnnpack_qconfig,
    per_channel_weight_observer_range_neg_127_to_127,
    weight_observer_range_neg_127_to_127,
)
from torch.fx import Node, symbolic_trace
from torch.testing import FileCheck
from torch.testing._internal.common_quantization import (
    NodeSpec as ns,
)
from torch.testing._internal.common_quantization import (
    TestHelperModules,
    skipIfNoQNNPACK,
)
from torch.testing._internal.common_utils import (
    TEST_CUDA,
    TEST_XPU,
    TemporaryFileName,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import torchao
from torchao.quantization.pt2e import FROM_NODE_KEY, ObserverOrFakeQuantize, observer
from torchao.quantization.pt2e import utils as pt2e_utils
from torchao.quantization.pt2e.observer import ObserverBase
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)
from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    EdgeOrNode,
    FixedQParamsQuantizationSpec,
    QuantizationAnnotation,
    QuantizationSpec,
    Quantizer,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.quantizer.composable_quantizer import (  # noqa: F811
    ComposableQuantizer,
)
from torchao.quantization.pt2e.quantizer.embedding_quantizer import (  # noqa: F811
    EmbeddingQuantizer,
)
from torchao.quantization.pt2e.utils import _is_bn_node
from torchao.quantization.utils import compute_error
from torchao.testing.model_architectures import ConvWithSharedWeightInExportedModel
from torchao.testing.pt2e._xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from torchao.testing.pt2e._xnnpack_quantizer_utils import (
    OP_TO_ANNOTATOR,
    QuantizationConfig,
)
from torchao.testing.pt2e.utils import PT2EQuantizationTestCase
from torchao.utils import get_current_accelerator_device

DEVICE_LIST = ["cpu"] + (["cuda"] if TEST_CUDA else []) + (["xpu"] if TEST_XPU else [])

from torch.testing._internal.common_utils import (
    TEST_HPU,
)

DEVICE_LIST += ["hpu"] if TEST_HPU else []


@skipIfNoQNNPACK
class TestQuantizePT2E(PT2EQuantizationTestCase):
    def test_simple_quantizer(self):
        # TODO: use OP_TO_ANNOTATOR
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_weight_observer,
                        )
                        bias_qspec = QuantizationSpec(
                            dtype=torch.float32,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        example_inputs = (torch.randn(1, 3, 5, 5),)
        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            torch.ops.quantized_decomposed.quantize_per_tensor.default: 2,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default: 3,
        }
        node_list = [
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.aten.conv2d.default,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        ]
        self._test_quantizer(
            TestHelperModules.ConvWithBNRelu(relu=False, bn=False),
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
        )

    def test_chunked_bn_fusion(self):
        batch_size = 1
        n_chunks = 3
        in_channels = 1
        out_channels = 32
        for bias in [True, False]:
            m = ConvWithSharedWeightInExportedModel(
                n_chunks, in_channels, out_channels, bias=bias
            )
            m.bn.running_var = torch.nn.Parameter(
                torch.rand(out_channels) * 1e-2, requires_grad=False
            )

            m.eval()
            example_inputs = (torch.rand(batch_size, n_chunks, 32, 32),)
            ref_outputs = m(*example_inputs)
            traced_model = torch.export.export(m, example_inputs, strict=True).module()
            traced_outputs = traced_model(*example_inputs)
            prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
            prepared_outputs = prepared_model(*example_inputs)
            # Expect all nodes to have their meta populated.
            self.assertTrue(all(n.meta for n in prepared_model.graph.nodes))
            torch.testing.assert_close(ref_outputs, traced_outputs)
            torch.testing.assert_close(traced_outputs, prepared_outputs)

    def test_conv_bn_fusion_through_spatial_slice(self):
        class ConvSliceBatchNorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv1d(3, 4, kernel_size=3, padding=4, dilation=2)
                self.bn = torch.nn.BatchNorm1d(4)

            def forward(self, x):
                return self.bn(self.conv(x)[..., :-4].contiguous())

        m = ConvSliceBatchNorm().eval()
        example_inputs = (torch.randn(2, 3, 16),)
        ref_outputs = m(*example_inputs)
        traced_model = torch.export.export(m, example_inputs, strict=True).module()
        prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
        prepared_outputs = prepared_model(*example_inputs)

        torch.testing.assert_close(ref_outputs, prepared_outputs)
        batch_norm_targets = {
            torch.ops.aten._native_batch_norm_legit_no_training.default,
            torch.ops.aten.batch_norm.default,
        }
        self.assertFalse(
            any(
                node.target in batch_norm_targets for node in prepared_model.graph.nodes
            ),
            str(prepared_model.graph),
        )

    def test_conv_bn_fusion_through_channel_slice_is_skipped(self):
        class ConvSliceBatchNorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv1d(3, 4, kernel_size=3)
                self.bn = torch.nn.BatchNorm1d(2)

            def forward(self, x):
                conv = self.conv(x)
                return self.bn(torch.ops.aten.slice.Tensor(conv, 1, 0, 2).contiguous())

        m = ConvSliceBatchNorm().eval()
        example_inputs = (torch.randn(2, 3, 16),)
        ref_outputs = m(*example_inputs)
        traced_model = torch.export.export(m, example_inputs, strict=True).module()
        prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
        prepared_outputs = prepared_model(*example_inputs)

        torch.testing.assert_close(ref_outputs, prepared_outputs)
        batch_norm_targets = {
            torch.ops.aten._native_batch_norm_legit_no_training.default,
            torch.ops.aten.batch_norm.default,
        }
        self.assertTrue(
            any(
                node.target in batch_norm_targets for node in prepared_model.graph.nodes
            )
        )

    def test_conv_bn_fusion_through_slice_with_shared_conv_output_is_skipped(self):
        class SharedConvOutput(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv1d(3, 4, kernel_size=3, padding=4, dilation=2)
                self.bn = torch.nn.BatchNorm1d(4)

            def forward(self, x):
                conv = self.conv(x)
                return self.bn(conv[..., :-4].contiguous()), conv

        m = SharedConvOutput().eval()
        example_inputs = (torch.randn(2, 3, 16),)
        ref_outputs = m(*example_inputs)
        traced_model = torch.export.export(m, example_inputs, strict=True).module()
        prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
        prepared_outputs = prepared_model(*example_inputs)

        torch.testing.assert_close(ref_outputs, prepared_outputs)
        batch_norm_targets = {
            torch.ops.aten._native_batch_norm_legit_no_training.default,
            torch.ops.aten.batch_norm.default,
        }
        self.assertTrue(
            any(
                node.target in batch_norm_targets for node in prepared_model.graph.nodes
            )
        )

    def test_conv_bn_fusion_after_decomposition(self):
        """A model decomposed to core ATen before prepare_pt2e has
        aten.convolution where it had conv1d, conv2d or conv3d."""

        class ConvSliceBatchNorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv1d(3, 4, kernel_size=3, padding=4, dilation=2)
                self.bn = torch.nn.BatchNorm1d(4)

            def forward(self, x):
                return self.bn(self.conv(x)[..., :-4].contiguous())

        torch.manual_seed(0)
        batch_norm_targets = {
            torch.ops.aten._native_batch_norm_legit_no_training.default,
            torch.ops.aten.batch_norm.default,
        }
        cases = [
            (
                "conv1d",
                torch.nn.Sequential(torch.nn.Conv1d(3, 4, 3), torch.nn.BatchNorm1d(4)),
                (2, 3, 16),
            ),
            (
                "conv2d_without_bias",
                torch.nn.Sequential(
                    torch.nn.Conv2d(3, 4, 3, bias=False), torch.nn.BatchNorm2d(4)
                ),
                (2, 3, 8, 8),
            ),
            (
                "conv3d",
                torch.nn.Sequential(torch.nn.Conv3d(3, 4, 3), torch.nn.BatchNorm3d(4)),
                (2, 3, 6, 6, 6),
            ),
            ("through_spatial_slice", ConvSliceBatchNorm(), (2, 3, 16)),
        ]
        for name, m, shape in cases:
            with self.subTest(name):
                for module in m.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.running_mean = torch.rand(4) - 0.5
                        module.running_var = torch.rand(4) + 0.5
                m.eval()
                example_inputs = (torch.randn(shape),)
                ref_outputs = m(*example_inputs)
                traced_model = (
                    torch.export.export(m, example_inputs, strict=True)
                    .run_decompositions()
                    .module()
                )
                self.assertTrue(
                    any(
                        node.target == torch.ops.aten.convolution.default
                        for node in traced_model.graph.nodes
                    )
                )
                prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
                prepared_outputs = prepared_model(*example_inputs)

                torch.testing.assert_close(ref_outputs, prepared_outputs)
                self.assertFalse(
                    any(
                        node.target in batch_norm_targets
                        for node in prepared_model.graph.nodes
                    ),
                    str(prepared_model.graph),
                )

    def test_conv_transpose_bn_fusion_after_decomposition_is_skipped(self):
        """conv_transpose2d decomposes to a transposed aten.convolution, which is
        left alone."""
        m = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(3, 4, 3), torch.nn.BatchNorm2d(4)
        ).eval()
        example_inputs = (torch.randn(2, 3, 8, 8),)
        ref_outputs = m(*example_inputs)
        traced_model = (
            torch.export.export(m, example_inputs, strict=True)
            .run_decompositions()
            .module()
        )
        prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
        prepared_outputs = prepared_model(*example_inputs)

        torch.testing.assert_close(ref_outputs, prepared_outputs)
        self.assertTrue(
            any(
                node.target
                == torch.ops.aten._native_batch_norm_legit_no_training.default
                for node in prepared_model.graph.nodes
            )
        )

    @staticmethod
    def _random_batch_norm(bn_cls, channels, affine=True):
        bn = bn_cls(channels, affine=affine)
        bn.running_mean = torch.rand(channels) - 0.5
        bn.running_var = torch.rand(channels) + 0.5
        if affine:
            bn.weight = torch.nn.Parameter(torch.randn(channels))
            bn.bias = torch.nn.Parameter(torch.randn(channels))
        return bn

    def test_bn_conv_fusion(self):
        """prepare_pt2e folds a batch norm into the unpadded conv it feeds, such
        as an input normalization before a model's first conv."""
        torch.manual_seed(0)
        batch_norm = self._random_batch_norm
        batch_norm_targets = {
            torch.ops.aten._native_batch_norm_legit_no_training.default,
            torch.ops.aten.batch_norm.default,
        }
        cases = [
            (
                "conv1d",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm1d, 3), torch.nn.Conv1d(3, 4, 3)
                ),
                (2, 3, 16),
                False,
            ),
            (
                "conv2d_stride_2",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm2d, 3),
                    torch.nn.Conv2d(3, 4, 3, stride=2),
                ),
                (2, 3, 8, 8),
                False,
            ),
            (
                "conv2d_without_bias_after_non_affine_bn",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm2d, 3, affine=False),
                    torch.nn.Conv2d(3, 4, 3, bias=False),
                ),
                (2, 3, 8, 8),
                False,
            ),
            (
                "conv3d",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm3d, 3), torch.nn.Conv3d(3, 4, 3)
                ),
                (1, 3, 6, 6, 6),
                False,
            ),
            (
                "decomposed_convolution",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm2d, 3), torch.nn.Conv2d(3, 4, 3)
                ),
                (2, 3, 8, 8),
                True,
            ),
            (
                "batch_norms_on_both_sides",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm2d, 3),
                    torch.nn.Conv2d(3, 4, 3),
                    batch_norm(torch.nn.BatchNorm2d, 4),
                ),
                (2, 3, 8, 8),
                False,
            ),
        ]
        for name, m, shape, decompose in cases:
            with self.subTest(name):
                m.eval()
                example_inputs = (torch.randn(shape),)
                ref_outputs = m(*example_inputs)
                exported = torch.export.export(m, example_inputs, strict=True)
                if decompose:
                    exported = exported.run_decompositions()
                prepared_model = prepare_pt2e(
                    exported.module(), XNNPACKQuantizer(), fuse_bn_conv=True
                )

                torch.testing.assert_close(
                    prepared_model(*example_inputs), ref_outputs, atol=1e-5, rtol=1e-5
                )
                self.assertFalse(
                    any(
                        node.target in batch_norm_targets
                        for node in prepared_model.graph.nodes
                    ),
                    str(prepared_model.graph),
                )

    @parametrize("bias", [True, False])
    def test_bn_conv_fusion_prioritizes_conv_bn(self, bias):
        m = torch.nn.Sequential(
            self._random_batch_norm(torch.nn.BatchNorm2d, 3),
            torch.nn.Conv2d(3, 4, 3, bias=bias),
            self._random_batch_norm(torch.nn.BatchNorm2d, 4),
            torch.nn.Conv2d(4, 5, 3, bias=bias),
            self._random_batch_norm(torch.nn.BatchNorm2d, 5),
        ).eval()
        inputs = (torch.randn(2, 3, 10, 10),)
        expected = m(*inputs)
        exported = torch.export.export(m, inputs, strict=True).module()
        order = []
        output_fold = pt2e_utils.fold_bn_weights_into_conv_node
        input_fold = pt2e_utils._fold_bn_weights_into_consumer_conv_node

        def record_output_fold(*args, **kwargs):
            order.append("conv_bn")
            return output_fold(*args, **kwargs)

        def record_input_fold(*args, **kwargs):
            order.append("bn_conv")
            return input_fold(*args, **kwargs)

        with (
            patch.object(
                pt2e_utils, "fold_bn_weights_into_conv_node", record_output_fold
            ),
            patch.object(
                pt2e_utils,
                "_fold_bn_weights_into_consumer_conv_node",
                record_input_fold,
            ),
        ):
            prepared = prepare_pt2e(exported, XNNPACKQuantizer(), fuse_bn_conv=True)
        self.assertEqual(order, ["conv_bn", "conv_bn", "bn_conv"])
        torch.testing.assert_close(prepared(*inputs), expected, atol=1e-5, rtol=1e-5)
        for node in prepared.graph.nodes:
            self.assertNotIn(
                node.target,
                {
                    torch.ops.aten.batch_norm.default,
                    torch.ops.aten._native_batch_norm_legit_no_training.default,
                },
            )

    @parametrize(
        "bn_first,decompose,bias,positional_names",
        [
            (True, False, True, ("input", "weight")),
            (True, False, True, ("input",)),
            (True, False, False, ()),
            (True, True, True, ()),
            (False, False, False, ()),
            (False, True, True, ("input",)),
        ],
    )
    def test_bn_conv_fusion_kwargs(self, bn_first, decompose, bias, positional_names):
        torch.manual_seed(0)
        bn = self._random_batch_norm(torch.nn.BatchNorm2d, 3 if bn_first else 4)
        conv = torch.nn.Conv2d(3, 4, 3, stride=2, bias=bias)
        m = torch.nn.Sequential(bn, conv) if bn_first else torch.nn.Sequential(conv, bn)
        m.eval()
        example_inputs = (torch.randn(2, 3, 8, 8),)
        ref_outputs = m(*example_inputs)
        exported = torch.export.export(m, example_inputs, strict=True)
        if decompose:
            exported = exported.run_decompositions()
        graph_model = exported.module()
        conv_node = next(
            node
            for node in graph_model.graph.nodes
            if node.target
            in {torch.ops.aten.conv2d.default, torch.ops.aten.convolution.default}
        )
        schema = conv_node.target._schema.arguments
        arg_names = (arg.name for arg in schema)
        original_args = dict(zip(arg_names, conv_node.args))
        original_args.update(conv_node.kwargs)
        conv_node.args = tuple(original_args[name] for name in positional_names)
        conv_node.kwargs = {
            name: value
            for name, value in original_args.items()
            if name not in positional_names
        }
        graph_model.recompile()
        torch.testing.assert_close(graph_model(*example_inputs), ref_outputs)
        quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())
        prepared_model = prepare_pt2e(graph_model, quantizer, fuse_bn_conv=True)
        torch.testing.assert_close(
            prepared_model(*example_inputs), ref_outputs, atol=1e-5, rtol=1e-5
        )
        self.assertFalse(conv_node.kwargs)
        self.assertEqual(len(conv_node.args), len(schema))
        for node in prepared_model.graph.nodes:
            self.assertNotIn(
                node.target,
                {
                    torch.ops.aten._native_batch_norm_legit_no_training.default,
                    torch.ops.aten.batch_norm.default,
                },
            )

    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("bias", [True, False])
    def test_bn_conv_fusion_preserves_dtype(self, dtype, bias):
        torch.manual_seed(0)
        m = torch.nn.Sequential(
            self._random_batch_norm(torch.nn.BatchNorm2d, 3),
            torch.nn.Conv2d(3, 4, 3, bias=bias, dtype=dtype),
        ).eval()
        example_inputs = (torch.randn(2, 3, 8, 8, dtype=dtype),)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            ref_outputs = m(*example_inputs)
            exported = torch.export.export(m, example_inputs, strict=True)
            prepared_model = prepare_pt2e(
                exported.module(), XNNPACKQuantizer(), fuse_bn_conv=True
            )
            conv_node = next(
                node
                for node in prepared_model.graph.nodes
                if node.target == torch.ops.aten.conv2d.default
            )
            self.assertEqual(
                prepared_model.get_parameter(conv_node.args[1].target).dtype, dtype
            )
            self.assertEqual(
                prepared_model.get_parameter(conv_node.args[2].target).dtype, dtype
            )
            tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
            torch.testing.assert_close(
                prepared_model(*example_inputs),
                ref_outputs,
                atol=tolerance,
                rtol=tolerance,
            )
        self.assertFalse(
            any(
                node.target
                in {
                    torch.ops.aten._native_batch_norm_legit_no_training.default,
                    torch.ops.aten.batch_norm.default,
                }
                for node in prepared_model.graph.nodes
            )
        )

    @parametrize("fuse", [False, True])
    def test_bn_conv_fusion_opt_in(self, fuse):
        m = torch.nn.Sequential(
            self._random_batch_norm(torch.nn.BatchNorm2d, 3),
            torch.nn.Conv2d(3, 4, 3),
        ).eval()
        example_inputs = (torch.randn(2, 3, 8, 8),)
        expected = m(*example_inputs)
        exported = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())
        if fuse:
            prepared = prepare_pt2e(exported, quantizer, fuse_bn_conv=True)
        else:
            prepared = prepare_pt2e(exported, quantizer)
        bn_present = any(
            node.target
            in {
                torch.ops.aten.batch_norm.default,
                torch.ops.aten._native_batch_norm_legit_no_training.default,
            }
            for node in prepared.graph.nodes
        )
        self.assertEqual(bn_present, not fuse)
        torch.testing.assert_close(prepared(*example_inputs), expected)
        converted = convert_pt2e(prepared)
        self.assertTrue(
            any(
                node.target
                == torch.ops.quantized_decomposed.dequantize_per_tensor.default
                for node in converted.graph.nodes
            )
        )

    def test_bn_conv_fusion_is_skipped(self):
        """A batch norm feeding a padded, grouped or transposed conv, anything
        besides the conv, a conv whose weight something else reads, or with
        running stats computed in the graph is left unfolded."""

        class BatchNormWithTwoConsumers(torch.nn.Module):
            def __init__(self, bn: torch.nn.Module) -> None:
                super().__init__()
                self.bn = bn
                self.conv = torch.nn.Conv2d(3, 4, 3)

            def forward(self, x):
                y = self.bn(x)
                return self.conv(y).sum() + y.sum()

        class ConvWithSharedWeight(torch.nn.Module):
            def __init__(self, bn: torch.nn.Module) -> None:
                super().__init__()
                self.bn = bn
                self.conv = torch.nn.Conv2d(3, 4, 3)

            def forward(self, x):
                return self.conv(self.bn(x)) + self.conv(x)

        class ComputedRunningStats(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("running_mean", torch.rand(3) - 0.5)
                self.register_buffer("running_var", torch.rand(3) + 0.5)
                self.conv = torch.nn.Conv2d(3, 4, 3)

            def forward(self, x):
                y = torch.nn.functional.batch_norm(
                    x, self.running_mean * 2, self.running_var * 2, training=False
                )
                return self.conv(y)

        torch.manual_seed(0)
        batch_norm = self._random_batch_norm
        batch_norm_targets = {
            torch.ops.aten._native_batch_norm_legit_no_training.default,
            torch.ops.aten.batch_norm.default,
        }
        cases = [
            (
                "padded",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm2d, 3),
                    torch.nn.Conv2d(3, 4, 3, padding=1),
                ),
                (2, 3, 8, 8),
            ),
            (
                "grouped",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm2d, 4),
                    torch.nn.Conv2d(4, 4, 3, groups=2),
                ),
                (2, 4, 8, 8),
            ),
            (
                "transposed",
                torch.nn.Sequential(
                    batch_norm(torch.nn.BatchNorm2d, 3),
                    torch.nn.ConvTranspose2d(3, 4, 3),
                ),
                (2, 3, 8, 8),
            ),
            (
                "two_consumers",
                BatchNormWithTwoConsumers(batch_norm(torch.nn.BatchNorm2d, 3)),
                (2, 3, 8, 8),
            ),
            (
                "shared_conv_weight",
                ConvWithSharedWeight(batch_norm(torch.nn.BatchNorm2d, 3)),
                (2, 3, 8, 8),
            ),
            ("computed_running_stats", ComputedRunningStats(), (2, 3, 8, 8)),
        ]
        for name, m, shape in cases:
            with self.subTest(name):
                m.eval()
                example_inputs = (torch.randn(shape),)
                ref_outputs = m(*example_inputs)
                traced_model = torch.export.export(
                    m, example_inputs, strict=True
                ).module()
                prepared_model = prepare_pt2e(
                    traced_model, XNNPACKQuantizer(), fuse_bn_conv=True
                )

                torch.testing.assert_close(prepared_model(*example_inputs), ref_outputs)
                self.assertTrue(
                    any(
                        node.target in batch_norm_targets
                        for node in prepared_model.graph.nodes
                    )
                )

    def test_linear_bn_fusion(self):
        N = 8
        for M in [16, 32]:
            for bias in [True, False]:
                m = torch.nn.Sequential(
                    torch.nn.Linear(N, M, bias=bias),
                    torch.nn.BatchNorm1d(M),
                )
                m.eval()
                example_inputs = (torch.randn(4, N),)
                ref_outputs = m(*example_inputs)
                traced_model = torch.export.export(
                    m, example_inputs, strict=True
                ).module()
                traced_outputs = traced_model(*example_inputs)
                prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
                prepared_outputs = prepared_model(*example_inputs)
                torch.testing.assert_close(ref_outputs, traced_outputs)
                torch.testing.assert_close(traced_outputs, prepared_outputs)
                # Verify BN nodes are removed from the graph
                for node in prepared_model.graph.nodes:
                    self.assertNotEqual(
                        node.target,
                        torch.ops.aten._native_batch_norm_legit_no_training.default,
                    )
                    self.assertNotEqual(
                        node.target,
                        torch.ops.aten.batch_norm.default,
                    )

    @parametrize("bias", [True, False])
    @parametrize("fanout", ["batch_norm", "residual"])
    def test_linear_bn_fusion_skipped_for_fanout(self, bias, fanout):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 3, bias=bias)
                self.bn1 = torch.nn.BatchNorm1d(3)
                self.bn1.running_mean.fill_(0.5)
                self.bn1.running_var.fill_(2.0)
                self.bn2 = None
                if fanout == "batch_norm":
                    self.bn2 = torch.nn.BatchNorm1d(3)
                    self.bn2.running_mean.fill_(-0.75)
                    self.bn2.running_var.fill_(0.25)

            def forward(self, x):
                y = self.linear(x)
                if self.bn2 is not None:
                    return self.bn1(y), self.bn2(y)
                return self.bn1(y) + y

        model = Model().eval()
        example_inputs = (torch.randn(4, 3),)
        with torch.no_grad():
            expected = copy.deepcopy(model)(*example_inputs)
        exported = torch.export.export(model, example_inputs, strict=True).module()
        linear_state = copy.deepcopy(exported.linear.state_dict())
        prepared = prepare_pt2e(exported, XNNPACKQuantizer())

        torch.testing.assert_close(prepared(*example_inputs), expected)
        torch.testing.assert_close(
            prepared.linear.state_dict(), linear_state, rtol=0, atol=0
        )
        self.assertEqual(
            sum(_is_bn_node(node) for node in prepared.graph.nodes),
            2 if fanout == "batch_norm" else 1,
        )

    def test_linear_bn_fusion_with_shape_user(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 5, bias=False)
                self.bn = torch.nn.BatchNorm1d(5)
                self.bn.running_mean.fill_(0.5)
                self.bn.running_var.fill_(2.0)

            def forward(self, x):
                y = self.linear(x)
                return self.bn(y), y.size(0), y.numel()

        model = Model().eval()
        inputs = [(torch.randn(batch, 3),) for batch in (4, 7)]
        with torch.no_grad():
            reference = copy.deepcopy(model)
            expected = [reference(*args) for args in inputs]
        exported = torch.export.export(
            model,
            inputs[0],
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            strict=True,
        ).module()
        graph = exported.graph
        linear = next(
            node for node in graph.nodes if node.target == torch.ops.aten.linear.default
        )
        output = next(node for node in graph.nodes if node.op == "output")
        # Export can derive both sizes from the input. Read them from Linear instead.
        with graph.inserting_before(output):
            batch = graph.call_function(torch.ops.aten.sym_size.int, (linear, 0))
            numel = graph.call_function(torch.ops.aten.sym_numel.default, (linear,))
        output.args = ((output.args[0][0], batch, numel),)
        graph.eliminate_dead_code()
        graph.lint()
        exported.recompile()

        prepared = prepare_pt2e(exported, XNNPACKQuantizer())
        for args, ref in zip(inputs, expected):
            torch.testing.assert_close(prepared(*args), ref)
        self.assertFalse(any(_is_bn_node(node) for node in prepared.graph.nodes))

    def test_linear_bn_fusion_skipped_for_3d_input(self):
        """Verify that Linear+BN fusion is skipped when input is >2-D.

        When the linear input is 3-D (N, C, L), Linear operates on the last
        dim while BatchNorm1d normalizes along dim 1.  Fusing them silently
        produces incorrect results.  See https://github.com/pytorch/ao/issues/4116
        """
        for bias in [True, False]:
            m = torch.nn.Sequential(
                torch.nn.Linear(3, 5, bias=bias),
                torch.nn.BatchNorm1d(5),
            )
            m.eval()
            # 3-D input: (batch=2, channels=5, length=3)
            example_inputs = (torch.randn(2, 5, 3),)
            ref_outputs = m(*example_inputs)
            traced_model = torch.export.export(m, example_inputs, strict=True).module()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
                # Should emit a warning about skipping fusion
                fusion_warnings = [
                    x for x in w if "Not fusing linear+bn" in str(x.message)
                ]
                self.assertGreater(
                    len(fusion_warnings),
                    0,
                    "Expected a warning about skipping 3-D linear+bn fusion",
                )
            prepared_outputs = prepared_model(*example_inputs)
            # Outputs must match the reference (no silent corruption)
            torch.testing.assert_close(
                ref_outputs, prepared_outputs, atol=1e-5, rtol=1e-5
            )

    def test_linear_bn_fusion_correct_for_2d_input(self):
        """Verify that 2-D Linear+BN fusion still works and BN is removed."""
        for bias in [True, False]:
            for N, M in [(8, 16), (5, 5)]:
                m = torch.nn.Sequential(
                    torch.nn.Linear(N, M, bias=bias),
                    torch.nn.BatchNorm1d(M),
                )
                m.eval()
                example_inputs = (torch.randn(4, N),)
                ref_outputs = m(*example_inputs)
                traced_model = torch.export.export(
                    m, example_inputs, strict=True
                ).module()
                prepared_model = prepare_pt2e(traced_model, XNNPACKQuantizer())
                prepared_outputs = prepared_model(*example_inputs)
                torch.testing.assert_close(ref_outputs, prepared_outputs)
                # BN nodes should be removed after fusion
                for node in prepared_model.graph.nodes:
                    self.assertNotEqual(
                        node.target,
                        torch.ops.aten._native_batch_norm_legit_no_training.default,
                    )
                    self.assertNotEqual(
                        node.target,
                        torch.ops.aten.batch_norm.default,
                    )

    def test_wo_annotate_conv_output_quantizer(self):
        # TODO: use OP_TO_ANNOTATOR
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = QuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                weight_qspec = QuantizationSpec(
                    dtype=torch.int8,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_weight_observer,
                )
                bias_qspec = QuantizationSpec(
                    dtype=torch.float32,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                )
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = torch.nn.Conv2d(2, 2, 1)
        x = torch.rand(1, 2, 14, 14)
        example_inputs = (x,)
        m = self._quantize(m, BackendAQuantizer(), example_inputs)
        # Ensure the conv has no observer inserted at output
        node_occurrence = {
            # two for input of conv
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 1,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 2,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.conv2d.default),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def test_max_pool2d_quantizer(self):
        # TODO: use OP_TO_ANNOTATOR
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = QuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                weight_qspec = QuantizationSpec(
                    dtype=torch.int8,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_weight_observer,
                )
                bias_qspec = QuantizationSpec(
                    dtype=torch.float32,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                )
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            _annotated=True,
                        )
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.max_pool2d.default
                    ):
                        maxpool_node = node
                        input_act = maxpool_node.args[0]
                        assert isinstance(input_act, Node)
                        maxpool_node.meta["quantization_annotation"] = (
                            QuantizationAnnotation(
                                input_qspec_map={
                                    input_act: act_qspec,
                                },
                                output_qspec=SharedQuantizationSpec(
                                    (input_act, maxpool_node)
                                ),
                                _annotated=True,
                            )
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = TestHelperModules.ConvMaxPool2d()
        x = torch.rand(1, 2, 14, 14)
        example_inputs = (x,)
        m = self._quantize(m, BackendAQuantizer(), example_inputs)
        node_occurrence = {
            # two for input of conv
            # one for input of maxpool
            # one for output of maxpool
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 3,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 4,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.conv2d.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.max_pool2d.default),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def test_derived_qspec(self):
        # TODO: use OP_TO_ANNOTATOR
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_weight_observer,
                        )

                        def derive_qparams_fn(
                            obs_or_fqs: list[ObserverOrFakeQuantize],
                        ) -> tuple[Tensor, Tensor]:
                            assert len(obs_or_fqs) == 2, (
                                f"Expecting two obs/fqs, one for activation and one for weight, got: {len(obs_or_fqs)}"
                            )
                            act_obs_or_fq = obs_or_fqs[0]
                            weight_obs_or_fq = obs_or_fqs[1]
                            act_scale, act_zp = act_obs_or_fq.calculate_qparams()
                            (
                                weight_scale,
                                weight_zp,
                            ) = weight_obs_or_fq.calculate_qparams()
                            return torch.tensor([act_scale * weight_scale]).to(
                                torch.float32
                            ), torch.tensor([0]).to(torch.int32)

                        bias_qspec = DerivedQuantizationSpec(
                            derived_from=[(input_act, node), (weight, node)],
                            derive_qparams_fn=derive_qparams_fn,
                            dtype=torch.int32,
                            quant_min=-(2**31),
                            quant_max=2**31 - 1,
                            qscheme=torch.per_tensor_symmetric,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = TestHelperModules.ConvWithBNRelu(relu=False, bn=False).eval()
        example_inputs = (torch.randn(1, 3, 5, 5),)

        m = self._quantize(m, BackendAQuantizer(), example_inputs)
        node_occurrence = {
            # input, weight, bias, output for the conv
            # note: quantize op for weight and bias are const propagated
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 4,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.conv2d.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def test_derived_qspec_per_channel(self):
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=torch.per_channel_affine,
                            is_dynamic=False,
                            ch_axis=0,
                            observer_or_fake_quant_ctr=observer.default_per_channel_weight_observer,
                        )

                        def derive_qparams_fn(
                            obs_or_fqs: list[ObserverOrFakeQuantize],
                        ) -> tuple[Tensor, Tensor]:
                            assert len(obs_or_fqs) == 1, (
                                f"Expecting one weight obs/fq, got: {len(obs_or_fqs)}"
                            )
                            weight_obs_or_fq = obs_or_fqs[0]
                            (
                                weight_scale,
                                weight_zp,
                            ) = weight_obs_or_fq.calculate_qparams()
                            return weight_scale, torch.zeros_like(weight_scale)

                        bias_qspec = DerivedQuantizationSpec(
                            derived_from=[(weight, node)],
                            derive_qparams_fn=derive_qparams_fn,
                            dtype=torch.int32,
                            quant_min=-(2**31),
                            quant_max=2**31 - 1,
                            qscheme=torch.per_channel_symmetric,
                            ch_axis=0,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = TestHelperModules.ConvWithBNRelu(relu=False, bn=False).eval()
        example_inputs = (torch.randn(1, 3, 5, 5),)

        m = self._quantize(m, BackendAQuantizer(), example_inputs)

        node_occurrence = {
            # input, output for the conv
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 2,
            # weight and bias for conv
            # note: quantize op for weight and bias are const propagated
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_channel.default
            ): 0,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_channel.default
            ): 2,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_channel.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_channel.default
            ),
            ns.call_function(torch.ops.aten.conv2d.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def test_fixed_qparams_qspec_ptq(self):
        self._test_fixed_qparams_qspec(is_qat=False)

    # TODO: refactor and move this to test_quantize_pt2_qat.py
    def test_fixed_qparams_qspec_qat(self):
        self._test_fixed_qparams_qspec(is_qat=True)

    def _test_fixed_qparams_qspec(self, is_qat: bool):
        class M(torch.nn.Module):
            def forward(self, x):
                return torch.sigmoid(x)

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.sigmoid.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        act_qspec = FixedQParamsQuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            scale=1.0 / 256.0,
                            zero_point=0,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = M().eval()
        example_inputs = (torch.randn(1, 3, 5, 5),)

        m = self._quantize(m, BackendAQuantizer(), example_inputs, is_qat)
        fixed_scale = 1.0 / 256.0
        fixed_zero_point = 0
        for n in m.graph.nodes:
            if n.op == "call_function":
                if (
                    n.target
                    == torch.ops.quantized_decomposed.quantize_per_tensor.default
                ):
                    scale_0 = n.args[1]
                    zero_point_0 = n.args[2]
                if (
                    n.target
                    == torch.ops.quantized_decomposed.dequantize_per_tensor.default
                ):
                    scale_1 = n.args[1]
                    zero_point_1 = n.args[2]
        self.assertEqual(scale_0, fixed_scale)
        self.assertEqual(zero_point_0, fixed_zero_point)
        self.assertEqual(scale_1, fixed_scale)
        self.assertEqual(zero_point_1, fixed_zero_point)
        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 2,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.sigmoid.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def test_fixed_qparams_qspec_observer_dedup(self):
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = FixedQParamsQuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    scale=1.0 / 256.0,
                    zero_point=0,
                )
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.sigmoid.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )
                    elif (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.add.Tensor
                    ):
                        input_act0 = node.args[0]
                        assert isinstance(input_act, Node)
                        input_act1 = node.args[1]
                        assert isinstance(input_act, Node)
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act0: act_qspec,
                                input_act1: act_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def forward(self, x, y):
                return torch.sigmoid(x) + y

            def example_inputs(self):
                return (
                    torch.randn(1, 3, 5, 5),
                    torch.randn(1, 3, 5, 5),
                )

        m = M().eval()
        example_inputs = m.example_inputs()
        m = self._quantize(m, BackendAQuantizer(), example_inputs, is_qat=False)

        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 4,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 4,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.sigmoid.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.add.Tensor),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def test_shared_qspec(self):
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_weight_observer,
                        )
                        bias_qspec = QuantizationSpec(
                            dtype=torch.float32,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )
                    elif node.target is torch.ops.aten.cat.default:
                        cat_node = node
                        input_nodes = cat_node.args[0]
                        first_input_node = input_nodes[0]
                        input_qspec_map = {}
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        input_qspec_map[first_input_node] = act_qspec
                        share_qparams_with_input_act0_qspec = SharedQuantizationSpec(
                            (first_input_node, cat_node)
                        )
                        for input_node in input_nodes[1:]:
                            input_qspec_map[input_node] = (
                                share_qparams_with_input_act0_qspec
                            )

                        cat_node.meta["quantization_annotation"] = (
                            QuantizationAnnotation(
                                input_qspec_map=input_qspec_map,
                                output_qspec=share_qparams_with_input_act0_qspec,
                                _annotated=True,
                            )
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = TestHelperModules.Conv2dWithCat().eval()
        example_inputs = (torch.randn(1, 3, 5, 5), torch.randn(1, 3, 5, 5))

        # program capture
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_pt2e(m, BackendAQuantizer())
        # make sure the two observers for input are shared
        conv_output_obs = []
        for n in m.graph.nodes:
            if n.op == "call_function" and n.target == torch.ops.aten.conv2d.default:
                conv_output_obs.append(getattr(m, next(iter(n.users)).target))
            if n.op == "call_function" and n.target == torch.ops.aten.cat.default:
                inputs = n.args[0]
                input0 = inputs[0]
                input1 = inputs[1]
                assert input0.op == "call_module"
                assert input1.op == "call_module"
                obs_ins0 = getattr(m, input0.target)
                obs_ins1 = getattr(m, input1.target)
                assert obs_ins0 == obs_ins1
        assert len(conv_output_obs) == 2, (
            "expecting two observer that follows conv2d ops"
        )
        # checking that the output observers for the two convs are shared as well
        assert conv_output_obs[0] == conv_output_obs[1]

        m(*example_inputs)
        m = convert_pt2e(m)

        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 5,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 7,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.cat.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def _test_transitive_sharing_with_cat_helper(self, quantizer):
        m = TestHelperModules.Conv2dWithTwoCat().eval()
        example_inputs = (
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 6, 3, 3),
            torch.randn(1, 6, 3, 3),
        )

        # program capture
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_pt2e(m, quantizer)
        m(*example_inputs)
        # make sure the two input observers and output are shared
        conv_output_obs = []
        for n in m.graph.nodes:
            if n.op == "call_function" and n.target == torch.ops.aten.conv2d.default:
                conv_output_obs.append(getattr(m, next(iter(n.users)).target))
            if n.op == "call_function" and n.target == torch.ops.aten.cat.default:
                inputs = n.args[0]
                input0 = inputs[0]
                input1 = inputs[1]
                assert input0.op == "call_module"
                assert input1.op == "call_module"
                obs_ins0 = getattr(m, input0.target)
                obs_ins1 = getattr(m, input1.target)
                assert obs_ins0 == obs_ins1

                output_obs = next(iter(n.users))
                assert output_obs.op == "call_module"
                obs_ins2 = getattr(m, output_obs.target)
                assert obs_ins0 == obs_ins2, "input observer does not match output"

        assert len(conv_output_obs) == 2, (
            "expecting two observer that follows conv2d ops"
        )
        # checking that the output observers for the two convs are shared as well
        assert conv_output_obs[0] == conv_output_obs[1]

        m(*example_inputs)
        m = convert_pt2e(m)

        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 7,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 9,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.cat.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.cat.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_list=node_list, expected_node_occurrence=node_occurrence
        )

    def test_shared_qspec_transitivity(self):
        """This tests the transitivity of SharedQuantizationSpec, that is
        if A is shared with B, B is shared with C, then C should be shared with A as well

        x1 -> conv1 -> cat1 -----> cat2
        x2 -> conv2 -/            /
                       x3 -> add /
                       x4  /

        both cat has shared input and output, and because of cat and (cat1 -> cat2) is the same Tensor
        so there is an implicit sharing here, all tensors connect to cat1 and cat2 are in the same
        sharing group after transitive sharing
        """

        # TODO: refactor this to a common util
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_weight_observer,
                        )
                        bias_qspec = QuantizationSpec(
                            dtype=torch.float32,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )
                    elif node.target is torch.ops.aten.cat.default:
                        cat_node = node
                        input_nodes = cat_node.args[0]
                        first_input_node = input_nodes[0]
                        input_qspec_map = {}
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        input_qspec_map[first_input_node] = act_qspec
                        share_qparams_with_input_act0_qspec = SharedQuantizationSpec(
                            (first_input_node, cat_node)
                        )
                        for input_node in input_nodes[1:]:
                            input_qspec_map[input_node] = (
                                share_qparams_with_input_act0_qspec
                            )

                        cat_node.meta["quantization_annotation"] = (
                            QuantizationAnnotation(
                                input_qspec_map=input_qspec_map,
                                output_qspec=share_qparams_with_input_act0_qspec,
                                _annotated=True,
                            )
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        self._test_transitive_sharing_with_cat_helper(BackendAQuantizer())

    def test_shared_qspec_transitivity_case_2(self):
        """This tests the transitivity of SharedQuantizationSpec, that is
        if A is shared with B, B is shared with C, then C should be shared with A as well

        x1 -> conv1 -> cat1 -----> cat2
        x2 -> conv2 -/            /
                       x3 -> add /
                       x4  /

        both cat has shared input and output, and because of cat and (cat1 -> cat2) is the same Tensor
        so there is an implicit sharing here, all tensors connect to cat1 and cat2 are in the same
        sharing group after transitive sharing

        the difference is that for this one, all edges and nodes are shared with the second input edge of cat
        instead of the first input edge of cat as in previous example
        """

        # TODO: refactor this to a common util
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.conv2d.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)
                        bias = node.args[2]
                        assert isinstance(bias, Node)
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_weight_observer,
                        )
                        bias_qspec = QuantizationSpec(
                            dtype=torch.float32,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )
                    elif node.target is torch.ops.aten.cat.default:
                        cat_node = node
                        input_nodes = cat_node.args[0]
                        first_input_node = input_nodes[0]
                        second_input_node = input_nodes[1]
                        input_qspec_map = {}
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        input_qspec_map[second_input_node] = act_qspec
                        share_qparams_with_input_act1_qspec = SharedQuantizationSpec(
                            (second_input_node, cat_node)
                        )
                        input_qspec_map[first_input_node] = (
                            share_qparams_with_input_act1_qspec
                        )

                        cat_node.meta["quantization_annotation"] = (
                            QuantizationAnnotation(
                                input_qspec_map=input_qspec_map,
                                output_qspec=share_qparams_with_input_act1_qspec,
                                _annotated=True,
                            )
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        self._test_transitive_sharing_with_cat_helper(BackendAQuantizer())

    def test_allow_implicit_sharing(self):
        """This tests the allow_transitive_sharing flag of QuantizationAnnotation, that is
        if a node is configured with allow_implicit_sharing=False, we will not have implicit sharing
        for node and (node, consumer) even they refer to the same Tensor

        x1 -> add1 -----> add3
        x2 -/              /
               x3 -> add2 /
               x4 -/

        all add has shared input and output, and second input is using shared quantization spec pointing
        to first input, but we set allow_implicit_sharing to False for all add nodes so input and output of add1,
        add2 and add3 will each belong to one sharing group, so we'll have:

        x1 -> obs1 -> add1 -> obs1 -> obs3--> add3 -> obs3
        x2 -> obs1 -/                         /
               x3 -> obs2 -> add2 -> obs2 -> obs3
               x4 -> obs2 -/
        """

        # TODO: refactor this to a common util
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if node.target is torch.ops.aten.add.Tensor:
                        add_node = node
                        first_input_node = add_node.args[0]
                        second_input_node = add_node.args[1]
                        input_qspec_map = {}
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        input_qspec_map[second_input_node] = act_qspec
                        share_qparams_with_input_act1_qspec = SharedQuantizationSpec(
                            (second_input_node, add_node)
                        )
                        input_qspec_map[first_input_node] = (
                            share_qparams_with_input_act1_qspec
                        )

                        add_node.meta["quantization_annotation"] = (
                            QuantizationAnnotation(
                                input_qspec_map=input_qspec_map,
                                output_qspec=share_qparams_with_input_act1_qspec,
                                allow_implicit_sharing=False,
                                _annotated=True,
                            )
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = TestHelperModules.ThreeAdd().eval()
        example_inputs = (
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 3, 5, 5),
        )

        # program capture
        m = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = BackendAQuantizer()
        m = prepare_pt2e(m, quantizer)
        m(*example_inputs)
        observers = []
        for n in m.graph.nodes:
            if n.target == torch.ops.aten.add.Tensor:
                input_obs1 = getattr(m, n.args[0].target)
                input_obs2 = getattr(m, n.args[1].target)
                output_obs = getattr(m, next(iter(n.users)).target)
                self.assertIs(input_obs1, input_obs2)
                self.assertIs(input_obs1, output_obs)
                observers.append(input_obs1)
        assert len(observers) == 3
        self.assertIsNot(observers[0], observers[1])
        self.assertIsNot(observers[0], observers[2])
        self.assertIsNot(observers[1], observers[2])

    def test_allow_implicit_sharing_with_shared_input_edge(self):
        """This tests implicit sharing when an input edge x is shared between
        two ops in the following manner:

          /-----------------> eq(a, x) -> b
         /                   /
        x -> clone(x) -> a -/

        Clone is annotated such that (x, clone) uses a QuantizationSpec and
        its output (clone) a SharedQuantizationSpec pointing to its input
        (x, clone).

        Eq is annotated such that (clone, eq) uses a QuantizationSpec and
        (x, eq) uses a SharedQuantizationSpec to the former.
        The output (eq) is not quantized (bool output).

        Verify that the input to clone and its output share the same observer;
        inputs to eq should also share that same observer due to implicit
        sharing.

        Context: This test used to trigger a cyclic recursion bug in the
        following manner:
        1) Processing edge (x, clone): implicit sharing sees that eq is
           another user of x with an identical qspec, so (x, clone) starts
           sharing with (x, eq) by pointing to it.
        2) Processing edge (clone, eq): implicit sharing tries to share this
           input edge with the producer output clone. But clone's output
           uses SharedQuantizationSpec((x, clone)), and from step (1),
           (x, clone) already points to (x, eq). Therefore unwrapping leads to
           (x, eq) and (clone, eq) is set to share with (x, eq) by pointing to
           it.
        3) Processing edge (x, eq): when resolving its qspec, the algorithm
           follows the shared reference to (clone, eq), which immediately
           points back to (x, eq) from step (2). This created a cycle and the
           unwrap logic recursed endlessly.
        """

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if node.target in [
                        torch.ops.aten.clone.default,
                        torch.ops.aten.eq.Tensor,
                    ]:
                        input_qspec_map = {}
                        qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        shared_qspec = SharedQuantizationSpec((node.args[0], node))

                        if node.target is torch.ops.aten.clone.default:
                            input_qspec_map[node.args[0]] = qspec
                            output_qspec = shared_qspec
                        elif node.target is torch.ops.aten.eq.Tensor:
                            input_qspec_map[node.args[0]] = qspec
                            input_qspec_map[node.args[1]] = shared_qspec
                            # Output is bool, quantization not applicable
                            output_qspec = None
                        else:
                            assert False

                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map=input_qspec_map,
                            output_qspec=output_qspec,
                            allow_implicit_sharing=True,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def forward(self, x):
                a = x.clone()
                b = torch.eq(a, x)
                return b

        m = M().eval()
        example_inputs = (torch.randn(1, 5),)
        m = torch.export.export(m, example_inputs, strict=True).module()
        prepare_pt2e(m, BackendAQuantizer())
        m(*example_inputs)
        observers = []
        for n in m.graph.nodes:
            if n.target == torch.ops.aten.clone.default:
                input_obs1 = getattr(m, n.args[0].target)
                output_obs = getattr(m, next(iter(n.users)).target)
                self.assertIs(input_obs1, output_obs)
                observers.append(input_obs1)
            if n.target == torch.ops.aten.eq.Tensor:
                input_obs1 = getattr(m, n.args[0].target)
                input_obs2 = getattr(m, n.args[1].target)
                self.assertIs(input_obs1, input_obs2)
                observers.append(input_obs1)
        assert len(observers) == 2
        self.assertIs(observers[0], observers[1])

    @parametrize("dtype", (torch.float32, torch.bfloat16))
    @parametrize("quant_dtype", (torch.int16, torch.float8_e5m2, torch.float8_e4m3fn))
    def test_quantization_dtype(self, dtype, quant_dtype):
        if TEST_HPU:
            unittest.SkipTest("test doesn't currently work with HPU")

        class DtypeActQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                info_fun = torch.iinfo if quant_dtype == torch.int16 else torch.finfo
                activate_qspec = QuantizationSpec(
                    dtype=quant_dtype,
                    quant_min=int(info_fun(quant_dtype).min),
                    quant_max=int(info_fun(quant_dtype).max),
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                int8_qspec = QuantizationSpec(
                    dtype=torch.int8,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_symmetric,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_weight_observer,
                )
                quantization_config = QuantizationConfig(
                    input_activation=activate_qspec,
                    weight=int8_qspec,
                    bias=None,
                    output_activation=activate_qspec,
                )
                OP_TO_ANNOTATOR["conv"](model, quantization_config)

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self, dtype):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 3, dtype=dtype)

            def forward(self, x):
                return self.conv(x)

        quantizer = DtypeActQuantizer()
        node_occurrence = {
            # one for input of the first conv, one for output for the first conv
            torch.ops.quantized_decomposed.quantize_per_tensor.default: 2,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default: 3,
        }
        node_list = [
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.aten.conv2d.default,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        ]
        example_inputs = (torch.randn(1, 3, 3, 3, dtype=dtype),)
        m = self._test_quantizer(
            M(dtype).eval(),
            example_inputs,
            quantizer,
            node_occurrence,
            node_list,
        )

        def verify_quant_dequant_iotypes(m):
            for node in m.graph.nodes:
                if (
                    node.op == "call_function"
                    and node.target.__name__ == "dequantize_per_tensor.default"
                ):
                    # Check dequantize node
                    dequant_node = node
                    dequant_in_dtype = dequant_node.args[5]
                    dequant_out_dtype = torch.float32
                    if "out_dtype" in dequant_node.kwargs:
                        dequant_out_dtype = dequant_node.kwargs["out_dtype"]

                    # Check preceding quantize node
                    # Depending on fold_quantize flag, quantize node may be absent
                    quant_node = node.args[0]
                    if (
                        quant_node.op == "call_function"
                        and quant_node.target.__name__ == "quantize_per_tensor.default"
                    ):
                        quant_in_dtype = torch.float32
                        if "val" in quant_node.args[0].meta:
                            quant_in_dtype = quant_node.args[0].meta["val"].dtype
                        quant_out_dtype = quant_node.args[5]
                        assert (
                            quant_in_dtype == dequant_out_dtype
                            and quant_out_dtype == dequant_in_dtype
                        ), "quant dequant io dtype check failed!"

        verify_quant_dequant_iotypes(m)

    def test_input_edge_sanity_check(self):
        class M(torch.nn.Module):
            def forward(self, x):
                return x + 6

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.add.Tensor
                    ):
                        input_act1 = node.args[0]
                        # this is a constant, so not valid for annotation
                        input_act2 = node.args[1]
                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=observer.default_observer,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act1: act_qspec,
                                # this is supposed to error out
                                input_act2: act_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        m = M().eval()
        example_inputs = torch.randn(1, 2, 3, 3)
        m = torch.export.export(m, (example_inputs,), strict=True).module()
        with self.assertRaises(Exception):
            m = prepare_pt2e(m, BackendAQuantizer())

    def test_quantize_kwargs(self):
        """Ensure non-tensor kwargs pass quantization, tensor kwargs don't"""

        class OnesLikeModule(torch.nn.Module):
            def forward(self, t: torch.Tensor):
                return torch.ones_like(t, device="cpu", pin_memory=False)

        class ClampModule(torch.nn.Module):
            def __init__(self, max: float | torch.Tensor, use_out: bool):
                super().__init__()
                self.max = max
                self.use_out = use_out

            def forward(self, t: torch.Tensor):
                if self.use_out:
                    torch.clamp(t, max=self.max, out=t)
                    return t
                return torch.clamp(t, max=self.max)

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                qspec = QuantizationSpec(
                    torch.int8,
                    observer.default_observer,
                    qscheme=torch.per_tensor_symmetric,
                )
                for node in model.graph.nodes:
                    if node.op != "call_function":
                        continue
                    input_qspec_map = {
                        in_node: qspec for in_node in node.all_input_nodes
                    }
                    node.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map=input_qspec_map, output_qspec=qspec
                    )
                return model

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        def validate_quantization(m: torch.fx.GraphModule):
            num_dq = 0
            num_q = 0
            for node in m.graph.nodes:
                if (
                    node.target
                    == torch.ops.quantized_decomposed.dequantize_per_tensor.default
                ):
                    num_dq += 1
                if (
                    node.target
                    == torch.ops.quantized_decomposed.quantize_per_tensor.default
                ):
                    num_q += 1
            # Just check that at least one q/dq node was inserted by quantization.
            assert num_dq > 0
            assert num_q > 0

        example_inputs = torch.randn(1, 2, 3, 3)
        quantizer = BackendAQuantizer()

        # Example 1: ones_like with device and pin_memory passes.
        m = self._quantize(OnesLikeModule(), quantizer, (example_inputs,))
        validate_quantization(m)
        m(example_inputs)

        # Example 2: Clamp with tensor kwarg 'max' is normalized to arg when exported and passes.
        m = self._quantize(
            ClampModule(example_inputs - 0.2, False),
            quantizer,
            (example_inputs,),
        )
        validate_quantization(m)
        m(example_inputs)

        # Example 3: Clamp with kwarg 'out' doesn't pass, out is a Tensor.
        with self.assertRaises(AssertionError):
            m = self._quantize(ClampModule(0.5, True), quantizer, (example_inputs,))

        # Example 4: Contrived, but when traced using symbolic_trace clamp keeps max as kwarg. Scalars pass...
        m = symbolic_trace(ClampModule(0.5, False))
        m = prepare_pt2e(m, quantizer)
        m(example_inputs)
        convert_pt2e(m)
        validate_quantization(m)
        m(example_inputs)

        # Example 5: ... but Tensors don't.
        with self.assertRaises(AssertionError):
            m = symbolic_trace(ClampModule(example_inputs - 0.2, False))
            m = prepare_pt2e(m, quantizer)

    def _quantize(self, m, quantizer, example_inputs, is_qat: bool = False):
        # resetting dynamo cache
        torch._dynamo.reset()

        m = torch.export.export(
            m,
            example_inputs,
        ).module()
        if is_qat:
            m = prepare_qat_pt2e(m, quantizer)
        else:
            m = prepare_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)
        return m

    def _get_pt2e_quantized_linear(self, is_per_channel=False) -> torch.fx.GraphModule:
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(
            is_per_channel=is_per_channel
        )
        quantizer.set_global(operator_config)
        example_inputs = (torch.randn(2, 2),)
        m = M().eval()
        return self._quantize(m, quantizer, example_inputs)

    def test_fold_quantize(self):
        """Test to make sure the quantized model gets quantized weight (quantize_per_tensor op is folded)"""
        m = self._get_pt2e_quantized_linear()
        node_occurrence = {
            # quantize op for weight node is folded
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 3,
        }
        self.checkGraphModuleNodes(m, expected_node_occurrence=node_occurrence)

    def test_fold_quantize_per_channel(self):
        """Test to make sure the quantized model gets quantized weight (quantize_per_channel op is folded)"""
        m = self._get_pt2e_quantized_linear(is_per_channel=True)
        node_occurrence = {
            # quantize op for weight node is folded
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_channel.default
            ): 1,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 2,
        }
        self.checkGraphModuleNodes(m, expected_node_occurrence=node_occurrence)

    def test_dont_fold_other_constant(self):
        """Make sure the constant propagation does not apply to things unrelated to
        quantization
        """

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)
                self.dont_fold_me = torch.nn.Parameter(torch.randn(2, 2))

            def forward(self, x):
                t = self.dont_fold_me.t()
                return self.linear(x) + t

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(is_per_channel=False)
        # only quantize linear, so add is not quantized and the constant Tensor
        # should not be folded
        quantizer.set_module_type(torch.nn.Linear, operator_config)
        example_inputs = (torch.randn(2, 2),)
        m = M().eval()
        m = self._quantize(m, quantizer, example_inputs)
        node_occurrence = {
            # quantize op for weight node is folded
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 3,
            # transpose op not folded
            ns.call_function(torch.ops.aten.t.default): 1,
        }
        self.checkGraphModuleNodes(m, expected_node_occurrence=node_occurrence)

    def test_fold_all_ops_before_quantize(self):
        """Test folding all ops that's before quantized operator:
        Before:
            get_attr(weight) -> transpose -> quantize -> dequantize
        After:
            get_attr(folded_weight) -> dequantize
        """

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.randn(2, 2)

            def forward(self, x):
                t = self.weight.t()
                return torch.nn.functional.linear(x, t)

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(is_per_channel=False)
        quantizer.set_global(operator_config)
        example_inputs = (torch.randn(2, 2),)
        m = M().eval()
        m = self._quantize(m, quantizer, example_inputs)
        node_occurrence = {
            # quantize op for weight node is folded
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 3,
        }
        self.checkGraphModuleNodes(m, expected_node_occurrence=node_occurrence)

    def test_constant_prop_preserve_metadata(self):
        """Test to make sure the get_attr node for const propagated weight Tensor gets the correct
        metadata (from original get_attr node from weight)
        """

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.linear(x)

        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config()
        quantizer.set_global(operator_config)
        example_inputs = (torch.randn(2, 2),)
        m = M().eval()
        m = torch.export.export(m, example_inputs, strict=True).module()
        weight_meta = None
        for n in m.graph.nodes:
            if (
                n.op == "get_attr"
                and next(iter(n.users)).target == torch.ops.aten.linear.default
            ):
                weight_meta = n.meta
                break
        assert weight_meta is not None, "Expect to find metadata for weight node"

        m = prepare_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)

        for n in m.graph.nodes:
            if n.op == "get_attr" and "frozen_param" in n.target:
                for key in n.meta:
                    if key != FROM_NODE_KEY:
                        self.assertEqual(n.meta[key], weight_meta[key])

    def test_constant_folding_pass(self):
        from torchao.quantization import (
            MappingType,
            PerGroup,
            PerToken,
        )
        from torchao.quantization.pt2e._affine_quantization import (
            AffineQuantizedMinMaxObserver,
        )
        from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
        from torchao.quantization.pt2e.quantizer import (
            QuantizationAnnotation,
            QuantizationSpec,
            Quantizer,
        )

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.linear.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, torch.fx.Node)
                        weight = node.args[1]
                        assert isinstance(weight, torch.fx.Node)

                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=None,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=AffineQuantizedMinMaxObserver.with_args(
                                # TODO: maybe align the arg name here
                                target_dtype=torch.uint8,
                                mapping_type=MappingType.SYMMETRIC,
                                granularity=PerToken(),
                            ),
                        )

                        weight_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=None,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=AffineQuantizedMinMaxObserver.with_args(
                                target_dtype=torch.uint8,
                                mapping_type=MappingType.SYMMETRIC,
                                granularity=PerGroup(group_size=128),
                            ),
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                            },
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(128, 20)

            def forward(self, x):
                return self.linear(x)

        example_inputs = (torch.randn(5, 128),)
        model = M()
        quantizer = BackendAQuantizer()
        m = torch.export.export(model.eval(), example_inputs, strict=True).module()
        m = prepare_pt2e(m, quantizer)
        # Calibration
        m(*example_inputs)
        # Get the quantized model
        m_fold = copy.deepcopy(m)
        m_fold = convert_pt2e(m_fold, fold_quantize=True)

        # If fold, check the graph only contains frozed params and no linear_weight
        FileCheck().check("_frozen_param0").check_not("linear_weight").run(m_fold.code)

        m_not_fold = copy.deepcopy(m)
        m_not_fold = convert_pt2e(m_not_fold, fold_quantize=False)

        # If not fold, check the graph doesn't contain frozed params and contain linear_weight
        FileCheck().check_not("_frozen_param0").check("linear_weight").run(
            m_not_fold.code
        )

    def test_save_load(self):
        """Test save/load a quantized model"""
        m = self._get_pt2e_quantized_linear()
        example_inputs = (torch.randn(2, 2),)
        ref_res = m(*example_inputs)

        with TemporaryFileName() as fname:
            # serialization
            quantized_ep = torch.export.export(m, example_inputs, strict=True)
            torch.export.save(quantized_ep, fname)
            # deserialization
            loaded_ep = torch.export.load(fname)
            loaded_quantized_model = loaded_ep.module()
            res = loaded_quantized_model(*example_inputs)
            self.assertEqual(ref_res, res)

    def test_composable_quantizer_throw(self):
        class BadQuantizer(Quantizer):
            def annotate(self, gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for n in gm.graph.nodes:
                    n.meta["quantization_annotation"] = None

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        quantizer = XNNPACKQuantizer()
        quantization_config = get_symmetric_quantization_config(is_per_channel=True)
        quantizer.set_global(quantization_config)
        bad_quantizer = BadQuantizer()
        composable_quantizer = ComposableQuantizer([quantizer, bad_quantizer])
        m_eager = TestHelperModules.ConvLinearWPermute().eval()
        example_inputs = (torch.randn(2, 3, 4, 4),)
        self.assertRaises(
            RuntimeError,
            lambda: self._test_quantizer(
                m_eager, example_inputs, composable_quantizer, {}
            ),
        )

    def test_transform_for_annotation(self):
        class TestQuantizer(Quantizer):
            def transform_for_annotation(
                self, model: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                # Make a copy of the graph to ensure that we are using the
                # return value of this function.
                graph = torch.fx.Graph()
                graph.graph_copy(model.graph, {})
                for n in graph.nodes:
                    if n.target == torch.ops.aten.add.Tensor:
                        n.target = torch.ops.aten.mul.Tensor
                model = torch.fx.GraphModule(model, graph)
                return model

            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                return model

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def forward(self, x):
                return x + 3

        m = M().eval()
        quantizer = TestQuantizer()
        example_inputs = (torch.randn(1, 2, 3, 3),)
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_pt2e(m, quantizer)
        m(*example_inputs)
        node_occurrence = {
            ns.call_function(torch.ops.aten.add.Tensor): 0,
            ns.call_function(torch.ops.aten.mul.Tensor): 1,
        }
        self.checkGraphModuleNodes(m, expected_node_occurrence=node_occurrence)

    def test_composable_quantizer_transform_for_annotation(self):
        class TestQuantizer1(Quantizer):
            def transform_for_annotation(
                self, model: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                for n in model.graph.nodes:
                    if n.target == torch.ops.aten.add.Tensor:
                        n.target = torch.ops.aten.mul.Tensor
                return model

            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                return model

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class TestQuantizer2(Quantizer):
            def transform_for_annotation(
                self, model: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                for n in model.graph.nodes:
                    if n.target == torch.ops.aten.sub.Tensor:
                        n.target = torch.ops.aten.div.Tensor
                return model

            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                return model

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def forward(self, x, y, z):
                return x + y - z

        m = M().eval()
        quantizer = ComposableQuantizer([TestQuantizer1(), TestQuantizer2()])
        example_inputs = (
            torch.randn(1, 2, 3, 3),
            torch.randn(1, 2, 3, 3),
            torch.randn(1, 2, 3, 3),
        )
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_pt2e(m, quantizer)
        m(*example_inputs)
        node_occurrence = {
            ns.call_function(torch.ops.aten.add.Tensor): 0,
            ns.call_function(torch.ops.aten.sub.Tensor): 0,
            ns.call_function(torch.ops.aten.mul.Tensor): 1,
            ns.call_function(torch.ops.aten.div.Tensor): 1,
        }
        self.checkGraphModuleNodes(m, expected_node_occurrence=node_occurrence)

    def test_embedding_quantizer(self):
        m_eager = TestHelperModules.EmbeddingModule().eval()
        indices = torch.tensor(
            [
                9,
                6,
                5,
                7,
                8,
                8,
                9,
                2,
                8,
                6,
                6,
                9,
                1,
                6,
                8,
                8,
                3,
                2,
                3,
                6,
                3,
                6,
                5,
                7,
                0,
                8,
                4,
                6,
                5,
                8,
                2,
                3,
            ]
        )
        example_inputs = (indices,)

        quantizer = EmbeddingQuantizer()
        node_occurrence = {
            # note: quantize op for weights are const propagated
            torch.ops.quantized_decomposed.quantize_per_channel.default: 0,
            torch.ops.quantized_decomposed.dequantize_per_channel.default: 1,
        }
        node_list = [
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
            torch.ops.aten.embedding.default,
        ]
        # Compare against short term workflow
        # cannot compare against fx quant because of the numerical differences coming
        # from quantize and dequantize ops
        qconfig = default_per_channel_symmetric_qnnpack_qconfig
        qconfig_mapping = QConfigMapping().set_global(qconfig)
        qconfig_mapping = qconfig_mapping.set_object_type(
            torch.nn.Embedding, torch.ao.quantization.float_qparams_weight_only_qconfig
        )
        self._test_quantizer(
            m_eager,
            example_inputs,
            quantizer,
            node_occurrence,
            node_list,
            True,
            qconfig_mapping,
        )

    def test_composable_quantizer_linear_conv(self):
        dynamic_quantizer = XNNPACKQuantizer()
        quantization_config_dynamic = get_symmetric_quantization_config(
            is_per_channel=False, is_dynamic=True
        )
        dynamic_quantizer.set_global(quantization_config_dynamic)
        static_quantizer = XNNPACKQuantizer()
        quantization_config = get_symmetric_quantization_config(is_per_channel=True)
        static_quantizer.set_global(quantization_config)
        # Note that dynamic quantization must be applied first here.
        # this is because static quantizer also quantizes linear with static qspec
        # and if we apply static_quantizer first then dynamic_quantizer cannot be applied
        composable_quantizer = ComposableQuantizer(
            [dynamic_quantizer, static_quantizer]
        )
        m_eager = TestHelperModules.ConvLinearWPermute().eval()

        node_occurrence = {
            torch.ops.quantized_decomposed.quantize_per_tensor.tensor: 1,
            torch.ops.quantized_decomposed.dequantize_per_tensor.tensor: 1,
            # note: quantize op for weights are const propagated
            torch.ops.quantized_decomposed.quantize_per_tensor.default: 3,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default: 4,
            # note: quantize op for weights are const propagated
            torch.ops.quantized_decomposed.quantize_per_channel.default: 0,
            torch.ops.quantized_decomposed.dequantize_per_channel.default: 1,
        }
        act_affine_quant_obs = observer.PlaceholderObserver.with_args(
            dtype=torch.qint8,
            qscheme=torch.per_tensor_affine,
            quant_min=-128,
            quant_max=127,
            eps=2**-12,
            is_dynamic=True,
        )
        dynamic_qconfig = QConfig(
            activation=act_affine_quant_obs,
            weight=weight_observer_range_neg_127_to_127,
        )
        # Test with 2d inputs
        example_inputs = (torch.randn(2, 3, 4, 4),)
        qconfig = default_per_channel_symmetric_qnnpack_qconfig
        qconfig_mapping = QConfigMapping().set_global(qconfig)
        qconfig_mapping.set_object_type(torch.nn.Linear, dynamic_qconfig)
        # Had to turn off check against fx because fx quant workflow does not seem
        # to propagate observers for permute node for this model.
        # Suprisingly it does propagate it for EmbeddingConvLinearModule
        # TODO: Figure out the right behavior for propagation
        self._test_quantizer(
            m_eager,
            example_inputs,
            composable_quantizer,
            node_occurrence,
            [],
            False,
            qconfig_mapping,
        )

    def test_embedding_conv_linear_quantization(self):
        m_eager = TestHelperModules.EmbeddingConvLinearModule().eval()
        indices = torch.tensor(
            [
                9,
                6,
                5,
                7,
                8,
                8,
                9,
                2,
                8,
                6,
                6,
                9,
                1,
                6,
                8,
                8,
                3,
                2,
                3,
                6,
                3,
                6,
                5,
                7,
                0,
                8,
                4,
                6,
                5,
                8,
                2,
                3,
            ]
        )
        indices = torch.unsqueeze(indices, 0)
        example_inputs = (indices,)

        embedding_quantizer = EmbeddingQuantizer()
        dynamic_quantizer = XNNPACKQuantizer()
        quantization_config_dynamic = get_symmetric_quantization_config(
            is_per_channel=True, is_dynamic=True
        )
        dynamic_quantizer.set_global(quantization_config_dynamic)
        static_quantizer = XNNPACKQuantizer()
        quantization_config = get_symmetric_quantization_config(is_per_channel=True)
        static_quantizer.set_global(quantization_config)
        composed_quantizer = ComposableQuantizer(
            [embedding_quantizer, dynamic_quantizer, static_quantizer]
        )

        act_affine_quant_obs = torch.ao.quantization.PlaceholderObserver.with_args(
            dtype=torch.qint8,
            qscheme=torch.per_tensor_affine,
            quant_min=-128,
            quant_max=127,
            eps=2**-12,
            is_dynamic=True,
        )
        dynamic_qconfig = QConfig(
            activation=act_affine_quant_obs,
            weight=per_channel_weight_observer_range_neg_127_to_127,
        )
        qconfig = default_per_channel_symmetric_qnnpack_qconfig
        qconfig_mapping = QConfigMapping().set_global(qconfig)
        qconfig_mapping.set_object_type(torch.nn.Linear, dynamic_qconfig)
        qconfig_mapping = qconfig_mapping.set_object_type(
            torch.nn.Embedding, torch.ao.quantization.float_qparams_weight_only_qconfig
        )

        node_occurrence = {
            torch.ops.quantized_decomposed.quantize_per_tensor.default: 4,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default: 4,
            torch.ops.quantized_decomposed.quantize_per_tensor.tensor: 1,
            torch.ops.quantized_decomposed.dequantize_per_tensor.tensor: 1,
            # note: quantize op for weights are const propagated
            torch.ops.quantized_decomposed.quantize_per_channel.default: 0,
            torch.ops.quantized_decomposed.dequantize_per_channel.default: 3,
        }
        self._test_quantizer(
            m_eager,
            example_inputs,
            composed_quantizer,
            node_occurrence,
            [],
            True,
            qconfig_mapping,
        )

    def _get_node(self, m: torch.fx.GraphModule, target: torch._ops.OpOverload):
        """
        Return the first node matching the specified target, throwing an exception
        if no such batch norm node is found.
        """
        for n in m.graph.nodes:
            if n.target == target:
                return n
        raise ValueError("Did not find node with target ", target)

    def _test_move_exported_model_dropout(self, inplace: bool):
        """
        Test switching dropout behavior between train and eval modes using
        `move_exported_model_to_eval` and `move_exported_model_to_train` APIs.
        """

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.dropout = torch.nn.Dropout(0.5, inplace=inplace)

            def forward(self, x):
                return self.dropout(x)

        example_inputs = (torch.randn(1),)
        m = M().train()
        m = torch.export.export(m, example_inputs, strict=True).module()
        if inplace:
            target = torch.ops.aten.dropout_.default
        else:
            target = torch.ops.aten.dropout.default

        # Assert that dropout op exists and is in train mode
        dropout_node = self._get_node(m, target)
        self.assertTrue(dropout_node is not None)
        self.assertTrue(dropout_node.args[2])

        # Move to eval
        torchao.quantization.pt2e.move_exported_model_to_eval(m)

        # Assert that dropout op is now in eval mode
        dropout_node = self._get_node(m, target)
        self.assertTrue(dropout_node is not None)
        self.assertTrue(not dropout_node.args[2])

        # Move back to train
        torchao.quantization.pt2e.move_exported_model_to_train(m)

        # Assert that dropout op is now in train mode again
        dropout_node = self._get_node(m, target)
        self.assertTrue(dropout_node is not None)
        self.assertTrue(dropout_node.args[2])

    def test_move_exported_model_dropout(self):
        self._test_move_exported_model_dropout(inplace=False)

    def test_move_exported_model_dropout_inplace(self):
        self._test_move_exported_model_dropout(inplace=True)

    def _get_bn_train_eval_ops(self):
        return (
            torch.ops.aten.batch_norm.default,
            torch.ops.aten.batch_norm.default,
        )

    @parametrize("device", DEVICE_LIST)
    def test_move_exported_model_bn(self, device):
        """
        Test switching batch_norm behavior between train and eval modes using
        `move_exported_model_to_eval` and `move_exported_model_to_train` APIs.
        """

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(3)

            def forward(self, x):
                return self.bn(x)

        if TEST_CUDA or TEST_HPU or TEST_XPU:
            m = M().train().to(device)
            example_inputs = (torch.randn((1, 3, 3, 3), device=device),)

        else:
            m = M().train()
            example_inputs = (torch.randn(1, 3, 3, 3),)
        bn_train_op, bn_eval_op = self._get_bn_train_eval_ops()
        m = torch.export.export(m, example_inputs, strict=True).module()

        # Assert that batch norm op exists and is in train mode
        bn_node = self._get_node(m, bn_train_op)
        self.assertTrue(bn_node is not None)
        self.assertTrue(bn_node.args[5])

        # Move to eval
        torchao.quantization.pt2e.move_exported_model_to_eval(m)

        # Assert that batch norm op is now in eval mode
        bn_node = self._get_node(m, bn_eval_op)
        self.assertTrue(bn_node is not None)
        self.assertFalse(bn_node.args[5])

        # Move to train
        torchao.quantization.pt2e.move_exported_model_to_train(m)

        # Assert that batch norm op is now in train mode again
        bn_node = self._get_node(m, bn_train_op)
        self.assertTrue(bn_node is not None)
        self.assertTrue(bn_node.args[5])

    @parametrize("device", DEVICE_LIST)
    def test_move_exported_model_bn_preserves_momentum_and_eps(self, device):
        """
        Test that switching batch_norm between train and eval preserves custom
        momentum and eps values and matches eager outputs.
        """

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(3, eps=1e-3, momentum=0.3)
                self.bn.running_var = torch.full((3,), 1e-4)

            def forward(self, x):
                return self.bn(x)

        if TEST_CUDA or TEST_HPU or TEST_XPU:
            eager = M().train().to(device)
            example_inputs = (torch.randn((1, 3, 3, 3), device=device),)
        else:
            eager = M().train()
            example_inputs = (torch.randn(1, 3, 3, 3),)

        bn_train_op, bn_eval_op = self._get_bn_train_eval_ops()
        m = torch.export.export(eager, example_inputs, strict=True).module()

        # Train -> eval: verify custom eps is preserved across a real mode flip
        torchao.quantization.pt2e.move_exported_model_to_eval(m)
        bn_node = self._get_node(m, bn_eval_op)
        self.assertFalse(bn_node.args[5])
        self.assertEqual(bn_node.args[6], 0.3)
        self.assertEqual(bn_node.args[7], 1e-3)
        eager.eval()
        with torch.no_grad():
            self.assertEqual(m(*example_inputs), eager(*example_inputs))

        # Eval -> train: verify custom momentum updates running_mean
        torchao.quantization.pt2e.move_exported_model_to_train(m)
        bn_node = self._get_node(m, bn_train_op)
        self.assertTrue(bn_node.args[5])
        self.assertEqual(bn_node.args[6], 0.3)
        self.assertEqual(bn_node.args[7], 1e-3)
        eager.train()
        with torch.no_grad():
            m(*example_inputs)
            eager(*example_inputs)
        self.assertEqual(m.state_dict()["bn.running_mean"], eager.bn.running_mean)

    def test_disallow_eval_train(self):
        m = TestHelperModules.ConvWithBNRelu(relu=True)
        example_inputs = (torch.rand(3, 3, 5, 5),)

        # Before export: this is OK
        m.eval()
        m.train()

        # After export: this is not OK
        m = torch.export.export(m, example_inputs, strict=True).module()
        with self.assertRaises(NotImplementedError):
            m.eval()
        with self.assertRaises(NotImplementedError):
            m.train()

        # After prepare: still not OK
        quantizer = XNNPACKQuantizer()
        m = prepare_qat_pt2e(m, quantizer)
        with self.assertRaises(NotImplementedError):
            m.eval()
        with self.assertRaises(NotImplementedError):
            m.train()

        # After convert: still not OK
        m = convert_pt2e(m)
        with self.assertRaises(NotImplementedError):
            m.eval()
        with self.assertRaises(NotImplementedError):
            m.train()

    def test_allow_exported_model_train_eval(self):
        if TEST_HPU:
            unittest.SkipTest("test doesn't currently work with HPU")

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(3)
                self.dropout = torch.nn.Dropout(0.5)

            def forward(self, x):
                x = self.bn(x)
                x = self.dropout(x)
                return x

        if TEST_CUDA or TEST_XPU:
            device = get_current_accelerator_device()
            m = M().train().to(device)
            # Citrine C3: create the tensor directly on the target device.
            example_inputs = (torch.randn(1, 3, 3, 3, device=device),)
        else:
            m = M().train()
            example_inputs = (torch.randn(1, 3, 3, 3),)
        bn_train_op, bn_eval_op = self._get_bn_train_eval_ops()
        m = torch.export.export(m, example_inputs, strict=True).module()

        def _assert_ops_are_correct(m: torch.fx.GraphModule, train: bool):
            targets = [n.target for n in m.graph.nodes]
            bn_op = bn_train_op if train else bn_eval_op
            bn_node = self._get_node(m, bn_op)
            self.assertTrue(bn_node is not None)
            if TEST_CUDA or TEST_XPU:
                self.assertEqual(bn_node.args[5], train)
            dropout_node = self._get_node(m, torch.ops.aten.dropout.default)
            self.assertEqual(dropout_node.args[2], train)

        # Before wrapping: this is not OK
        with self.assertRaises(NotImplementedError):
            m.eval()
        with self.assertRaises(NotImplementedError):
            m.train()

        # After wrapping: does not error and swaps the ops accordingly
        torchao.quantization.pt2e.allow_exported_model_train_eval(m)
        m.eval()
        _assert_ops_are_correct(m, train=False)
        m.train()
        _assert_ops_are_correct(m, train=True)

        # After prepare but before wrapping: this is not OK
        quantizer = XNNPACKQuantizer()
        m = prepare_qat_pt2e(m, quantizer)
        with self.assertRaises(NotImplementedError):
            m.eval()
        with self.assertRaises(NotImplementedError):
            m.train()

        # After prepare and after wrapping: does not error and swaps the ops accordingly
        torchao.quantization.pt2e.allow_exported_model_train_eval(m)
        m.eval()
        _assert_ops_are_correct(m, train=False)
        m.train()
        _assert_ops_are_correct(m, train=True)

        # After convert but before wrapping: this is not OK
        m = convert_pt2e(m, fold_quantize=True)
        with self.assertRaises(NotImplementedError):
            m.eval()
        with self.assertRaises(NotImplementedError):
            m.train()

        # After convert and after wrapping: does not error and swaps the ops accordingly
        torchao.quantization.pt2e.allow_exported_model_train_eval(m)
        m.eval()
        _assert_ops_are_correct(m, train=False)
        m.train()
        _assert_ops_are_correct(m, train=True)

    def test_allow_exported_model_train_eval_idempotent(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(3)

            def forward(self, x):
                x = self.bn(x)
                return x

        m = M().train()
        example_inputs = (torch.randn(1, 3, 3, 3),)
        m = torch.export.export(m, example_inputs, strict=True).module()
        torchao.quantization.pt2e.allow_exported_model_train_eval(m)

        # Mock m.recompile() to count how many times it's been called
        m._recompile_count = 0

        def _fake_recompile():
            m._recompile_count += 1

        m.recompile = _fake_recompile

        # First train after export should always recompile
        m.train()
        self.assertNotEqual(m._recompile_count, 0)
        count1 = m._recompile_count

        # Train -> train should not recompile
        m.train()
        self.assertEqual(m._recompile_count, count1)

        # Train -> eval should recompile
        m.eval()
        self.assertNotEqual(m._recompile_count, count1)
        count2 = m._recompile_count

        # Eval -> eval should not recompile
        m.eval()
        self.assertEqual(m._recompile_count, count2)

    def test_model_is_exported(self):
        m = TestHelperModules.ConvWithBNRelu(relu=True)
        example_inputs = (torch.rand(3, 3, 5, 5),)
        exported_gm = torch.export.export(m, example_inputs, strict=True).module()
        fx_traced_gm = torch.fx.symbolic_trace(m, example_inputs)
        self.assertTrue(
            torchao.quantization.pt2e.export_utils.model_is_exported(exported_gm)
        )
        self.assertFalse(
            torchao.quantization.pt2e.export_utils.model_is_exported(fx_traced_gm)
        )
        self.assertFalse(torchao.quantization.pt2e.export_utils.model_is_exported(m))

    def test_reentrant(self):
        """Test we can safely call quantization apis multiple times"""
        m = TestHelperModules.ConvBnReLU2dAndLinearReLU()
        example_inputs = (torch.randn(3, 3, 10, 10),)

        quantizer = XNNPACKQuantizer().set_global(
            get_symmetric_quantization_config(is_per_channel=True, is_qat=True)
        )
        m.conv_bn_relu = torch.export.export(
            m.conv_bn_relu, example_inputs, strict=True
        ).module()
        m.conv_bn_relu = prepare_qat_pt2e(m.conv_bn_relu, quantizer)
        m(*example_inputs)
        m.conv_bn_relu = convert_pt2e(m.conv_bn_relu)

        quantizer = XNNPACKQuantizer().set_module_type(
            torch.nn.Linear, get_symmetric_quantization_config(is_per_channel=False)
        )
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_pt2e(m, quantizer)
        m = convert_pt2e(m)

        node_occurrence = {
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 4,
            # one for weight
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 5,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_channel.default
            ): 1,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.conv2d.default),
            ns.call_function(torch.ops.aten.relu.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(torch.ops.aten.linear.default),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m, expected_node_occurrence=node_occurrence, expected_node_list=node_list
        )

    def test_groupwise_per_channel_quant(self):
        m = TestHelperModules.GroupwiseConv2d()
        quantizer = XNNPACKQuantizer()
        operator_config = get_symmetric_quantization_config(is_per_channel=True)
        quantizer.set_global(operator_config)
        example_inputs = m.example_inputs()
        m = self._quantize(m, quantizer, example_inputs)
        # make sure it runs
        m(*example_inputs)

    def test_observer_callback(self):
        from torch.library import custom_op

        @custom_op("test_int4::quantize_per_tensor_int4", mutates_args=())
        def quantize_per_tensor_int4(
            input: torch.Tensor,
            scale: float,
            zero_point: int,
        ) -> torch.Tensor:
            inv_scale = 1.0 / scale
            return (
                torch.clamp(torch.round(input * inv_scale) + zero_point, 0, 15)
                .to(torch.uint8)
                .view(torch.bits8)
            )

        @custom_op("test_int4::dequantize_per_tensor_int4", mutates_args=())
        def dequantize_per_tensor_int4(
            input: torch.Tensor,
            scale: float,
            zero_point: int,
        ) -> torch.Tensor:
            return (input.view(torch.uint8).to(torch.float32) - zero_point) * scale

        from torchao.quantization.pt2e.observer import ObserverBase

        class Int4Observer(ObserverBase):
            def __init__(self, *args, **kwargs):
                # just faking a dtype here
                super().__init__(dtype=torch.int8)

            def forward(self, x):
                return x

            def calculate_qparams(self, **kwargs):
                pass

            def convert(self, model: torch.fx.GraphModule, observer_node: Node):
                with model.graph.inserting_before(observer_node):
                    q_node = model.graph.call_function(
                        torch.ops.test_int4.quantize_per_tensor_int4,
                        (observer_node.args[0], 1.0, 0),
                        {},
                    )
                    dq_node = model.graph.call_function(
                        torch.ops.test_int4.dequantize_per_tensor_int4,
                        (q_node, 1.0, 0),
                        {},
                    )
                    observer_node.replace_all_uses_with(dq_node)
                    model.graph.erase_node(observer_node)

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.add.Tensor
                    ):
                        input_act0 = node.args[0]
                        assert isinstance(input_act0, Node)
                        input_act1 = node.args[1]
                        assert isinstance(input_act1, Node)

                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=torch.per_tensor_affine,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=Int4Observer,
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act0: act_qspec,
                                input_act1: act_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def forward(self, x1, x2):
                return x1 + x2

        example_inputs = (
            torch.randn(1, 3, 5, 5),
            torch.randn(1, 3, 5, 5),
        )
        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            torch.ops.test_int4.quantize_per_tensor_int4: 3,
            torch.ops.test_int4.dequantize_per_tensor_int4: 3,
        }
        node_list = [
            torch.ops.test_int4.dequantize_per_tensor_int4,
            torch.ops.test_int4.dequantize_per_tensor_int4,
            torch.ops.aten.add.Tensor,
            torch.ops.test_int4.quantize_per_tensor_int4,
        ]
        self._test_quantizer(
            M().eval(),
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
        )

    def test_speed(self):
        import time

        def dynamic_quantize_pt2e(model, example_inputs):
            torch._dynamo.reset()
            model = torch.export.export(model, example_inputs, strict=True).module()
            # Per channel quantization for weight
            # Dynamic quantization for activation
            # Please read a detail: https://fburl.com/code/30zds51q
            embedding_quantizer = EmbeddingQuantizer()
            dynamic_quantizer = XNNPACKQuantizer()
            operator_config_dynamic = get_symmetric_quantization_config(
                is_per_channel=True, is_dynamic=True
            )
            dynamic_quantizer.set_global(operator_config_dynamic)
            composed_quantizer = ComposableQuantizer(
                [embedding_quantizer, dynamic_quantizer]
            )
            prev = time.time()
            model = prepare_qat_pt2e(model, composed_quantizer)
            cur = time.time()
            # print("prepare time:", cur - prev)
            # Without Calibraiton, scale/zero value will have an initialized value of 1.0
            # Per channel quantization needs a proper scale/zero shape/value to work properly.
            # So we need to run calibration before converting to quantized model.
            model(*example_inputs)
            prev = time.time()
            model = convert_pt2e(model)
            cur = time.time()
            # uncomment to see the time
            # print("convert time:", cur - prev)
            return model

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x):
                return self.linear(x)

        m = M().eval()
        example_inputs = (torch.randn(5, 5),)
        _ = dynamic_quantize_pt2e(m, example_inputs)

    def test_conv_transpose_bn_relu(self):
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                int8_qspec = QuantizationSpec(
                    dtype=torch.int8,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_symmetric,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_weight_observer,
                )
                quantization_config = QuantizationConfig(
                    input_activation=int8_qspec,
                    weight=int8_qspec,
                    bias=None,
                    output_activation=int8_qspec,
                )
                # conv_transpose + bn is fused automatically in PTQ (not configurable)
                # so we just need to annotate conv_transpose + relu for conv_transpose + bn + relu
                # pattern
                OP_TO_ANNOTATOR["conv_transpose_relu"](model, quantization_config)

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        example_inputs = (torch.randn(1, 3, 5, 5),)
        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            torch.ops.quantized_decomposed.quantize_per_tensor.default: 2,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default: 3,
        }
        node_list = [
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.aten.conv_transpose2d.input,
            torch.ops.aten.relu.default,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        ]
        self._test_quantizer(
            TestHelperModules.ConvTWithBNRelu(relu=True, bn=True),
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
        )

    def test_conv3d_bn_relu(self):
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = QuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                weight_qspec = QuantizationSpec(
                    dtype=torch.int8,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_weight_observer,
                )
                bias_qspec = QuantizationSpec(
                    dtype=torch.float32,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                )
                # conv_transpose + bn is fused automatically in PTQ (not configurable)
                # so we just need to annotate conv + relu for conv + bn + relu
                # pattern
                for n in model.graph.nodes:
                    if (
                        n.op != "call_function"
                        or n.target != torch.ops.aten.relu.default
                    ):
                        continue
                    relu_node = n
                    n = n.args[0]
                    if (
                        n.op != "call_function"
                        and n.target != torch.ops.aten.conv3d.input
                    ):
                        continue
                    conv_t_node = n
                    input_act = conv_t_node.args[0]
                    weight = conv_t_node.args[1]
                    bias = conv_t_node.args[2]
                    conv_t_node.meta["quantization_annotation"] = (
                        QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            _annotated=True,
                        )
                    )
                    relu_node.meta["quantization_annotation"] = QuantizationAnnotation(
                        output_qspec=act_qspec,
                        _annotated=True,
                    )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv3d(2, 2, 3, padding=1)
                self.bn = torch.nn.BatchNorm3d(2)

            def forward(self, x):
                return torch.nn.functional.relu(self.bn(self.conv(x)))

        example_inputs = (torch.randn(1, 2, 2, 5, 5),)
        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            torch.ops.quantized_decomposed.quantize_per_tensor.default: 2,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default: 3,
        }
        node_list = [
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.aten.conv3d.default,
            torch.ops.aten.relu.default,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        ]
        model = M().eval()
        self._test_quantizer(
            model,
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
        )

    def test_conv_transpose3d_bn_relu(self):
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = QuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                weight_qspec = QuantizationSpec(
                    dtype=torch.int8,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_weight_observer,
                )
                bias_qspec = QuantizationSpec(
                    dtype=torch.float32,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                )
                # conv_transpose + bn is fused automatically in PTQ (not configurable)
                # so we just need to annotate conv_transpose + relu for conv_transpose + bn + relu
                # pattern
                for n in model.graph.nodes:
                    if (
                        n.op != "call_function"
                        or n.target != torch.ops.aten.relu.default
                    ):
                        continue
                    relu_node = n
                    n = n.args[0]
                    if (
                        n.op != "call_function"
                        and n.target != torch.ops.aten.conv_transposed3d.input
                    ):
                        continue
                    conv_t_node = n
                    input_act = conv_t_node.args[0]
                    weight = conv_t_node.args[1]
                    bias = conv_t_node.args[2]
                    conv_t_node.meta["quantization_annotation"] = (
                        QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                                bias: bias_qspec,
                            },
                            _annotated=True,
                        )
                    )
                    relu_node.meta["quantization_annotation"] = QuantizationAnnotation(
                        output_qspec=act_qspec,
                        _annotated=True,
                    )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv_t = torch.nn.ConvTranspose3d(2, 2, 3, padding=1)
                self.bn = torch.nn.BatchNorm3d(2)

            def forward(self, x):
                return torch.nn.functional.relu(self.bn(self.conv_t(x)))

        example_inputs = (torch.randn(1, 2, 2, 5, 5),)
        node_occurrence = {
            # two for input of the first conv, one for output for the first conv
            torch.ops.quantized_decomposed.quantize_per_tensor.default: 2,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default: 3,
        }
        node_list = [
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            torch.ops.aten.conv_transpose3d.input,
            torch.ops.aten.relu.default,
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
        ]
        model = M().eval()
        self._test_quantizer(
            model,
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
        )

    def test_conv_padding_bn_relu(self):
        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = QuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                weight_qspec = QuantizationSpec(
                    dtype=torch.int8,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_weight_observer,
                )
                bias_qspec = QuantizationSpec(
                    dtype=torch.float32,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.PlaceholderObserver,
                )

                for n in model.graph.nodes:
                    if (
                        n.op != "call_function"
                        or n.target != torch.ops.aten.relu.default
                    ):
                        continue
                    relu_node = n
                    n = n.args[0]

                    # Check for any of the conv operations
                    conv_ops = [
                        torch.ops.aten.conv1d.padding,
                        torch.ops.aten.conv2d.padding,
                        torch.ops.aten.conv3d.padding,
                    ]
                    if n.op != "call_function" or n.target not in conv_ops:
                        continue

                    conv_node = n
                    input_act = conv_node.args[0]
                    weight = conv_node.args[1]
                    bias = conv_node.args[2]
                    conv_node.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map={
                            input_act: act_qspec,
                            weight: weight_qspec,
                            bias: bias_qspec,
                        },
                        _annotated=True,
                    )
                    relu_node.meta["quantization_annotation"] = QuantizationAnnotation(
                        output_qspec=act_qspec,
                        _annotated=True,
                    )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        # Test cases for Conv1d, Conv2d, Conv3d
        test_cases = [
            {
                "conv_type": torch.nn.Conv1d,
                "bn_type": torch.nn.BatchNorm1d,
                "example_input": (torch.randn(1, 3, 5),),
                "conv_op": torch.ops.aten.conv1d.padding,
            },
            {
                "conv_type": torch.nn.Conv2d,
                "bn_type": torch.nn.BatchNorm2d,
                "example_input": (torch.randn(1, 3, 5, 5),),
                "conv_op": torch.ops.aten.conv2d.padding,
            },
            {
                "conv_type": torch.nn.Conv3d,
                "bn_type": torch.nn.BatchNorm3d,
                "example_input": (torch.randn(1, 3, 5, 5, 5),),
                "conv_op": torch.ops.aten.conv3d.padding,
            },
        ]

        for test_case in test_cases:
            with self.subTest(conv_type=test_case["conv_type"].__name__):

                class M(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.conv = test_case["conv_type"](3, 3, 3, padding="same")
                        self.bn = test_case["bn_type"](3)

                    def forward(self, x):
                        return torch.nn.functional.relu(self.bn(self.conv(x)))

                node_occurrence = {
                    torch.ops.quantized_decomposed.quantize_per_tensor.default: 2,
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default: 3,
                }
                node_list = [
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default,
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default,
                    test_case["conv_op"],
                    torch.ops.aten.relu.default,
                    torch.ops.quantized_decomposed.quantize_per_tensor.default,
                ]

                model = M().eval()
                self._test_quantizer(
                    model,
                    test_case["example_input"],
                    BackendAQuantizer(),
                    node_occurrence,
                    node_list,
                )

    def test_multi_users_without_output_observer(self):
        """
        Test the case in which a node is used by multiple users,
        and had its output observer removed.
        """

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 3)

            def forward(self, x):
                x = self.conv(x)
                return x, x + 1

        example_inputs = (torch.randn(1, 3, 5, 5),)
        m = M()
        m = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = XNNPACKQuantizer().set_global(
            get_symmetric_quantization_config(),
        )
        m = prepare_pt2e(m, quantizer)
        m(*example_inputs)

        # Remove output observer
        observer_to_remove = None
        for n in m.graph.nodes:
            if n.op == "output":
                observer_to_remove = n.args[0][0]
                assert observer_to_remove.op == "call_module"
                assert observer_to_remove.target.startswith("activation_post_process_")
                break
        assert observer_to_remove is not None
        observer_to_remove.replace_all_uses_with(observer_to_remove.args[0])
        m.graph.erase_node(observer_to_remove)
        m.recompile()

        # Convert should succeed
        m = convert_pt2e(m)
        m(*example_inputs)

    def test_prepare_obs_or_fq_callback(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                x = torch.nn.functional.max_pool2d(x, 2, 2)
                x = torch.nn.functional.pixel_shuffle(x, 2)
                return x.permute(0, 2, 3, 1)

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = QuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                for node in model.graph.nodes:
                    if node.op == "call_function" and node.target in (
                        torch.ops.aten.max_pool2d.default,
                        torch.ops.aten.permute.default,
                        torch.ops.aten.pixel_shuffle.default,
                    ):
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                node.args[0]: act_qspec,
                            },
                            output_qspec=SharedQuantizationSpec((node.args[0], node)),
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

            def prepare_obs_or_fq_callback(
                self,
                model: torch.fx.GraphModule,
                edge_or_node_to_obs_or_fq: dict[EdgeOrNode, ObserverOrFakeQuantize],
            ) -> None:
                # hard code output quant by updating entire sharing group
                output_node = next(n for n in model.graph.nodes if n.op == "output")
                output_value = output_node.args[0][0]
                old_observer = edge_or_node_to_obs_or_fq[output_value]
                sharing_group = [
                    k for k, v in edge_or_node_to_obs_or_fq.items() if v is old_observer
                ]
                new_observer = observer.FixedQParamsObserver(
                    scale=0.125,
                    zero_point=42,
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                )
                for x in sharing_group:
                    edge_or_node_to_obs_or_fq[x] = new_observer

        example_inputs = (torch.rand(1, 32, 16, 16),)
        gm = torch.export.export(Model().eval(), example_inputs, strict=True).module()
        gm = prepare_pt2e(gm, BackendAQuantizer())
        gm = convert_pt2e(gm)
        for n in gm.graph.nodes:
            if n.op == "call_function" and n.target in (
                torch.ops.quantized_decomposed.quantize_per_tensor.default,
                torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            ):
                # Entire graph share the same qspec which was overriden by FixedQParamsObserver
                self.assertEqual(n.args[1], 0.125)
                self.assertEqual(n.args[2], 42)

    def test_preserve_nn_module_stack(self):
        """Test we can preserve nn_module_stack on replaced pattern's nodes"""
        m = TestHelperModules.ConvBnReLU2dAndLinearReLU()
        example_inputs = (torch.randn(3, 3, 10, 10),)

        quantizer = XNNPACKQuantizer().set_global(
            get_symmetric_quantization_config(is_per_channel=True, is_qat=True)
        )

        def check_nn_module(node):
            self.assertTrue("nn_module_stack" in node.meta)
            self.assertTrue(
                "ConvWithBNRelu" in node.meta["nn_module_stack"]["L__self__"][1]
            )

        m.conv_bn_relu = torch.export.export(
            m.conv_bn_relu, example_inputs, strict=True
        ).module()
        for node in m.conv_bn_relu.graph.nodes:
            if node.op not in ["placeholder", "output", "get_attr"]:
                check_nn_module(node)
        m.conv_bn_relu = prepare_qat_pt2e(m.conv_bn_relu, quantizer)
        for node in m.conv_bn_relu.graph.nodes:
            if node.name == "mul":
                check_nn_module(node)

    def test_quantize_in_place_ops(self):
        class TestQuantizer(Quantizer):
            example_inputs = None

            def set_example_inputs(self, example_inputs):
                self.example_inputs = example_inputs

            def transform_for_annotation(
                self, model: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                # Make a copy of the graph to ensure that we are using the
                # return value of this function.
                ep = torch.export.export(model, self.example_inputs)
                ep = ep.run_decompositions({})
                return ep.module()

            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                act_qspec = QuantizationSpec(
                    dtype=torch.uint8,
                    quant_min=0,
                    quant_max=255,
                    qscheme=torch.per_tensor_affine,
                    is_dynamic=False,
                    observer_or_fake_quant_ctr=observer.default_observer,
                )
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.add.Tensor
                    ):
                        input_act0 = node.args[0]
                        assert isinstance(input_act0, torch.fx.Node)
                        input_act1 = node.args[1]
                        assert isinstance(input_act1, torch.fx.Node)
                        print("input_act1 is a node")
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act0: act_qspec,
                                input_act1: act_qspec,
                            },
                            output_qspec=act_qspec,
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("buf", torch.randn(1, 2, 3, 3))

            def forward(self, x):
                self.buf.add_(x)
                return self.buf

        def has_inplace_ops(graph_module: torch.fx.GraphModule) -> bool:
            return (
                len(
                    [
                        n
                        for n in graph_module.graph.nodes
                        if n.op == "call_function"
                        and n.name.endswith("_")
                        and n.name != "copy_"
                    ]
                )
                > 0
            )

        m = M().eval()
        quantizer = TestQuantizer()
        example_inputs = (torch.randn(1, 2, 3, 3),)
        quantizer.set_example_inputs(example_inputs)
        m = torch.export.export(m, example_inputs, strict=True).module()
        # Check that the model has in-place ops
        self.assertTrue(has_inplace_ops(m))
        m = prepare_pt2e(m, quantizer)
        # Check that the model no longer has in-place ops because the graph is funtionalized during annotate_to_tranform
        self.assertFalse(has_inplace_ops(m))
        m(*example_inputs)
        m = convert_pt2e(m, fold_quantize=True)
        for node in m.graph.nodes:
            if node.name == "quantize_per_tensor_default":
                # Ensure the quant node is not fused with the mutable buffer
                self.assertTrue(node.op == "call_function")

        # Verify the quantized model works
        result = m(*example_inputs)
        self.assertIsNotNone(result)

    def _test_quantize_in_place_index_put_buffers_to_mutate(
        self,
        module: torch.nn.Module,
        example_inputs: tuple[torch.Tensor, torch.Tensor],
        expected_buffers_to_mutate: dict[str, str],
    ) -> None:
        class IndexPutQuantizer(Quantizer):
            def __init__(self) -> None:
                super().__init__()
                self.qspec = QuantizationSpec(
                    dtype=torch.int8,
                    observer_or_fake_quant_ctr=observer.default_observer,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_symmetric,
                )

            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if node.op != "call_function":
                        continue
                    if node.target != torch.ops.aten.index_put_.default:
                        continue

                    dst = node.args[0]
                    value = node.args[2]
                    node.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map={
                            dst: self.qspec,
                            value: SharedQuantizationSpec((dst, node)),
                        },
                        output_qspec=SharedQuantizationSpec((dst, node)),
                        _annotated=True,
                    )
                return model

            def transform_for_annotation(
                self, model: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                return model

            def validate(self, model: torch.fx.GraphModule) -> None:
                return None

        m = module.eval()
        quantizer = IndexPutQuantizer()
        m = torch.export.export(m, example_inputs, strict=True).module()

        m = prepare_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m, fold_quantize=True)

        # Check that the named buffer is not folded
        # If it folded it will be named _frozen_param0
        self.assertTrue("buf" in dict(m.named_buffers()))

        # Downstream consumers rely on export metadata to identify mutated buffers.
        exported = torch.export.export(m, example_inputs, strict=True)
        exported = exported.run_decompositions({})
        self.assertEqual(
            exported.graph_signature.buffers_to_mutate,
            expected_buffers_to_mutate,
        )

        # Verify the quantized model works
        result = m(*example_inputs)
        self.assertIsNotNone(result)

    def test_quantize_in_place_index_put(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.zeros(4, dtype=torch.float32))

            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                updated = self.buf.index_put_((idx,), x)
                return updated.clone()

        example_inputs = (
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([1, 3], dtype=torch.int64),
        )

        self._test_quantize_in_place_index_put_buffers_to_mutate(
            M(), example_inputs, {"index_put": "buf"}
        )

    def test_quantize_in_place_index_put_view(self):
        class ViewM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.zeros(2, 4, dtype=torch.float32))

            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                row = self.buf.select(0, 0)
                updated = row.index_put_((idx,), x)
                return updated.clone()

        example_inputs = (
            torch.tensor([1.0, 2.0], dtype=torch.float32),
            torch.tensor([1, 3], dtype=torch.int64),
        )

        self._test_quantize_in_place_index_put_buffers_to_mutate(
            ViewM(), example_inputs, {"select_scatter": "buf"}
        )

    def _prepare_mutable_buffer_quantization(
        self,
        module: torch.nn.Module,
        example_inputs: tuple[torch.Tensor, torch.Tensor],
        share_observer: bool = True,
    ) -> torch.fx.GraphModule:
        class MutableBufferQuantizer(Quantizer):
            def __init__(self) -> None:
                super().__init__()
                self.qspec = QuantizationSpec(
                    dtype=torch.int8,
                    observer_or_fake_quant_ctr=observer.default_observer,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_symmetric,
                )

            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if node.op != "call_function" or node.target not in (
                        torch.ops.aten.index_put.default,
                        torch.ops.aten.index_put_.default,
                    ):
                        continue
                    buffer = node.args[0]
                    value = node.args[2]
                    assert isinstance(buffer, Node) and isinstance(value, Node)
                    node.meta["quantization_annotation"] = QuantizationAnnotation(
                        input_qspec_map={buffer: self.qspec, value: None},
                        output_qspec=(
                            SharedQuantizationSpec((buffer, node))
                            if share_observer
                            else self.qspec
                        ),
                        _annotated=True,
                    )
                return model

            def transform_for_annotation(
                self, model: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                return model

            def validate(self, model: torch.fx.GraphModule) -> None:
                return None

        exported = torch.export.export(
            module.eval(), example_inputs, strict=True
        ).module()
        prepared = prepare_pt2e(exported, MutableBufferQuantizer())
        prepared(*example_inputs)
        return prepared

    def test_fold_quantize_into_mutable_buffer_storage(self):
        initial = torch.tensor([1.0, 2.0, 3.0, 4.0])

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", initial.clone())

            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                updated = self.buf.index_put((idx,), x)
                self.buf.copy_(updated)
                return updated.clone()

        inputs = (torch.tensor([5.0, 6.0]), torch.tensor([1, 3]))
        prepared = self._prepare_mutable_buffer_quantization(M(), inputs)
        dict(prepared.named_buffers())["buf"].copy_(initial)
        converted = convert_pt2e(
            prepared,
            fold_quantize_into_mutable_buffers=True,
        )

        buffer = dict(converted.named_buffers())["buf"]
        self.assertEqual(torch.int8, buffer.dtype, msg=str(converted.graph))
        self.assertIn("buf", converted.state_dict())
        index_put = next(
            node
            for node in converted.graph.nodes
            if node.target
            in (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default)
        )
        buffer_dequant = index_put.args[0]
        self.assertIsInstance(buffer_dequant, Node)
        assert isinstance(buffer_dequant, Node)
        self.assertEqual(
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
            buffer_dequant.target,
        )
        buffer_node = buffer_dequant.args[0]
        self.assertIsInstance(buffer_node, Node)
        assert isinstance(buffer_node, Node)
        self.assertEqual("get_attr", buffer_node.op)
        self.assertEqual("buf", buffer_node.target)
        self.assertEqual(torch.int8, buffer_node.meta["val"].dtype)
        output_quant = next(
            user
            for user in index_put.users
            if user.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        )
        copy = next(
            node
            for node in converted.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        )
        self.assertIs(copy.args[1], output_quant)
        output_dequants = [
            user
            for user in output_quant.users
            if user.target
            == torch.ops.quantized_decomposed.dequantize_per_tensor.default
        ]
        self.assertEqual(1, len(output_dequants))
        self.assertEqual(
            {copy, output_dequants[0]},
            set(output_quant.users),
        )

        expected = initial.clone()
        expected.index_put_((inputs[1],), inputs[0])
        torch.testing.assert_close(converted(*inputs), expected, atol=0.03, rtol=0)

        second_inputs = (torch.tensor([2.5, 4.5]), torch.tensor([0, 2]))
        expected.index_put_((second_inputs[1],), second_inputs[0])
        torch.testing.assert_close(
            converted(*second_inputs), expected, atol=0.03, rtol=0
        )

        reexported = torch.export.export(
            converted, inputs, strict=True
        ).run_decompositions({})
        self.assertEqual(
            set(reexported.graph_signature.buffers_to_mutate.values()),
            {"buf"},
            msg=str(reexported),
        )

    def test_fold_quantize_into_mutable_buffer_storage_with_fanout(self):
        initial = torch.tensor([1.0, 2.0, 3.0, 4.0])

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", initial.clone())

            def forward(self, x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
                value = self.buf.clone()
                updated = value + x + value * factor
                self.buf.copy_(updated)
                return updated.clone()

        class FanoutMutableBufferQuantizer(Quantizer):
            def __init__(self) -> None:
                super().__init__()
                self.qspec = QuantizationSpec(
                    dtype=torch.int8,
                    observer_or_fake_quant_ctr=observer.default_observer,
                    quant_min=-128,
                    quant_max=127,
                    qscheme=torch.per_tensor_symmetric,
                )

            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                buffer = next(
                    node
                    for node in model.graph.nodes
                    if node.op == "get_attr" and node.target == "buf"
                )
                copy = next(
                    node
                    for node in buffer.users
                    if node.op == "call_function"
                    and node.target == torch.ops.aten.copy_.default
                )
                read_users = set(buffer.users) - {copy}
                assert len(read_users) == 1
                read = next(iter(read_users))
                read.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map={buffer: self.qspec},
                    _annotated=True,
                )

                write = copy.args[1]
                assert isinstance(write, Node)
                write.meta["quantization_annotation"] = QuantizationAnnotation(
                    output_qspec=self.qspec,
                    _annotated=True,
                )
                return model

            def transform_for_annotation(
                self, model: torch.fx.GraphModule
            ) -> torch.fx.GraphModule:
                return model

            def validate(self, model: torch.fx.GraphModule) -> None:
                return None

        inputs = (torch.full((4,), 0.25), torch.full((4,), 0.1))
        exported = torch.export.export(M().eval(), inputs, strict=True).module()
        prepared = prepare_pt2e(exported, FanoutMutableBufferQuantizer())
        prepared(*inputs)
        dict(prepared.named_buffers())["buf"].copy_(initial)
        converted = convert_pt2e(
            prepared,
            fold_quantize_into_mutable_buffers=True,
        )

        buffer = dict(converted.named_buffers())["buf"]
        self.assertEqual(torch.int8, buffer.dtype, msg=str(converted.graph))
        buffer_dequant = next(
            user
            for node in converted.graph.nodes
            if node.op == "get_attr" and node.target == "buf"
            for user in node.users
            if user.target
            == torch.ops.quantized_decomposed.dequantize_per_tensor.default
        )
        read = next(iter(buffer_dequant.users))
        self.assertGreaterEqual(len(read.users), 2, msg=str(converted.graph))
        copy = next(
            node
            for node in converted.graph.nodes
            if node.target == torch.ops.aten.copy_.default
        )
        output_quant = copy.args[1]
        self.assertIsInstance(output_quant, Node)
        assert isinstance(output_quant, Node)
        self.assertEqual(
            torch.ops.quantized_decomposed.quantize_per_tensor.default,
            output_quant.target,
        )

        expected = initial + inputs[0] + initial * inputs[1]
        torch.testing.assert_close(converted(*inputs), expected, atol=0.05, rtol=0)

    def test_fold_independently_observed_mutable_buffer_storage(self):
        initial = torch.tensor([1.0, 2.0, 3.0, 4.0])

        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", initial.clone())

            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                updated = self.buf.index_put((idx,), x)
                self.buf.copy_(updated)
                return updated.clone()

        inputs = (torch.tensor([5.0, 6.0]), torch.tensor([1, 3]))
        prepared = self._prepare_mutable_buffer_quantization(
            M(), inputs, share_observer=False
        )
        index_put = next(
            node
            for node in prepared.graph.nodes
            if node.target
            in (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default)
        )
        input_observer = index_put.args[0]
        self.assertIsInstance(input_observer, Node)
        assert isinstance(input_observer, Node)
        input_observer_module = prepared.get_submodule(str(input_observer.target))
        self.assertIsInstance(input_observer_module, ObserverBase)
        assert isinstance(input_observer_module, ObserverBase)
        output_observer = next(
            user
            for user in index_put.users
            if user.op == "call_module"
            and isinstance(prepared.get_submodule(str(user.target)), ObserverBase)
        )
        output_observer_module = prepared.get_submodule(str(output_observer.target))
        self.assertIsInstance(output_observer_module, ObserverBase)
        assert isinstance(output_observer_module, ObserverBase)
        input_scale = input_observer_module.calculate_qparams()[0].item()
        output_scale = output_observer_module.calculate_qparams()[0].item()
        self.assertNotEqual(input_scale, output_scale)

        dict(prepared.named_buffers())["buf"].copy_(initial)
        converted = convert_pt2e(
            prepared,
            fold_quantize_into_mutable_buffers=True,
        )

        converted_index_put = next(
            node
            for node in converted.graph.nodes
            if node.target
            in (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default)
        )
        buffer_dequant = converted_index_put.args[0]
        self.assertIsInstance(buffer_dequant, Node)
        assert isinstance(buffer_dequant, Node)
        output_quant = next(
            user
            for user in converted_index_put.users
            if user.target == torch.ops.quantized_decomposed.quantize_per_tensor.default
        )
        self.assertEqual(buffer_dequant.args[1:6], output_quant.args[1:6])
        self.assertAlmostEqual(buffer_dequant.args[1], output_scale)
        self.assertEqual(torch.int8, dict(converted.named_buffers())["buf"].dtype)

        expected = initial.clone()
        expected.index_put_((inputs[1],), inputs[0])
        torch.testing.assert_close(converted(*inputs), expected, atol=0.05, rtol=0)

    def test_mutable_buffer_storage_folding_disabled_by_default(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.zeros(4))

            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                updated = self.buf.index_put((idx,), x)
                self.buf.copy_(updated)
                return updated.clone()

        inputs = (torch.tensor([1.0, 2.0]), torch.tensor([1, 3]))
        prepared = self._prepare_mutable_buffer_quantization(M(), inputs)
        converted = convert_pt2e(prepared)

        self.assertEqual(torch.float32, dict(converted.named_buffers())["buf"].dtype)

    def test_mutable_buffer_without_explicit_copy_is_not_folded(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.zeros(4))

            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                return self.buf.index_put_((idx,), x).clone()

        inputs = (torch.tensor([1.0, 2.0]), torch.tensor([1, 3]))
        prepared = self._prepare_mutable_buffer_quantization(M(), inputs)
        converted = convert_pt2e(
            prepared,
            fold_quantize_into_mutable_buffers=True,
        )

        self.assertEqual(torch.float32, dict(converted.named_buffers())["buf"].dtype)

    def test_mutable_buffer_storage_folding_requires_fold_quantize(self):
        class M(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("buf", torch.zeros(4))

            def forward(self, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
                updated = self.buf.index_put((idx,), x)
                self.buf.copy_(updated)
                return updated.clone()

        inputs = (torch.tensor([1.0, 2.0]), torch.tensor([1, 3]))
        prepared = self._prepare_mutable_buffer_quantization(M(), inputs)

        with self.assertRaisesRegex(
            ValueError,
            "fold_quantize_into_mutable_buffers=True requires fold_quantize=True",
        ):
            convert_pt2e(
                prepared,
                fold_quantize=False,
                fold_quantize_into_mutable_buffers=True,
            )

    def test_prepare_pt2e_apis_reject_set_grad_enabled_subgraph(self):
        class NoGradLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            @torch.no_grad()
            def forward(self, x):
                return self.linear(x)

        model = NoGradLinear().eval()
        example_inputs = (torch.randn(1, 5),)
        quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())

        exported = torch.export.export(model, example_inputs).module()
        with self.assertRaisesRegex(
            ValueError,
            "prepare_pt2e does not support wrap_with_set_grad_enabled subgraphs",
        ):
            prepare_pt2e(exported, quantizer)
        with self.assertRaisesRegex(
            ValueError,
            "prepare_qat_pt2e.*quantization-aware training requires autograd",
        ):
            prepare_qat_pt2e(exported, quantizer)

        with torch.no_grad():
            exported = torch.export.export(model, example_inputs).module()
        prepare_pt2e(exported, quantizer)

    def test_scan_op_quantization(self):
        """Test that prepare_pt2e and convert_pt2e correctly quantize ops
        inside the combine_fn subgraph of torch._higher_order_ops.scan.
        """
        from torch._higher_order_ops.scan import scan

        class ScanModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x, init):
                # x: (seq_len, features), init: (features,)
                def combine_fn(carry, x_slice):
                    out = self.linear(x_slice)
                    return carry + out, out

                final_carry, outputs = scan(combine_fn, init=init, xs=x, dim=0)
                return outputs

        quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())

        m = ScanModel().eval()
        example_inputs = (torch.randn(3, 5), torch.zeros(5))

        m_export = torch.export.export(m, example_inputs).module()
        # Compute reference output before quantization modifies the model
        with torch.no_grad():
            output_ref = m_export(*example_inputs)
        m_prepared = prepare_pt2e(m_export, quantizer)

        # Verify that scan combine_fn subgraph has observers inserted
        scan_combine_fn = None
        for node in m_prepared.graph.nodes:
            if (
                node.op == "call_function"
                and node.target is torch.ops.higher_order.scan
            ):
                submod_node = node.args[0]
                scan_combine_fn = m_prepared.get_submodule(submod_node.target)
                break
        self.assertIsNotNone(scan_combine_fn, "scan op not found in graph")

        # Check that observers are present in the combine_fn subgraph
        observer_count = 0
        for node in scan_combine_fn.graph.nodes:
            if node.op == "call_module":
                self.assertTrue(
                    node.target.startswith("activation_post_process_"),
                    f"Unexpected call_module target: {node.target}",
                )
                obs_mod = getattr(scan_combine_fn, node.target)
                self.assertIsInstance(obs_mod, ObserverBase)
                observer_count += 1
        self.assertGreater(
            observer_count,
            0,
            "No observers found in scan combine_fn subgraph after prepare",
        )

        # Calibrate - use no_grad because scan's runtime re-traces the
        # combine_fn and observers contain data-dependent branching
        with torch.no_grad():
            m_prepared(*example_inputs)

        # Convert
        m_converted = convert_pt2e(m_prepared)

        # Verify that scan combine_fn subgraph has q/dq ops after conversion
        scan_combine_fn_converted = None
        for node in m_converted.graph.nodes:
            if (
                node.op == "call_function"
                and node.target is torch.ops.higher_order.scan
            ):
                submod_node = node.args[0]
                scan_combine_fn_converted = m_converted.get_submodule(
                    submod_node.target
                )
                break
        self.assertIsNotNone(
            scan_combine_fn_converted,
            "scan op not found in converted graph",
        )

        # Check that q/dq ops are present in the converted combine_fn subgraph
        combine_fn_targets = {
            node.target
            for node in scan_combine_fn_converted.graph.nodes
            if node.op == "call_function"
        }
        self.assertTrue(
            torch.ops.quantized_decomposed.quantize_per_tensor.default
            in combine_fn_targets
            or torch.ops.quantized_decomposed.quantize_per_channel.default
            in combine_fn_targets,
            f"No quantize ops found in converted scan combine_fn subgraph. "
            f"Found targets: {combine_fn_targets}",
        )
        self.assertTrue(
            torch.ops.quantized_decomposed.dequantize_per_tensor.default
            in combine_fn_targets
            or torch.ops.quantized_decomposed.dequantize_per_channel.default
            in combine_fn_targets,
            f"No dequantize ops found in converted scan combine_fn subgraph. "
            f"Found targets: {combine_fn_targets}",
        )

        # Verify the model runs successfully and produces accurate results
        with torch.no_grad():
            output = m_converted(*example_inputs)
        self.assertEqual(output.shape, (3, 5))
        sqnr = compute_error(output_ref, output)
        self.assertGreater(sqnr, 35, f"SQNR too low: {sqnr} dB")

    def test_while_loop_op_quantization(self):
        """Test that prepare_pt2e and convert_pt2e correctly quantize ops
        inside the body_fn subgraph of torch._higher_order_ops.while_loop.
        """
        from torch._higher_order_ops.while_loop import while_loop

        class WhileLoopModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(5, 5)

            def forward(self, x):
                # x: (features,)
                def cond_fn(iter, x):
                    return iter < 3

                def body_fn(iter, x):
                    return iter + 1, self.linear(x)

                _, result = while_loop(cond_fn, body_fn, (torch.tensor(0), x))
                return result

        quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config())

        m = WhileLoopModel().eval()
        example_inputs = (torch.randn(5),)

        m_export = torch.export.export(m, example_inputs).module()
        # Compute reference output before quantization modifies the model
        with torch.no_grad():
            output_ref = m_export(*example_inputs)
        m_prepared = prepare_pt2e(m_export, quantizer)

        # Verify that while_loop body_fn subgraph has observers inserted
        while_loop_body_fn = None
        for node in m_prepared.graph.nodes:
            if (
                node.op == "call_function"
                and node.target is torch.ops.higher_order.while_loop
            ):
                submod_node = node.args[1]
                while_loop_body_fn = m_prepared.get_submodule(submod_node.target)
                break
        self.assertIsNotNone(while_loop_body_fn, "while_loop op not found in graph")

        # Check that observers are present in the body_fn subgraph
        observer_count = 0
        for node in while_loop_body_fn.graph.nodes:
            if node.op == "call_module":
                self.assertTrue(
                    node.target.startswith("activation_post_process_"),
                    f"Unexpected call_module target: {node.target}",
                )
                obs_mod = getattr(while_loop_body_fn, node.target)
                self.assertIsInstance(obs_mod, ObserverBase)
                observer_count += 1
        self.assertGreater(
            observer_count,
            0,
            "No observers found in while_loop body_fn subgraph after prepare",
        )

        # Calibrate - use no_grad because while_loop's runtime re-traces the
        # body_fn and observers contain data-dependent branching
        with torch.no_grad():
            m_prepared(*example_inputs)

        # Convert
        m_converted = convert_pt2e(m_prepared)

        # Verify that while_loop body_fn subgraph has q/dq ops after conversion
        while_loop_body_fn_converted = None
        for node in m_converted.graph.nodes:
            if (
                node.op == "call_function"
                and node.target is torch.ops.higher_order.while_loop
            ):
                submod_node = node.args[1]
                while_loop_body_fn_converted = m_converted.get_submodule(
                    submod_node.target
                )
                break
        self.assertIsNotNone(
            while_loop_body_fn_converted,
            "while_loop op not found in converted graph",
        )

        # Check that q/dq ops are present in the converted body_fn subgraph
        body_fn_targets = {
            node.target
            for node in while_loop_body_fn_converted.graph.nodes
            if node.op == "call_function"
        }
        self.assertTrue(
            torch.ops.quantized_decomposed.quantize_per_tensor.default
            in body_fn_targets
            or torch.ops.quantized_decomposed.quantize_per_channel.default
            in body_fn_targets,
            f"No quantize ops found in converted while_loop body_fn subgraph. "
            f"Found targets: {body_fn_targets}",
        )
        self.assertTrue(
            torch.ops.quantized_decomposed.dequantize_per_tensor.default
            in body_fn_targets
            or torch.ops.quantized_decomposed.dequantize_per_channel.default
            in body_fn_targets,
            f"No dequantize ops found in converted while_loop body_fn subgraph. "
            f"Found targets: {body_fn_targets}",
        )

        # Verify the model runs successfully and produces accurate results
        with torch.no_grad():
            output = m_converted(*example_inputs)
        self.assertEqual(output.shape, (5,))
        sqnr = compute_error(output_ref, output)
        self.assertGreater(sqnr, 35, f"SQNR too low: {sqnr} dB")


@skipIfNoQNNPACK
class TestQuantizePT2EAffineQuantization(PT2EQuantizationTestCase):
    def test_channel_group_quantization(self):
        from torchao.quantization.pt2e._affine_quantization import (
            AffineQuantizedMinMaxObserver,
        )
        from torchao.quantization.pt2e.observer import MappingType, PerGroup, PerToken

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.linear.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)

                        act_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=None,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=AffineQuantizedMinMaxObserver.with_args(
                                # TODO: maybe align the arg name here
                                target_dtype=torch.uint8,
                                mapping_type=MappingType.SYMMETRIC,
                                granularity=PerToken(),
                            ),
                        )

                        weight_qspec = QuantizationSpec(
                            dtype=torch.uint8,
                            quant_min=0,
                            quant_max=255,
                            qscheme=None,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=AffineQuantizedMinMaxObserver.with_args(
                                target_dtype=torch.uint8,
                                mapping_type=MappingType.SYMMETRIC,
                                granularity=PerGroup(group_size=128),
                            ),
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                            },
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(128, 20)

            def forward(self, x):
                return self.linear(x)

        node_occurrence = {
            torch.ops.torchao.quantize_affine.default: 1,
            torch.ops.torchao.dequantize_affine.default: 2,
        }
        node_list = [
            torch.ops.torchao.quantize_affine.default,
            torch.ops.torchao.dequantize_affine.default,
        ]
        example_inputs = (torch.randn(5, 128),)
        self._test_quantizer(
            M().eval(),
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
            is_debug_mode=True,
        )

    def test_dynamic_affine_act_per_channel_weights(self):
        import operator

        from torchao.quantization.pt2e._affine_quantization import (
            AffineQuantizedMovingAverageMinMaxObserver,
        )
        from torchao.quantization.pt2e.observer import (
            MappingType,
            PerChannelMinMaxObserver,
            PerToken,
        )

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.linear.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)

                        activation_dtype = torch.int8
                        act_qspec = QuantizationSpec(
                            dtype=activation_dtype,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=None,
                            is_dynamic=True,
                            observer_or_fake_quant_ctr=AffineQuantizedMovingAverageMinMaxObserver.with_args(
                                # TODO: maybe align the arg name here
                                target_dtype=activation_dtype,
                                mapping_type=MappingType.SYMMETRIC,
                                granularity=PerToken(),
                                averaging_constant=1,
                            ),
                        )

                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-127,
                            quant_max=127,
                            qscheme=torch.per_channel_symmetric,
                            ch_axis=0,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=PerChannelMinMaxObserver.with_args(),
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                            },
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(128, 20)

            def forward(self, x):
                return self.linear(x)

        node_occurrence = {
            torch.ops.torchao.choose_qparams_affine.default: 1,
            operator.getitem: 2,
            torch.ops.torchao.quantize_affine.default: 1,
            torch.ops.torchao.dequantize_affine.default: 1,
            torch.ops.quantized_decomposed.dequantize_per_channel.default: 1,
        }
        node_list = [
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
            torch.ops.torchao.choose_qparams_affine.default,
            operator.getitem,
            torch.ops.torchao.quantize_affine.default,
            torch.ops.torchao.dequantize_affine.default,
        ]
        example_inputs = (torch.randn(5, 128),)
        self._test_quantizer(
            M().eval(),
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
        )

    def test_dynamic_per_tok_act_per_group_weights(self):
        import operator

        # TODO: merge into torchao observer
        from torchao.quantization.pt2e._affine_quantization import (
            AffineQuantizedMinMaxObserver,
            AffineQuantizedPlaceholderObserver,
        )
        from torchao.quantization.pt2e.observer import MappingType, PerGroup, PerToken

        class BackendAQuantizer(Quantizer):
            def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
                for node in model.graph.nodes:
                    if (
                        node.op == "call_function"
                        and node.target == torch.ops.aten.linear.default
                    ):
                        input_act = node.args[0]
                        assert isinstance(input_act, Node)
                        weight = node.args[1]
                        assert isinstance(weight, Node)

                        activation_dtype = torch.int8
                        act_qspec = QuantizationSpec(
                            dtype=activation_dtype,
                            quant_min=-128,
                            quant_max=127,
                            qscheme=None,
                            is_dynamic=True,
                            observer_or_fake_quant_ctr=AffineQuantizedPlaceholderObserver.with_args(
                                # TODO: maybe align the arg name here
                                target_dtype=activation_dtype,
                                mapping_type=MappingType.SYMMETRIC,
                                granularity=PerToken(),
                            ),
                        )

                        weight_qspec = QuantizationSpec(
                            dtype=torch.int8,
                            quant_min=-127,
                            quant_max=127,
                            qscheme=torch.per_channel_symmetric,
                            ch_axis=0,
                            is_dynamic=False,
                            observer_or_fake_quant_ctr=AffineQuantizedMinMaxObserver.with_args(
                                target_dtype=torch.int8,
                                mapping_type=MappingType.SYMMETRIC,
                                granularity=PerGroup(group_size=128),
                            ),
                        )
                        node.meta["quantization_annotation"] = QuantizationAnnotation(
                            input_qspec_map={
                                input_act: act_qspec,
                                weight: weight_qspec,
                            },
                            _annotated=True,
                        )

            def validate(self, model: torch.fx.GraphModule) -> None:
                pass

        class M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(128, 20)

            def forward(self, x):
                return self.linear(x)

        node_occurrence = {
            torch.ops.torchao.choose_qparams_affine.default: 1,
            operator.getitem: 2,
            torch.ops.torchao.quantize_affine.default: 1,
            torch.ops.torchao.dequantize_affine.default: 2,
        }
        node_list = [
            torch.ops.torchao.dequantize_affine.default,
            torch.ops.torchao.choose_qparams_affine.default,
            operator.getitem,
            torch.ops.torchao.quantize_affine.default,
            torch.ops.torchao.dequantize_affine.default,
        ]
        example_inputs = (torch.randn(5, 128),)
        self._test_quantizer(
            M().eval(),
            example_inputs,
            BackendAQuantizer(),
            node_occurrence,
            node_list,
            is_debug_mode=True,
        )


instantiate_parametrized_tests(TestQuantizePT2E)

if __name__ == "__main__":
    run_tests()
