# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# Owner(s): ["oncall: quantization"]
import copy
import dataclasses
import operator
import unittest
import warnings
from typing import Any, Optional, Tuple

import torch
from torch.ao.quantization import QConfigMapping
from torch.ao.quantization.backend_config import get_qnnpack_backend_config
from torch.ao.quantization.qconfig import (
    default_per_channel_symmetric_qnnpack_qat_qconfig,
    default_symmetric_qnnpack_qat_qconfig,
)
from torch.ao.quantization.quantize_fx import prepare_qat_fx
from torch.testing._internal.common_cuda import TEST_CUDA
from torch.testing._internal.common_quantization import (
    NodeSpec as ns,
)
from torch.testing._internal.common_quantization import (
    QuantizationTestCase,
    skip_if_no_torchvision,
    skipIfNoQNNPACK,
)
from torch.testing._internal.common_quantized import override_quantized_engine
from torch.testing._internal.common_utils import (
    TEST_XPU,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

import torchao
from torchao.quantization.pt2e import (
    FusedMovingAvgObsFakeQuantize,
    MovingAverageMinMaxObserver,
    MovingAveragePerChannelMinMaxObserver,
    default_fake_quant,
)
from torchao.quantization.pt2e.quantize_pt2e import (
    convert_pt2e,
    prepare_pt2e,
    prepare_qat_pt2e,
)
from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    QuantizationAnnotation,
    QuantizationSpec,
    Quantizer,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.utils import (
    _get_all_arguments_as_kwargs,
    _set_all_arguments_from_kwargs,
)
from torchao.testing.pt2e._xnnpack_quantizer import (
    XNNPACKQuantizer,
    get_symmetric_quantization_config,
)
from torchao.utils import get_current_accelerator_device


class PT2EQATTestCase(QuantizationTestCase):
    """
    Base QuantizationTestCase for PT2E QAT with some helper methods.
    """

    # Model weights are drawn from the ambient RNG when the test builds its
    # model, so without seeding here the weights depend on which tests ran
    # before, and numerics comparisons pass or fail depending on test order.
    SEED = 0

    def setUp(self):
        super().setUp()
        torch.manual_seed(self.SEED)

    class _BaseConvBnModel(torch.nn.Module):
        def __init__(
            self,
            conv_class: type[torch.nn.Module],
            bn_class: type[torch.nn.Module],
            has_conv_bias: bool,
            has_bn: bool,
            has_relu: bool,
            **conv_kwargs,
        ):
            super().__init__()
            conv_kwargs.setdefault("in_channels", 3)
            conv_kwargs.setdefault("out_channels", 3)
            conv_kwargs.setdefault("kernel_size", 3)
            conv_kwargs.setdefault("bias", has_conv_bias)
            self.conv = conv_class(**conv_kwargs)
            self.bn = bn_class(conv_kwargs["out_channels"]) if has_bn else None
            self.relu = torch.nn.ReLU() if has_relu else None

        def forward(self, x):
            x = self.conv(x)
            if self.bn is not None:
                x = self.bn(x)
            if self.relu is not None:
                x = self.relu(x)
            return x

    def _get_conv_bn_model(
        self,
        has_conv_bias: bool = True,
        has_bn: bool = True,
        has_relu: bool = False,
        transpose: bool = False,
        **conv_kwargs,
    ):
        """
        Return an instance of a simple test model containing the
        conv[-bn][-relu] pattern. By default, this returns a
        conv-bn model with conv bias.
        """
        return self._BaseConvBnModel(
            self.conv_transpose_class if transpose else self.conv_class,
            self.bn_class,
            has_conv_bias,
            has_bn,
            has_relu,
            **conv_kwargs,
        )

    def _verify_symmetric_xnnpack_qat_numerics(
        self,
        model: torch.nn.Module,
        example_inputs: tuple[Any, ...],
    ):
        self._verify_symmetric_xnnpack_qat_numerics_helper(
            model,
            example_inputs,
            is_per_channel=True,
        )
        self._verify_symmetric_xnnpack_qat_numerics_helper(
            model,
            example_inputs,
            is_per_channel=False,
        )

    def _verify_symmetric_xnnpack_qat_numerics_helper(
        self,
        model: torch.nn.Module,
        example_inputs: tuple[Any, ...],
        is_per_channel: bool,
        verify_convert: bool = True,
    ):
        """
        Helper method to verify that the QAT numerics for PT2E quantization match those of
        FX graph mode quantization for symmetric qnnpack.
        """
        # resetting dynamo cache
        torch._dynamo.reset()
        MANUAL_SEED = 100

        # PT2 export

        model_pt2e = copy.deepcopy(model)
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(
            get_symmetric_quantization_config(
                is_per_channel=is_per_channel, is_qat=True
            )
        )
        model_pt2e = torch.export.export(
            model_pt2e, example_inputs, strict=True
        ).module()
        model_pt2e = prepare_qat_pt2e(model_pt2e, quantizer)
        torch.manual_seed(MANUAL_SEED)
        after_prepare_result_pt2e = model_pt2e(*example_inputs)

        model_fx = copy.deepcopy(model)
        if is_per_channel:
            default_qconfig = default_per_channel_symmetric_qnnpack_qat_qconfig
        else:
            default_qconfig = default_symmetric_qnnpack_qat_qconfig
        qconfig_mapping = QConfigMapping().set_global(default_qconfig)
        backend_config = get_qnnpack_backend_config()
        model_fx = prepare_qat_fx(
            model_fx, qconfig_mapping, example_inputs, backend_config=backend_config
        )
        torch.manual_seed(MANUAL_SEED)
        after_prepare_result_fx = model_fx(*example_inputs)

        # Verify that numerics match
        print("model pt2e:", model_pt2e)
        print("model fx:", model_fx)
        print("diff:", after_prepare_result_pt2e - after_prepare_result_fx)
        self.assertEqual(after_prepare_result_pt2e, after_prepare_result_fx)

        if verify_convert:
            from torch.ao.quantization.quantize_fx import (
                _convert_to_reference_decomposed_fx,
            )

            # We don't want to impose any ordering requirements between move_exported_model_to_eval and convert_pt2e
            torchao.quantization.pt2e.move_exported_model_to_eval(model_pt2e)
            model_pt2e = convert_pt2e(model_pt2e)
            quant_result_pt2e = model_pt2e(*example_inputs)
            model_fx.eval()
            model_fx = _convert_to_reference_decomposed_fx(
                model_fx,
                backend_config=backend_config,
            )
            quant_result_fx = model_fx(*example_inputs)
            print("converted model pt2e:", model_pt2e)
            print("onverted model fx:", model_fx)
            print("diff:", quant_result_pt2e - quant_result_fx)
            self.assertEqual(quant_result_pt2e, quant_result_fx)

    def _verify_symmetric_xnnpack_qat_graph(
        self,
        m: torch.fx.GraphModule,
        example_inputs: tuple[Any, ...],
        has_relu: bool,
        has_bias: bool = True,
        is_cuda: bool = False,
        expected_conv_literal_args: Optional[tuple[Any, ...]] = None,
        # TODO: set this to true by default
        verify_convert: bool = False,
    ):
        self._verify_symmetric_xnnpack_qat_graph_helper(
            m,
            example_inputs,
            is_per_channel=True,
            has_relu=has_relu,
            has_bias=has_bias,
            is_cuda=is_cuda,
            expected_conv_literal_args=expected_conv_literal_args,
            verify_convert=verify_convert,
        )
        self._verify_symmetric_xnnpack_qat_graph_helper(
            m,
            example_inputs,
            is_per_channel=False,
            has_relu=has_relu,
            has_bias=has_bias,
            is_cuda=is_cuda,
            expected_conv_literal_args=expected_conv_literal_args,
            verify_convert=verify_convert,
        )

    def _verify_symmetric_xnnpack_qat_graph_helper(
        self,
        m: torch.fx.GraphModule,
        example_inputs: tuple[Any, ...],
        is_per_channel: bool,
        has_relu: bool,
        has_bias: bool = True,
        is_cuda: bool = False,
        expected_conv_literal_args: Optional[tuple[Any, ...]] = None,
        verify_convert: bool = False,
    ):
        """
        Verify that the graph module matches the fused QAT [conv - bn (- relu)] pattern
        with fake quantizes inserted into the correct places.
        # TODO: also verify that metadata is copied over to the new nodes.
        """
        m = copy.deepcopy(m)
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(
            get_symmetric_quantization_config(is_per_channel, is_qat=True)
        )
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)

        # Verify: getitem output activation fake quantize
        output_node = list(m.graph.nodes)[-1]
        output_fq_node = output_node.args[0][0]
        self.assertTrue(output_fq_node.target.startswith("activation_post_process_"))
        output_fq_mod = getattr(m, output_fq_node.target)
        self.assertEqual(type(output_fq_mod), FusedMovingAvgObsFakeQuantize)
        self.assertEqual(
            type(output_fq_mod.activation_post_process), MovingAverageMinMaxObserver
        )
        self.assertEqual(output_fq_mod.dtype, torch.int8)
        self.assertEqual(output_fq_mod.quant_min, -128)
        self.assertEqual(output_fq_mod.quant_max, 127)

        # Verify: getitem(bn, 0) or relu(getitem(bn, 0))
        if has_relu:
            relu_node = output_fq_node.args[0]
            bn_node = relu_node.args[0]
            self.assertEqual(relu_node.target, torch.ops.aten.relu.default)
        else:
            relu_node = None
            bn_node = output_fq_node.args[0]

        # The relu node takes in the output of bn.
        # See NOTE [training ir has no getitem for bn node].
        self.assertEqual(bn_node.target, torch.ops.aten.batch_norm.default)

        # Verify: conv / scale_factor.reshape [+ bias.reshape]
        if has_bias:
            add_bias_node = bn_node.args[0]
            (div_scale_factor_node, bias_reshape_node) = add_bias_node.args
            self.assertEqual(add_bias_node.target, torch.ops.aten.add.Tensor)
            self.assertEqual(bias_reshape_node.target, torch.ops.aten.reshape.default)
        else:
            div_scale_factor_node = bn_node.args[0]
        (conv_node, scale_factor_reshape_node) = div_scale_factor_node.args
        conv_op = conv_node.target
        self.assertEqual(div_scale_factor_node.target, torch.ops.aten.div.Tensor)
        self.assertTrue(_is_conv_node(conv_node))
        self.assertEqual(
            scale_factor_reshape_node.target, torch.ops.aten.reshape.default
        )

        # Verify: conv literal args
        if expected_conv_literal_args is not None:
            assert len(expected_conv_literal_args) == 6, (
                "wrong num conv args, bad test setup"
            )
            for i in range(6):
                if i + 3 < len(conv_node.args):
                    self.assertEqual(
                        conv_node.args[i + 3], expected_conv_literal_args[i]
                    )

        # Verify: conv input activation fake quantize
        conv_input_fq_node = conv_node.args[0]
        conv_input_node = conv_input_fq_node.args[0]
        self.assertTrue(
            conv_input_fq_node.target.startswith("activation_post_process_")
        )
        conv_input_fq_mod = getattr(m, conv_input_fq_node.target)
        self.assertEqual(type(conv_input_fq_mod), FusedMovingAvgObsFakeQuantize)
        self.assertEqual(
            type(conv_input_fq_mod.activation_post_process), MovingAverageMinMaxObserver
        )
        self.assertEqual(conv_input_fq_mod.dtype, torch.int8)
        self.assertEqual(conv_input_fq_mod.quant_min, -128)
        self.assertEqual(conv_input_fq_mod.quant_max, 127)
        self.assertTrue(conv_input_node.op, "placeholder")

        # Verify: conv weight fake quantize
        conv_weight_fq_node = conv_node.args[1]
        self.assertTrue(
            conv_weight_fq_node.target.startswith("activation_post_process_")
        )
        conv_weight_fq_mod = getattr(m, conv_weight_fq_node.target)
        if is_per_channel:
            expected_weight_observer_type = MovingAveragePerChannelMinMaxObserver
        else:
            expected_weight_observer_type = MovingAverageMinMaxObserver
        self.assertEqual(type(conv_weight_fq_mod), FusedMovingAvgObsFakeQuantize)
        self.assertEqual(
            type(conv_weight_fq_mod.activation_post_process),
            expected_weight_observer_type,
        )
        self.assertEqual(conv_weight_fq_mod.dtype, torch.int8)
        self.assertEqual(conv_weight_fq_mod.quant_min, -127)
        self.assertEqual(conv_weight_fq_mod.quant_max, 127)

        # Verify: conv(fq(input), fq(weight * scale_factor.reshape), zero_bias)
        zero_bias_node = conv_node.args[2] if len(conv_node.args) > 2 else None
        mul_weight_scale_factor_node = conv_weight_fq_node.args[0]
        (
            conv_weight_fq_node,
            scale_factor_reshape_node,
        ) = mul_weight_scale_factor_node.args
        if has_bias:
            self.assertEqual(zero_bias_node.target, torch.ops.aten.zeros_like.default)
        else:
            self.assertTrue(zero_bias_node is None)
        self.assertEqual(mul_weight_scale_factor_node.target, torch.ops.aten.mul.Tensor)
        self.assertEqual(
            scale_factor_reshape_node.target, torch.ops.aten.reshape.default
        )

        # Verify: scale_factor = bn_weight / sqrt(bn_running_var + eps)
        scale_factor_node = scale_factor_reshape_node.args[0]
        (bn_weight_node, sqrt_node) = scale_factor_node.args
        bn_running_var_add_node = sqrt_node.args[0]
        (bn_running_var_node, eps) = bn_running_var_add_node.args
        self.assertEqual(scale_factor_node.target, torch.ops.aten.div.Tensor)
        self.assertTrue("bn.weight" in bn_weight_node.target)
        self.assertTrue("bn.running_var" in bn_running_var_node.target)
        self.assertEqual(sqrt_node.target, torch.ops.aten.sqrt.default)
        self.assertEqual(bn_running_var_add_node.target, torch.ops.aten.add.Tensor)
        self.assertEqual(eps, 1e-5)

        # Optionally check the converted graph
        if verify_convert:
            m = convert_pt2e(m)
            m(*example_inputs)

            if is_per_channel:
                conv_weight_dq_op = (
                    torch.ops.quantized_decomposed.dequantize_per_channel.default
                )
                node_occurrence = {
                    ns.call_function(
                        torch.ops.quantized_decomposed.quantize_per_tensor.default
                    ): 2,
                    ns.call_function(
                        torch.ops.quantized_decomposed.dequantize_per_tensor.default
                    ): 2,
                    ns.call_function(
                        torch.ops.quantized_decomposed.dequantize_per_channel.default
                    ): 1,
                }
            else:
                conv_weight_dq_op = (
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default
                )
                node_occurrence = {
                    ns.call_function(
                        torch.ops.quantized_decomposed.quantize_per_tensor.default
                    ): 2,
                    ns.call_function(
                        torch.ops.quantized_decomposed.dequantize_per_tensor.default
                    ): 3,
                }
            node_list = [
                ns.call_function(
                    torch.ops.quantized_decomposed.quantize_per_tensor.default
                ),
                ns.call_function(
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default
                ),
                ns.call_function(conv_weight_dq_op),
                ns.call_function(conv_op),
                ns.call_function(
                    torch.ops.quantized_decomposed.quantize_per_tensor.default
                ),
                ns.call_function(
                    torch.ops.quantized_decomposed.dequantize_per_tensor.default
                ),
            ]

            self.checkGraphModuleNodes(
                m,
                expected_node_list=node_list,
                expected_node_occurrence=node_occurrence,
            )


class TestQuantizePT2EQAT_ConvBn_Base(PT2EQATTestCase):
    """
    Base TestCase to be used for all conv-bn[-relu] fusion patterns.
    """

    # TODO: how can we avoid adding every new test to dynamo/expected_test_failures?
    # Otherwise it fails with the following error:
    #   torch._dynamo.exc.InternalTorchDynamoError:
    #   'QuantizationConfig' object has no attribute '__bool__'

    def setUp(self):
        super().setUp()
        # NB: Skip the test if this is a base class, this is to handle the test
        # discovery logic in buck which finds and runs all tests here including
        # the base class which we don't want to run
        if self.id() and "_Base" in self.id():
            self.skipTest("Skipping test running from base class")

    def test_qat_conv_no_bias(self):
        m1 = self._get_conv_bn_model(has_conv_bias=False, has_bn=False, has_relu=True)
        m2 = self._get_conv_bn_model(has_conv_bias=False, has_bn=False, has_relu=False)
        self._verify_symmetric_xnnpack_qat_numerics(m1, self.example_inputs)
        self._verify_symmetric_xnnpack_qat_numerics(m2, self.example_inputs)

    def test_qat_conv_bn_fusion(self):
        m = self._get_conv_bn_model()
        self._verify_symmetric_xnnpack_qat_graph(m, self.example_inputs, has_relu=False)
        self._verify_symmetric_xnnpack_qat_numerics(m, self.example_inputs)

    @unittest.skipIf(not TEST_CUDA and not TEST_XPU, "GPU unavailable")
    def test_qat_conv_bn_fusion_cuda(self):
        device = get_current_accelerator_device()
        m = self._get_conv_bn_model().to(device)
        example_inputs = (self.example_inputs[0].to(device),)
        self._verify_symmetric_xnnpack_qat_graph(
            m,
            example_inputs,
            has_relu=False,
            is_cuda=True,
        )
        self._verify_symmetric_xnnpack_qat_numerics(m, example_inputs)

    def test_qat_conv_bn_fusion_literal_args(self):
        class M(torch.nn.Module):
            def __init__(self, conv_class, bn_class):
                super().__init__()
                self.conv = conv_class(3, 3, 3, stride=2, padding=4)
                self.bn = bn_class(3)

            def forward(self, x):
                x = self.conv(x)
                x = self.bn(x)
                return x

        assert self.dim in [1, 2]
        if self.dim == 1:
            # stride, padding, dilation, transposed, output_padding, groups
            conv_args = ((2,), (4,), (1,), False, (0,), 1)
            example_inputs = (torch.randn(1, 3, 5),)
        else:
            # stride, padding, dilation, transposed, output_padding, groups
            conv_args = ((2, 2), (4, 4), (1, 1), False, (0, 0), 1)
            example_inputs = (torch.randn(1, 3, 5, 5),)

        m = M(self.conv_class, self.bn_class)

        self._verify_symmetric_xnnpack_qat_graph(
            m,
            example_inputs,
            has_relu=False,
            expected_conv_literal_args=conv_args,
        )
        self._verify_symmetric_xnnpack_qat_numerics(m, example_inputs)

    def test_qat_conv_bn_fusion_no_conv_bias(self):
        class M2(torch.nn.Module):
            """
            Mixed conv + BN with and without conv bias.
            """

            def __init__(self, conv_class, bn_class):
                super().__init__()
                self.conv1 = conv_class(3, 3, 3, bias=False)
                self.bn1 = bn_class(3)
                self.conv2 = conv_class(3, 3, 3, bias=True)
                self.bn2 = bn_class(3)

            def forward(self, x):
                x = self.conv1(x)
                x = self.bn1(x)
                x = self.conv2(x)
                x = self.bn2(x)
                return x

        m1 = self._get_conv_bn_model(has_conv_bias=False)
        m2 = M2(self.conv_class, self.bn_class)

        assert self.dim in [1, 2]
        if self.dim == 1:
            example_inputs = (torch.randn(3, 3, 5),)
        else:
            example_inputs = (torch.randn(3, 3, 5, 5),)

        self._verify_symmetric_xnnpack_qat_graph(
            m1,
            example_inputs,
            has_relu=False,
            has_bias=False,
        )
        self._verify_symmetric_xnnpack_qat_numerics(m1, example_inputs)
        self._verify_symmetric_xnnpack_qat_numerics(m2, example_inputs)

    def test_qat_conv_bn_relu_fusion(self):
        m = self._get_conv_bn_model(has_relu=True)
        self._verify_symmetric_xnnpack_qat_graph(m, self.example_inputs, has_relu=True)
        self._verify_symmetric_xnnpack_qat_numerics(m, self.example_inputs)

    @unittest.skipIf(not TEST_CUDA and not TEST_XPU, "GPU unavailable")
    def test_qat_conv_bn_relu_fusion_cuda(self):
        device = get_current_accelerator_device()
        m = self._get_conv_bn_model(has_relu=True).to(device)
        example_inputs = (self.example_inputs[0].to(device),)
        self._verify_symmetric_xnnpack_qat_graph(
            m,
            example_inputs,
            has_relu=True,
            is_cuda=True,
        )
        self._verify_symmetric_xnnpack_qat_numerics(m, example_inputs)

    def test_qat_conv_bn_relu_fusion_no_conv_bias(self):
        m = self._get_conv_bn_model(has_conv_bias=False, has_relu=True)
        self._verify_symmetric_xnnpack_qat_graph(
            m,
            self.example_inputs,
            has_relu=True,
            has_bias=False,
        )
        self._verify_symmetric_xnnpack_qat_numerics(m, self.example_inputs)

    def test_qat_inplace_add_relu(self):
        class M(torch.nn.Module):
            def __init__(self, conv_class):
                super().__init__()
                self.conv = conv_class(1, 1, 1)
                self.relu = torch.nn.ReLU(inplace=True)

            def forward(self, x):
                x0 = x
                x = self.conv(x)
                x += x0
                x = self.relu(x)
                return x

        assert self.dim in [1, 2]
        if self.dim == 1:
            example_inputs = (torch.randn(1, 1, 3),)
        else:
            example_inputs = (torch.randn(1, 1, 3, 3),)

        m = M(self.conv_class)
        self._verify_symmetric_xnnpack_qat_numerics(m, example_inputs)

    def test_qat_update_shared_qspec(self):
        """
        Test the case where nodes used in SharedQuantizationSpec were replaced
        during QAT subgraph rewriting.
        """

        class M(torch.nn.Module):
            def __init__(self, conv_class, bn_class):
                super().__init__()
                self.conv = conv_class(3, 3, 3)
                self.bn = bn_class(3)
                self.hardtanh = torch.nn.Hardtanh()

            def forward(self, x):
                x = self.conv(x)
                x = self.bn(x)
                x = self.hardtanh(x)
                return x

        m = M(self.conv_class, self.bn_class)
        self._verify_symmetric_xnnpack_qat_numerics(m, self.example_inputs)

    def test_qat_preserve_source_fn_stack(self):
        """
        Test whether `source_fn_stack` is preserved after QAT fusion.
        """

        class M(torch.nn.Module):
            def __init__(self, conv_class, bn_class, backbone):
                super().__init__()
                self.conv = conv_class(5, 3, 3)
                self.bn = bn_class(3)
                self.relu = torch.nn.ReLU()
                self.backbone = backbone

            def forward(self, x):
                x = self.conv(x)
                x = self.bn(x)
                x = self.relu(x)
                x = self.backbone(x)
                return x

        assert self.dim in [1, 2]
        if self.dim == 1:
            example_inputs = (torch.randn(1, 5, 10),)
        else:
            example_inputs = (torch.randn(1, 5, 10, 10),)

        # QAT prepare + convert
        backbone = self._get_conv_bn_model(has_relu=True)
        m = M(self.conv_class, self.bn_class, backbone)
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(get_symmetric_quantization_config(is_qat=True))
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)

        # Extract the conv and relu nodes (bn was folded into conv)
        first_conv, first_relu, second_conv, second_relu = None, None, None, None
        for n in m.graph.nodes:
            if n.target == torch.ops.aten.relu.default:
                if first_relu is None:
                    assert first_conv is None, "bad test setup"
                    first_relu = n
                    first_conv = n.args[0]
                else:
                    assert second_conv is None, "bad test setup"
                    second_relu = n
                    second_conv = n.args[0]

        # Extract the conv weight and bias nodes
        def get_conv_weight_and_bias(conv_node: torch.fx.Node):
            weight_dq_node = conv_node.args[1]
            qweight_node = weight_dq_node.args[0]
            bias_node = conv_node.args[2]
            assert isinstance(qweight_node, torch.fx.Node)
            assert isinstance(bias_node, torch.fx.Node)
            return (qweight_node, bias_node)

        _, first_conv_bias = get_conv_weight_and_bias(first_conv)
        _, second_conv_bias = get_conv_weight_and_bias(second_conv)

        # Assert that each set of conv, conv weight, and conv bias are in the same partition
        def get_source_fn(node: torch.fx.Node):
            # E.g. [('l__self___backbone1_conv', <class 'torch.nn.modules.conv.Conv2d'>)]
            return node.meta["source_fn_stack"][0][0]

        # we don't preserve this is quantized weight currently since it's folded
        # but user can attach "quantization_tag" to the node and it will be preserved
        # self.assertEqual(get_source_fn(first_conv), get_source_fn(first_conv_qweight))
        # self.assertEqual(get_source_fn(second_conv), get_source_fn(second_conv_qweight))

        self.assertEqual(get_source_fn(first_conv), get_source_fn(first_conv_bias))
        self.assertEqual(get_source_fn(second_conv), get_source_fn(second_conv_bias))

        # Assert that different sets of convs and relus have different partitions
        self.assertNotEqual(get_source_fn(first_conv), get_source_fn(first_relu))
        self.assertNotEqual(get_source_fn(first_conv), get_source_fn(second_conv))
        self.assertNotEqual(get_source_fn(second_conv), get_source_fn(second_relu))
        self.assertNotEqual(get_source_fn(first_relu), get_source_fn(second_relu))

    def test_qat_conv_bn_bias_derived_qspec(self):
        m = self._get_conv_bn_model()
        example_inputs = self.example_inputs
        m = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = ConvBnDerivedBiasQuantizer()
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)
        m(*example_inputs)

        # Assert that both weight and bias are quantized
        (conv_node, _, _) = _get_conv_bn_getitem_nodes(m)
        weight_dq = conv_node.args[1]
        bias_dq = conv_node.args[2]
        self.assertEqual(
            weight_dq.target,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
        )
        self.assertEqual(
            bias_dq.target,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
        )
        weight_getattr = weight_dq.args[0]
        bias_getattr = bias_dq.args[0]
        self.assertEqual(
            weight_getattr.op,
            "get_attr",
        )
        self.assertEqual(
            bias_getattr.op,
            "get_attr",
        )

        # Assert that bias scale = weight scale * input scale
        input_dq = conv_node.args[0]
        input_scale = input_dq.args[1]
        bias_scale = bias_dq.args[1]
        weight_scale = weight_dq.args[1]
        self.assertEqual(bias_scale, input_scale * weight_scale)

        # Assert that args for the bias' quantize and dequantize ops
        # are copied correctly after subgraph rewriting
        (bias_qmin, bias_qmax, bias_dtype) = bias_dq.args[3:]
        self.assertEqual(bias_qmin, -(2**31))
        self.assertEqual(bias_qmax, 2**31 - 1)
        self.assertEqual(bias_dtype, torch.int32)

    def test_qat_per_channel_weight_custom_dtype(self):
        m = self._get_conv_bn_model()
        example_inputs = self.example_inputs
        m = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = ConvBnInt32WeightQuantizer()
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)
        m(*example_inputs)

        # Assert that conv weight is quantized per channel
        (conv_node, _, _) = _get_conv_bn_getitem_nodes(m)
        weight_dq = conv_node.args[1]
        self.assertEqual(
            weight_dq.target,
            torch.ops.quantized_decomposed.dequantize_per_channel.default,
        )
        weight_getattr = weight_dq.args[0]
        self.assertEqual(
            weight_getattr.op,
            "get_attr",
        )

        # Assert that args for the weight's dequantize ops
        # are copied correctly after subgraph rewriting
        (dq_axis, dq_qmin, dq_qmax, dq_dtype) = weight_dq.args[3:]
        self.assertEqual(dq_axis, 0)
        self.assertEqual(dq_qmin, 0)
        self.assertEqual(dq_qmax, 2**31 - 1)
        self.assertEqual(dq_dtype, torch.int32)

    def test_is_one_accepts_lifted_constant(self):
        """`_is_one` must accept the `+ 1` whether it is a literal or lifted.

        `export` may lift the `1` of BatchNorm's `num_batches_tracked` increment
        into a tensor constant, so the argument reaching `_fold_conv_bn_qat` is a
        `get_attr` node. Comparing against the literal alone silently skips the
        erase and leaves a live mutated buffer behind.
        """
        from torchao.quantization.pt2e.qat_utils import _is_one

        root = torch.nn.Module()
        root.register_buffer("_constant_one", torch.tensor(1))
        root.register_buffer("_constant_two", torch.tensor(2))
        root.register_buffer("_constant_ones", torch.tensor([1, 1]))
        graph = torch.fx.Graph()
        node_one = graph.get_attr("_constant_one")
        node_two = graph.get_attr("_constant_two")
        node_ones = graph.get_attr("_constant_ones")
        graph.output(node_one)
        gm = torch.fx.GraphModule(root, graph)

        self.assertTrue(_is_one(1, gm))
        self.assertTrue(_is_one(node_one, gm))
        self.assertFalse(_is_one(2, gm))
        self.assertFalse(_is_one(node_two, gm))
        # a multi-element tensor is not the scalar 1
        self.assertFalse(_is_one(node_ones, gm))

    def test_qat_conv_bn_drops_num_batches_tracked(self):
        """The folded-away BatchNorm must not leave its counter behind.

        `_fold_conv_bn_qat` erases BatchNorm's `num_batches_tracked += 1` once the
        BatchNorm is folded into the conv. `export` may lift that `1` into a
        tensor constant, in which case the argument is a `get_attr` node rather
        than the literal and the erase used to be skipped -- leaving a live,
        *mutated* `num_batches_tracked` buffer in a graph whose BatchNorm no
        longer exists. Backends that map mutated buffers to graph I/O then see one
        spurious input and output per BatchNorm.

        Captured in train mode on purpose: an eval-mode capture never increments
        the counter, so it does not reproduce.
        """
        m = self._get_conv_bn_model().train()
        example_inputs = self.example_inputs
        m = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(get_symmetric_quantization_config(is_qat=True))
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)

        counters = [
            n
            for n in m.graph.nodes
            if n.op == "get_attr" and "num_batches_tracked" in str(n.target)
        ]
        self.assertEqual(
            counters,
            [],
            f"num_batches_tracked survived the fold: {counters}",
        )
        increments = [
            n for n in m.graph.nodes if n.target is torch.ops.aten.add_.Tensor
        ]
        self.assertEqual(
            increments,
            [],
            f"in-place BatchNorm counter increment survived the fold: {increments}",
        )

    def test_qat_conv_bn_keeps_read_num_batches_tracked(self):
        """A model that reads the counter keeps it -- the increment is not dead.

        `_fold_conv_bn_qat` erases the `num_batches_tracked += 1` on the
        assumption that nothing consumes it. When the model reads the counter the
        increment feeds real users, so erasing it raises out of `erase_node` and
        takes down `convert_pt2e`.
        """

        class M(torch.nn.Module):
            def __init__(self, conv_class, bn_class):
                super().__init__()
                self.conv = conv_class(3, 3, 3)
                self.bn = bn_class(3)

            def forward(self, x):
                x = self.bn(self.conv(x))
                counter = self.bn.num_batches_tracked
                return x + counter.to(dtype=x.dtype)

        m = M(self.conv_class, self.bn_class).train()
        example_inputs = self.example_inputs
        m = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(get_symmetric_quantization_config(is_qat=True))
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)

        counters = [
            n
            for n in m.graph.nodes
            if n.op == "get_attr" and "num_batches_tracked" in str(n.target)
        ]
        self.assertNotEqual(
            counters, [], "a read num_batches_tracked must survive the fold"
        )

    def _do_test_qat_conv_transpose_bn(self, has_relu: bool):
        # Use different in/out channel sizes to test if conv weight is
        # properly transposed in QAT pattern
        m = self._get_conv_bn_model(
            has_relu=has_relu,
            transpose=True,
            in_channels=3,
            out_channels=5,
            kernel_size=3,
        )
        self._verify_symmetric_xnnpack_qat_graph(
            m,
            self.example_inputs,
            has_relu=has_relu,
            verify_convert=True,
        )

    def test_qat_conv_transpose_bn(self):
        self._do_test_qat_conv_transpose_bn(has_relu=False)

    def test_qat_conv_transpose_bn_relu(self):
        self._do_test_qat_conv_transpose_bn(has_relu=True)

    def test_qat_conv_bn_per_channel_weight_bias(self):
        m = self._get_conv_bn_model()
        example_inputs = self.example_inputs
        m = torch.export.export(m, example_inputs, strict=True).module()
        quantizer = ConvBnDerivedBiasQuantizer(is_per_channel=True)
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)
        m = convert_pt2e(m)
        m(*example_inputs)

        # Expected graph:
        #      x -> q_tensor -> dq_tensor -> conv -> q_tensor -> dq_tensor -> output
        #  weight -> q_channel -> dq_channel /
        #    bias -> q_channel -> dq_channel /

        (conv_node, _, _) = _get_conv_bn_getitem_nodes(m)
        conv_op = conv_node.target
        conv_weight_dq_op = (
            torch.ops.quantized_decomposed.dequantize_per_channel.default
        )
        node_occurrence = {
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 2,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_channel.default
            ): 2,
        }
        node_list = [
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
            ns.call_function(conv_weight_dq_op),
            ns.call_function(conv_weight_dq_op),
            ns.call_function(conv_op),
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ),
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ),
        ]
        self.checkGraphModuleNodes(
            m,
            expected_node_list=node_list,
            expected_node_occurrence=node_occurrence,
        )

    def test_fold_bn_erases_bn_node(self):
        """
        Ensure the BN node is erased from the graph after folding
        it into conv in `convert_pt2e` even in train mode.
        """
        m = self._get_conv_bn_model(has_conv_bias=False, has_bn=True, has_relu=False)
        m = torch.export.export(m, self.example_inputs, strict=True).module()
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(
            get_symmetric_quantization_config(is_per_channel=False, is_qat=True),
        )
        m = prepare_qat_pt2e(m, quantizer)
        m = convert_pt2e(m)
        (conv_node, bn_node, _) = _get_conv_bn_getitem_nodes(m)
        self.assertTrue(conv_node is not None)
        self.assertTrue(bn_node is None)

    def _qat_warnings_after_decomposition(self, has_bn: bool, train: bool, **bn_kwargs):
        m = self._get_conv_bn_model(has_bn=False)
        if has_bn:
            m.bn = self.bn_class(3, **bn_kwargs)
        m.train(train)
        m = (
            torch.export.export(m, self.example_inputs, strict=True)
            .run_decompositions()
            .module()
        )
        quantizer = XNNPACKQuantizer()
        quantizer.set_global(
            get_symmetric_quantization_config(is_per_channel=False, is_qat=True),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prepare_qat_pt2e(m, quantizer)
        return [w for w in caught if "aten.convolution" in str(w.message)]

    def test_qat_conv_bn_after_decomposition_warns(self):
        """
        The QAT conv-bn fusion can't fuse a batch norm into the aten.convolution
        of a model decomposed to core ATen, so it warns that it's left unfused.
        Train mode, eval mode and track_running_stats=False each decompose the
        batch norm to a different op.
        """
        for train, bn_kwargs in [
            (True, {}),
            (False, {}),
            (True, {"track_running_stats": False}),
        ]:
            with self.subTest(train=train, **bn_kwargs):
                caught = self._qat_warnings_after_decomposition(
                    True, train, **bn_kwargs
                )
                self.assertEqual(len(caught), 1)

    def test_qat_conv_after_decomposition(self):
        """A decomposed conv without a batch norm has nothing to fuse."""
        self.assertEqual(self._qat_warnings_after_decomposition(False, True), [])


@skipIfNoQNNPACK
class TestQuantizePT2EQAT_ConvBn1d(TestQuantizePT2EQAT_ConvBn_Base):
    dim = 1
    example_inputs = (torch.randn(1, 3, 5),)
    conv_class = torch.nn.Conv1d
    conv_transpose_class = torch.nn.ConvTranspose1d
    bn_class = torch.nn.BatchNorm1d


@skipIfNoQNNPACK
class TestQuantizePT2EQAT_ConvBn2d(TestQuantizePT2EQAT_ConvBn_Base):
    dim = 2
    example_inputs = (torch.randn(1, 3, 5, 5),)
    conv_class = torch.nn.Conv2d
    conv_transpose_class = torch.nn.ConvTranspose2d
    bn_class = torch.nn.BatchNorm2d

    def test_qat_shared_qspec(self):
        """
        Test that nodes used in the keys of `input_qspec_map` refer to the
        new nodes after QAT fusion, not the old nodes that no longer exist.
        """
        m = DoubleConvBnModel()
        example_inputs = (torch.randn(1, 3, 5, 5),)
        m = torch.export.export(m, example_inputs, strict=True).module()
        old_nodes = set(m.graph.nodes)
        m = prepare_qat_pt2e(m, DoubleConvBnQuantizer())
        new_nodes = set(m.graph.nodes)
        old_nodes = old_nodes - new_nodes
        assert old_nodes.isdisjoint(new_nodes), "bad test setup"
        assert len(old_nodes) == 4, (
            f"bad test setup, old nodes should have 2 convs and 2 bns: {old_nodes}"
        )

        # first, gather a list of nodes to check from input and output qspecs
        nodes_to_check = set()
        for n in m.graph.nodes:
            annotations = n.meta.get("quantization_annotation")
            if annotations is None:
                continue
            nodes_to_check.update(list(annotations.input_qspec_map.keys()))
            for qspec in list(annotations.input_qspec_map.values()) + [
                annotations.output_qspec
            ]:
                if isinstance(qspec, SharedQuantizationSpec):
                    if isinstance(qspec.edge_or_node, torch.fx.Node):
                        nodes_to_check.add(qspec.edge_or_node)
                    else:
                        (src, dest) = qspec.edge_or_node
                        nodes_to_check.update([src, dest])

        # assert that none of the nodes refer to old nodes
        self.assertEqual(len(nodes_to_check), 5)
        num_batch_norm_nodes_checked = 0
        for n in nodes_to_check:
            if n.target == torch.ops.aten.batch_norm.default:
                num_batch_norm_nodes_checked += 1
            self.assertTrue(
                n not in old_nodes,
                f"found old node {n} in qspec, old nodes: {old_nodes}",
            )
            self.assertTrue(
                n in new_nodes, f"found node {n} in qspec not in new nodes: {new_nodes}"
            )
        assert num_batch_norm_nodes_checked == 2, (
            f"bad test setup, didn't check 2 bns, only checked these: {nodes_to_check}"
        )


def _is_conv_node(n: torch.fx.Node):
    return n.op == "call_function" and n.target in [
        torch.ops.aten.conv1d.default,
        torch.ops.aten.conv2d.default,
        torch.ops.aten.conv_transpose1d,
        torch.ops.aten.conv_transpose1d.default,
        torch.ops.aten.conv_transpose2d,
        torch.ops.aten.conv_transpose2d.input,
    ]


def _get_conv_bn_getitem_nodes(model: torch.fx.GraphModule):
    """
    Return a 3-tuple of (conv, bn, getitem) nodes from the graph.
    """
    model.graph.eliminate_dead_code()
    model.recompile()
    conv_node = None
    bn_node = None
    getitem_node = None
    for n in model.graph.nodes:
        if _is_conv_node(n):
            conv_node = n
        if n.target in (
            torch.ops.aten._native_batch_norm_legit.default,
            torch.ops.aten.batch_norm.default,
        ):
            bn_node = n
        if n.target == operator.getitem:
            getitem_node = n
    assert conv_node is not None, "bad test setup"
    return (conv_node, bn_node, getitem_node)


class DoubleConvBnModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 3, 3, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(3)
        self.conv2 = torch.nn.Conv2d(3, 3, 3, bias=False)
        self.bn2 = torch.nn.BatchNorm2d(3)

    def forward(self, x):
        x1 = self.conv1(x)
        x1 = self.bn1(x1)
        x2 = self.conv2(x)
        x2 = self.bn2(x2)
        return torch.cat((x1, x2))


class DoubleConvBnQuantizer(Quantizer):
    """
    Dummy quantizer that a model with double conv-bn, followed by a torch.cat
    of the two conv-bns.
    """

    def __init__(self):
        super().__init__()
        self.act_qspec = QuantizationSpec(
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=torch.per_tensor_affine,
            observer_or_fake_quant_ctr=default_fake_quant,
        )
        self.weight_qspec = QuantizationSpec(
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=torch.per_tensor_affine,
            observer_or_fake_quant_ctr=default_fake_quant,
        )

    def _get_all_nodes(self, model: torch.nn.Module) -> Tuple:
        """
        Return a 5-tuple of (conv1, bn1, conv2, bn2, cat) nodes.
        """
        conv1, bn1, conv2, bn2, cat = None, None, None, None, None
        for n in model.graph.nodes:
            if _is_conv_node(n):
                if conv1 is None:
                    conv1 = n
                else:
                    conv2 = n
            if n.target == torch.ops.aten.batch_norm.default:
                if bn1 is None:
                    bn1 = n
                else:
                    bn2 = n
            if n.target == torch.ops.aten.cat.default:
                cat = n
        assert conv1 is not None and bn1 is not None, "bad test setup"
        assert conv2 is not None and bn2 is not None, "bad test setup"
        assert cat is not None, "bad test setup"
        return (conv1, bn1, conv2, bn2, cat)

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        (conv1, bn1, conv2, bn2, cat) = self._get_all_nodes(model)
        conv1.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map={
                conv1.args[0]: self.act_qspec,
                conv1.args[1]: self.weight_qspec,
            },
            _annotated=True,
        )
        bn1.meta["quantization_annotation"] = QuantizationAnnotation(
            output_qspec=self.act_qspec,
            _annotated=True,
        )

        conv2.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map={
                conv2.args[0]: self.act_qspec,
                conv2.args[1]: self.weight_qspec,
            },
            _annotated=True,
        )
        bn2.meta["quantization_annotation"] = QuantizationAnnotation(
            output_qspec=self.act_qspec,
            _annotated=True,
        )
        cat.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map={
                bn1: SharedQuantizationSpec(bn1),
                bn2: SharedQuantizationSpec(bn2),
            },
            output_qspec=self.act_qspec,
            _annotated=True,
        )
        return model

    def validate(self, model: torch.fx.GraphModule):
        pass


class ConvBnInt32WeightQuantizer(Quantizer):
    """
    Dummy quantizer that annotates conv bn in such a way that the weights
    are quantized per channel to int32.
    """

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        conv_node, bn_node, getitem_node = _get_conv_bn_getitem_nodes(model)
        act_qspec = QuantizationSpec(
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=torch.per_tensor_affine,
            observer_or_fake_quant_ctr=default_fake_quant,
        )
        weight_qspec = QuantizationSpec(
            dtype=torch.int32,
            quant_min=0,
            quant_max=2**31 - 1,
            qscheme=torch.per_channel_affine,
            observer_or_fake_quant_ctr=FusedMovingAvgObsFakeQuantize.with_args(
                observer=MovingAveragePerChannelMinMaxObserver,
            ),
        )
        conv_node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map={
                conv_node.args[0]: act_qspec,
                conv_node.args[1]: weight_qspec,
            },
            _annotated=True,
        )

        # See NOTE [training ir has no getitem for bn node].
        bn_node.meta["quantization_annotation"] = QuantizationAnnotation(
            output_qspec=act_qspec,
            _annotated=True,
        )
        return model

    def validate(self, model: torch.fx.GraphModule):
        pass


class ConvBnDerivedBiasQuantizer(Quantizer):
    """
    Dummy quantizer that annotates conv bn in such a way that the bias qparams are
    derived from the conv input activation and weight qparams.
    """

    def __init__(self, is_per_channel: bool = False):
        super().__init__()
        self.is_per_channel = is_per_channel

    def _derive_bias_qparams_from_act_and_weight_qparams(self, obs_or_fqs):
        act_scale, _ = obs_or_fqs[0].calculate_qparams()
        weight_scale, _ = obs_or_fqs[1].calculate_qparams()
        if self.is_per_channel:
            bias_scale = act_scale * weight_scale
            bias_zero_point = torch.zeros_like(bias_scale, dtype=torch.int32)
        else:
            bias_scale = torch.tensor([act_scale * weight_scale], dtype=torch.float32)
            bias_zero_point = torch.tensor([0], dtype=torch.int32)
        return bias_scale, bias_zero_point

    def annotate(self, model: torch.fx.GraphModule) -> torch.fx.GraphModule:
        if self.is_per_channel:
            weight_qscheme = torch.per_channel_symmetric
            weight_fq = FusedMovingAvgObsFakeQuantize.with_args(
                observer=MovingAveragePerChannelMinMaxObserver,
            )
        else:
            weight_qscheme = torch.per_tensor_affine
            weight_fq = default_fake_quant
        conv_node, bn_node, getitem_node = _get_conv_bn_getitem_nodes(model)
        act_qspec = QuantizationSpec(
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=torch.per_tensor_affine,
            observer_or_fake_quant_ctr=default_fake_quant,
        )
        weight_qspec = QuantizationSpec(
            dtype=torch.uint8,
            quant_min=0,
            quant_max=255,
            qscheme=weight_qscheme,
            observer_or_fake_quant_ctr=weight_fq,
        )
        bias_qspec = DerivedQuantizationSpec(
            derived_from=[
                (conv_node.args[0], conv_node),
                (conv_node.args[1], conv_node),
            ],
            derive_qparams_fn=self._derive_bias_qparams_from_act_and_weight_qparams,
            dtype=torch.int32,
            quant_min=-(2**31),
            quant_max=2**31 - 1,
            qscheme=weight_qscheme,
            ch_axis=0 if self.is_per_channel else None,
        )
        conv_node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map={
                conv_node.args[0]: act_qspec,
                conv_node.args[1]: weight_qspec,
                conv_node.args[2]: bias_qspec,
            },
            _annotated=True,
        )

        # NOTE [training ir has no getitem for bn node].
        # getitem is None when we use the training IR. It outputs
        # aten.batch_norm.default, which do not need any getitem node.
        # In this case, we need to annotate on the batch norm node.
        # geteitem node should only be None if we are using training IR.

        bn_node.meta["quantization_annotation"] = QuantizationAnnotation(
            output_qspec=act_qspec,
            _annotated=True,
        )
        return model

    def validate(self, model: torch.fx.GraphModule):
        pass


@skipIfNoQNNPACK
class TestQuantizePT2EQATModels(PT2EQATTestCase):
    @skip_if_no_torchvision
    @skipIfNoQNNPACK
    def test_qat_resnet18(self):
        import torchvision

        with override_quantized_engine("qnnpack"):
            example_inputs = (torch.randn(1, 3, 224, 224),)
            m = torchvision.models.resnet18()
            self._verify_symmetric_xnnpack_qat_numerics(m, example_inputs)

    @skip_if_no_torchvision
    @skipIfNoQNNPACK
    def test_qat_mobilenet_v2(self):
        import torchvision

        with override_quantized_engine("qnnpack"):
            example_inputs = (torch.randn(1, 3, 224, 224),)
            m = torchvision.models.mobilenet_v2()
            self._verify_symmetric_xnnpack_qat_numerics(m, example_inputs)


class TestQuantizeMixQATAndPTQ(QuantizationTestCase):
    class TwoLinear(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear1 = torch.nn.Linear(16, 8, bias=False)
            self.linear2 = torch.nn.Linear(8, 8)

        def forward(self, x):
            return self.linear2(self.linear1(x))

    class QATPTQTestModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3)
            self.linears = TestQuantizeMixQATAndPTQ.TwoLinear()
            self.my_linear = torch.nn.Linear(8, 8)

        def forward(self, x):
            conv_out = self.conv(x)
            permute_out = torch.permute(conv_out, (0, 2, 3, 1))
            linear_out = self.linears(permute_out)
            my_linear_out = self.my_linear(linear_out)
            # Hardtanh doesnt get quantized via xnnpack quantizer in this test
            # because it relies on the propagation rules
            # Need to fix this
            return torch.nn.functional.hardtanh(my_linear_out)

    def _prepare_qat_linears(self, model):
        for name, child in model.named_children():
            if isinstance(child, (torch.nn.Linear, TestQuantizeMixQATAndPTQ.TwoLinear)):
                if isinstance(child, torch.nn.Linear):
                    in_channels = child.weight.size(1)
                else:
                    in_channels = child.linear1.weight.size(1)

                example_input = (torch.rand((1, in_channels)),)
                traced_child = torch.export.export(
                    child, example_input, strict=True
                ).module()
                quantizer = XNNPACKQuantizer()
                quantization_config = get_symmetric_quantization_config(
                    is_per_channel=True, is_qat=True
                )
                quantizer.set_global(quantization_config)
                traced_child_prepared = prepare_qat_pt2e(traced_child, quantizer)
                setattr(model, name, traced_child_prepared)
            else:
                self._prepare_qat_linears(child)

    def _convert_qat_linears(self, model):
        for name, child in model.named_children():
            if isinstance(child, torch.fx.GraphModule):
                torchao.quantization.pt2e.move_exported_model_to_eval(child)
                converted_child = convert_pt2e(child)
                setattr(model, name, converted_child)
            else:
                self._convert_qat_linears(child)

    @unittest.skip("Failing with AssertionError: Guard failed: x.size()[0] == 1")
    def test_mixing_qat_ptq(self):
        example_inputs = (torch.randn(2, 3, 4, 4),)
        model = TestQuantizeMixQATAndPTQ.QATPTQTestModule()

        self._prepare_qat_linears(model)

        model(*example_inputs)
        # must be fixed model.eval()
        self._convert_qat_linears(model)
        model(*example_inputs)

        model_pt2e = torch.export.export(model, example_inputs, strict=True).module()

        quantizer = XNNPACKQuantizer()
        quantizer.set_module_type(torch.nn.Linear, None)
        quantization_config = get_symmetric_quantization_config()
        quantizer.set_global(quantization_config)
        model_pt2e = prepare_pt2e(model_pt2e, quantizer)
        after_prepare_result_pt2e = model_pt2e(*example_inputs)  # noqa: F841
        model_pt2e = convert_pt2e(model_pt2e)
        quant_result_pt2e = model_pt2e(*example_inputs)  # noqa: F841

        exported_model = torch.export.export(model_pt2e, example_inputs, strict=True)

        node_occurrence = {
            # conv2d: 1 for act, 1 for weight, 1 for output
            # 3 x linear: 1 for act, 1 for output
            ns.call_function(
                torch.ops.quantized_decomposed.quantize_per_tensor.default
            ): 8,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_tensor.default
            ): 9,
            ns.call_function(
                torch.ops.quantized_decomposed.dequantize_per_channel.default
            ): 3,
            # There needs to be one for hardtanh
        }
        self.checkGraphModuleNodes(
            exported_model.graph_module, expected_node_occurrence=node_occurrence
        )


class TestFusedMovingAvgObsFakeQuantizeQParams(QuantizationTestCase):
    def _test_qparams_match_forward(self, per_channel: bool):
        """
        Test that calculate_qparams returns the same qparams that forward used.
        """
        if per_channel:
            observer_kwargs = {
                "observer": MovingAveragePerChannelMinMaxObserver,
                "qscheme": torch.per_channel_symmetric,
                "ch_axis": 0,
            }
            x = torch.tensor([[-1.149422, 2.533506], [0.3, -0.7]])
        else:
            observer_kwargs = {
                "observer": MovingAverageMinMaxObserver,
                "qscheme": torch.per_tensor_symmetric,
            }
            x = torch.tensor([-1.149422, 2.533506])

        # Call fake quantize forward, save qparams
        fq = FusedMovingAvgObsFakeQuantize(
            quant_min=-8,
            quant_max=7,
            dtype=torch.qint8,
            use_kernel_qparams=True,
            **observer_kwargs,
        )
        fq(x)
        scale, zero_point = fq.calculate_qparams()

        # Test against reference qparams
        ref_scale = torch.ones_like(fq.scale)
        ref_zero_point = torch.zeros_like(fq.zero_point)
        obs = fq.activation_post_process
        torch.fused_moving_avg_obs_fake_quant(
            x,
            torch.zeros_like(fq.observer_enabled),  # freeze the observer
            torch.ones_like(fq.fake_quant_enabled),
            obs.min_val.clone(),
            obs.max_val.clone(),
            ref_scale,
            ref_zero_point,
            obs.averaging_constant,
            obs.quant_min,
            obs.quant_max,
            fq.ch_axis,
            fq.is_per_channel,
            fq.is_symmetric_quant,
        )
        torch.testing.assert_close(scale, ref_scale, atol=0, rtol=0)
        torch.testing.assert_close(zero_point, ref_zero_point, atol=0, rtol=0)

        # The observer uses a different symmetric formula and should not match
        obs_scale, _ = obs.calculate_qparams()
        self.assertFalse(torch.equal(scale, obs_scale))

    def test_qparams_match_forward_per_tensor(self):
        self._test_qparams_match_forward(per_channel=False)

    def test_qparams_match_forward_per_channel(self):
        self._test_qparams_match_forward(per_channel=True)

    def test_qparams_use_kernel_qparams_through_quantizer(self):
        """
        Test that prepare and convert numerics can be aligned exactly through
        `use_kernel_qparams` in `FusedMovingAvgObsFakeQuantize`.
        """
        # Set `use_kernel_qparams` in the quantizer
        quantization_config = get_symmetric_quantization_config(
            is_per_channel=True, is_qat=True
        )
        weight = dataclasses.replace(
            quantization_config.weight,
            observer_or_fake_quant_ctr=FusedMovingAvgObsFakeQuantize.with_args(
                observer=MovingAveragePerChannelMinMaxObserver,
                use_kernel_qparams=True,
            ),
        )
        quantization_config = dataclasses.replace(quantization_config, weight=weight)
        quantizer = XNNPACKQuantizer().set_global(quantization_config)

        # Instantiate model and prepare it
        example_inputs = (torch.randn(1, 3, 5, 5),)
        m = torch.nn.Conv2d(3, 3, 3)
        m = torch.export.export(m, example_inputs, strict=True).module()
        m = prepare_qat_pt2e(m, quantizer)
        m(*example_inputs)

        # Grab kernel qparams and observer qparams
        weight_fqs = [
            mod
            for mod in m.modules()
            if isinstance(mod, FusedMovingAvgObsFakeQuantize) and mod.use_kernel_qparams
        ]
        self.assertEqual(len(weight_fqs), 1)
        weight_fq = weight_fqs[0]
        self.assertTrue(weight_fq.is_per_channel)
        expected_scale = weight_fq.scale.clone()
        obs_scale, _ = weight_fq.activation_post_process.calculate_qparams()

        # Assert that the converted model uses kernel qparams, not observer qparams
        m = convert_pt2e(m)
        scale_nodes = [
            n.args[1]
            for n in m.graph.nodes
            if n.target == torch.ops.quantized_decomposed.dequantize_per_channel.default
        ]
        self.assertEqual(len(scale_nodes), 1)
        converted_scale = getattr(m, scale_nodes[0].target)
        torch.testing.assert_close(converted_scale, expected_scale, atol=0, rtol=0)
        self.assertFalse(torch.equal(converted_scale, obs_scale))


@instantiate_parametrized_tests
class TestBNConvQAT(PT2EQATTestCase):
    class _Quantizer(Quantizer):
        def __init__(self, per_channel=True, share_output=False):
            self.config = get_symmetric_quantization_config(
                is_qat=True, is_per_channel=per_channel
            )
            self.share_output = share_output

        def annotate(self, model):
            for node in model.graph.nodes:
                if node.target not in {
                    torch.ops.aten.conv1d.default,
                    torch.ops.aten.conv2d.default,
                    torch.ops.aten.conv3d.default,
                    torch.ops.aten.convolution.default,
                }:
                    continue
                args = _get_all_arguments_as_kwargs(node)
                output_spec = self.config.output_activation
                if self.share_output:
                    output_spec = SharedQuantizationSpec((args["input"], node))
                input_specs = {
                    args["input"]: self.config.input_activation,
                    args["weight"]: self.config.weight,
                }
                if args["bias"] is not None:
                    input_specs[args["bias"]] = None
                node.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map=input_specs,
                    output_qspec=output_spec,
                    _annotated=True,
                )
            return model

        def validate(self, model):
            pass

    def _make_model(self, dim=2, bias=True, affine=True, output_bn=False):
        bn_class = (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d)[
            dim - 1
        ]
        conv_class = (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)[dim - 1]
        bn = bn_class(3, eps=1e-3, momentum=0.3, affine=affine)
        with torch.no_grad():
            bn.running_mean.copy_(torch.tensor([-1.0, 2.0, 3.0]))
            bn.running_var.copy_(torch.tensor([0.5, 1.5, 2.0]))
            if affine:
                bn.weight.copy_(torch.tensor([0.0, -0.75, 1.25]))
                bn.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))
        layers = [bn, conv_class(3, 4, 3, bias=bias)]
        if output_bn:
            layers.append(bn_class(4))
        return torch.nn.Sequential(*layers).train()

    def _prepare(self, model, inputs, **kwargs):
        exported = torch.export.export(
            copy.deepcopy(model), inputs, strict=True
        ).module()
        return prepare_qat_pt2e(exported, self._Quantizer(), **kwargs)

    def _bn_nodes(self, model):
        targets = {
            torch.ops.aten.batch_norm.default,
            torch.ops.aten._native_batch_norm_legit.default,
            torch.ops.aten._native_batch_norm_legit_no_training.default,
        }
        return [node for node in model.graph.nodes if node.target in targets]

    @parametrize(
        "dim,bias,affine", [(1, True, False), (2, False, True), (3, True, True)]
    )
    def test_bn_conv_qat_training(self, dim, bias, affine):
        eager = self._make_model(dim, bias, affine)
        inputs = (torch.randn((2, 3) + (6,) * dim),)
        prepared = self._prepare(eager, inputs, fuse_bn_conv=True)
        self.assertIsNone(
            _get_all_arguments_as_kwargs(self._bn_nodes(prepared)[0])["weight"]
        )
        for module in prepared.modules():
            if hasattr(module, "disable_fake_quant"):
                module.disable_fake_quant()
                module.disable_observer()
        for offset in (3.0, -2.0):
            eager.zero_grad()
            prepared.zero_grad()
            batch = torch.randn_like(inputs[0]) + offset
            x_ref = batch.clone().requires_grad_()
            x_qat = batch.clone().requires_grad_()
            expected = eager(x_ref)
            actual = prepared(x_qat)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            expected.square().mean().backward()
            actual.square().mean().backward()
            torch.testing.assert_close(x_qat.grad, x_ref.grad, atol=2e-5, rtol=2e-5)
            for name, parameter in eager.named_parameters():
                torch.testing.assert_close(
                    prepared.get_parameter(name).grad,
                    parameter.grad,
                    atol=2e-5,
                    rtol=2e-5,
                )
            for name, buffer in eager.named_buffers():
                torch.testing.assert_close(prepared.get_buffer(name), buffer)
        if affine:
            self.assertGreater(prepared.get_parameter("0.weight").grad[0].abs(), 1e-7)

    def test_bn_conv_qat_default_is_off(self):
        eager = self._make_model()
        inputs = (torch.randn(2, 3, 6, 6),)
        prepared = self._prepare(eager, inputs)
        bn = self._bn_nodes(prepared)[0]
        args = _get_all_arguments_as_kwargs(bn)
        self.assertIsNotNone(args["weight"])
        self.assertIsNotNone(args["bias"])
        conv = next(
            n for n in prepared.graph.nodes if n.target == torch.ops.aten.conv2d.default
        )
        weight_fq = _get_all_arguments_as_kwargs(conv)["weight"]
        self.assertEqual(weight_fq.args[0].op, "get_attr")

    def _freeze_observers_for_conversion_parity(self, prepared):
        for module in prepared.modules():
            if isinstance(module, FusedMovingAvgObsFakeQuantize):
                # Compare conversion to the qparams actually used by the fused
                # kernel, not the separate observer's slightly different formula.
                module.use_kernel_qparams = True
            if hasattr(module, "disable_observer"):
                module.disable_observer()

    @parametrize(
        "per_channel,bias,fold_quantize", [(False, True, False), (True, False, True)]
    )
    def test_bn_conv_qat_convert(self, per_channel, bias, fold_quantize):
        eager = self._make_model(bias=bias)
        inputs = (torch.randn(2, 3, 6, 6),)
        exported = torch.export.export(
            copy.deepcopy(eager), inputs, strict=True
        ).module()
        prepared = prepare_qat_pt2e(
            exported, self._Quantizer(per_channel), fuse_bn_conv=True
        )
        for offset in (1.0, -3.0, 2.0):
            prepared(inputs[0] + offset)
        self._freeze_observers_for_conversion_parity(prepared)
        torchao.quantization.pt2e.move_exported_model_to_eval(prepared)
        counter = prepared.get_buffer("0.num_batches_tracked").clone()
        expected = prepared(*inputs)
        torch.testing.assert_close(
            prepared.get_buffer("0.num_batches_tracked"), counter
        )
        converted = convert_pt2e(prepared, fold_quantize=fold_quantize)
        for node in prepared.graph.nodes:
            annotation = node.meta.get("quantization_annotation")
            if annotation is not None:
                self.assertTrue(
                    all(
                        src.graph is prepared.graph
                        for src in annotation.input_qspec_map
                    )
                )
        for node in converted.graph.nodes:
            annotation = node.meta.get("quantization_annotation")
            if annotation is not None:
                self.assertTrue(
                    all(
                        src.graph is converted.graph
                        for src in annotation.input_qspec_map
                    )
                )
        torch.testing.assert_close(converted(*inputs), expected, atol=1e-5, rtol=1e-5)
        self.assertEqual(self._bn_nodes(converted), [])
        conv = next(
            n
            for n in converted.graph.nodes
            if n.target == torch.ops.aten.conv2d.default
        )
        self.assertEqual(
            _get_all_arguments_as_kwargs(conv)["input"].target,
            torch.ops.quantized_decomposed.dequantize_per_tensor.default,
        )
        before = {name: value.clone() for name, value in converted.named_buffers()}
        converted(*inputs)
        for name, value in converted.named_buffers():
            torch.testing.assert_close(value, before[name])

    @parametrize("fold_quantize", [False, True])
    def test_bn_conv_qat_with_output_bn(self, fold_quantize):
        eager = self._make_model(output_bn=True)
        inputs = (torch.randn(2, 3, 6, 6),)
        exported = torch.export.export(
            copy.deepcopy(eager), inputs, strict=True
        ).module()
        quantizer = XNNPACKQuantizer().set_global(
            get_symmetric_quantization_config(is_qat=True, is_per_channel=True)
        )
        prepared = prepare_qat_pt2e(exported, quantizer, fuse_bn_conv=True)
        self.assertIsNone(
            _get_all_arguments_as_kwargs(self._bn_nodes(prepared)[0])["weight"]
        )
        conv = next(
            n for n in prepared.graph.nodes if n.target == torch.ops.aten.conv2d.default
        )
        conv.meta["quantization_tag"] = "bn_conv_bn"
        prepared(*inputs)
        self._freeze_observers_for_conversion_parity(prepared)
        torchao.quantization.pt2e.move_exported_model_to_eval(prepared)
        expected = prepared(*inputs)
        converted = convert_pt2e(prepared, fold_quantize=fold_quantize)
        self.assertEqual(self._bn_nodes(converted), [])
        conv = next(
            n
            for n in converted.graph.nodes
            if n.target == torch.ops.aten.conv2d.default
        )
        weight_dq = _get_all_arguments_as_kwargs(conv)["weight"]
        self.assertEqual(weight_dq.meta.get("quantization_tag"), "bn_conv_bn")
        bias = _get_all_arguments_as_kwargs(conv)["bias"]
        self.assertTrue(str(bias.target).startswith("_bn_conv_"))
        self.assertFalse(converted.get_parameter(str(bias.target)).requires_grad)
        weight_q = weight_dq.args[0]
        if fold_quantize:
            self.assertEqual(weight_q.op, "get_attr")
        else:
            weight = weight_q.args[0]
            self.assertFalse(converted.get_parameter(str(weight.target)).requires_grad)
            live = set(converted.graph.nodes)
            self.assertLessEqual(
                set(conv.meta["quantization_annotation"].input_qspec_map), live
            )
        torch.testing.assert_close(converted(*inputs), expected, atol=1e-5, rtol=1e-5)

    def test_bn_conv_qat_preserves_trained_qparams(self):
        eager = self._make_model()
        inputs = (torch.randn(2, 3, 6, 6),)
        prepared = self._prepare(eager, inputs, fuse_bn_conv=True)
        prepared(*inputs)
        conv = next(
            n for n in prepared.graph.nodes if n.target == torch.ops.aten.conv2d.default
        )
        weight_fq = _get_all_arguments_as_kwargs(conv)["weight"]
        conv.meta["target_dtype_info"] = {"weight_index": 1}
        observer = prepared.get_submodule(str(weight_fq.target))
        expected_scale, expected_zero_point = observer.calculate_qparams()
        expected_scale = expected_scale.clone()
        expected_zero_point = expected_zero_point.clone()
        self.assertEqual(observer.observer_enabled[0], 1)
        prepared.get_buffer("0.running_var").mul_(4)
        refresh_modes = []

        def record_refresh(module, _args):
            refresh_modes.append(int(module.observer_enabled[0]))

        with observer.register_forward_pre_hook(record_refresh):
            converted = convert_pt2e(prepared, fold_quantize=False)
        self.assertEqual(refresh_modes, [0])
        conv = next(
            n
            for n in converted.graph.nodes
            if n.target == torch.ops.aten.conv2d.default
        )
        dq = _get_all_arguments_as_kwargs(conv)["weight"]
        args = _get_all_arguments_as_kwargs(dq)
        actual_scale = converted.get_buffer(str(args["scales"].target))
        actual_zero_point = converted.get_buffer(str(args["zero_points"].target))
        torch.testing.assert_close(actual_scale, expected_scale, atol=0, rtol=0)
        torch.testing.assert_close(
            actual_zero_point, expected_zero_point, atol=0, rtol=0
        )
        self.assertEqual(observer.observer_enabled[0], 1)

    def test_bn_conv_qat_resolves_shared_bn_input(self):
        eager = self._make_model()
        inputs = (torch.randn(2, 3, 6, 6),)
        exported = torch.export.export(eager, inputs, strict=True).module()
        bn = self._bn_nodes(exported)[0]
        x = _get_all_arguments_as_kwargs(bn)["input"]
        output = (
            next(node for node in bn.users if node.target == operator.getitem)
            if isinstance(bn.meta["val"], tuple)
            else bn
        )

        class QuantizerWithSharedBN(self._Quantizer):
            def annotate(quantizer, model):
                super().annotate(model)
                bn.meta["quantization_annotation"] = QuantizationAnnotation(
                    input_qspec_map={x: quantizer.config.input_activation},
                    allow_implicit_sharing=False,
                    _annotated=True,
                )
                output.meta.setdefault(
                    "quantization_annotation", QuantizationAnnotation(_annotated=True)
                ).output_qspec = SharedQuantizationSpec((x, bn))
                conv = next(iter(output.users))
                conv.meta["quantization_annotation"].input_qspec_map[output] = (
                    SharedQuantizationSpec(output)
                )
                return model

        prepared = prepare_qat_pt2e(
            exported, QuantizerWithSharedBN(), fuse_bn_conv=True
        )
        bn = self._bn_nodes(prepared)[0]
        annotation = bn.meta["quantization_annotation"]
        self.assertTrue(bn.meta["bn_conv_qat_non_affine"])
        self.assertFalse(annotation.allow_implicit_sharing)
        self.assertIsInstance(annotation.input_qspec_map[x], QuantizationSpec)
        self.assertIs(_get_all_arguments_as_kwargs(bn)["input"].args[0], x)
        prepared(*inputs)

    def test_bn_conv_qat_skips_forward_qspec_dependency(self):
        class Model(torch.nn.Sequential):
            def forward(self, x):
                early = x.relu()
                return early, super().forward(x)

        class QuantizerWithEarlyUser(self._Quantizer):
            def annotate(self, model):
                super().annotate(model)
                early = next(
                    n
                    for n in model.graph.nodes
                    if n.target == torch.ops.aten.relu.default
                )
                conv = next(
                    n
                    for n in model.graph.nodes
                    if n.target == torch.ops.aten.conv2d.default
                )
                weight = _get_all_arguments_as_kwargs(conv)["weight"]
                weight.meta["quantization_annotation"] = QuantizationAnnotation(
                    output_qspec=self.config.weight, _annotated=True
                )
                early.meta["quantization_annotation"] = QuantizationAnnotation(
                    output_qspec=SharedQuantizationSpec(weight), _annotated=True
                )
                return model

        eager = Model(*self._make_model())
        inputs = (torch.randn(2, 3, 6, 6),)
        exported = torch.export.export(eager, inputs, strict=True).module()
        prepared = prepare_qat_pt2e(
            exported, QuantizerWithEarlyUser(per_channel=False), fuse_bn_conv=True
        )
        bn = self._bn_nodes(prepared)[0]
        self.assertIsNotNone(_get_all_arguments_as_kwargs(bn)["weight"])
        self.assertFalse(bn.meta.get("bn_conv_qat_non_affine"))
        prepared(*inputs)

    @parametrize("dtype,eps", [(torch.float32, 0.0), (torch.float16, 1e-3)])
    def test_bn_conv_qat_skips_unsupported_state(self, dtype, eps):
        eager = self._make_model().to(dtype)
        inputs = (torch.randn(2, 3, 6, 6, dtype=dtype),)
        exported = torch.export.export(eager, inputs, strict=True).module()
        bn = self._bn_nodes(exported)[0]
        args = _get_all_arguments_as_kwargs(bn)
        # Some export builds reject zero epsilon before prepare sees it.
        args["eps"] = eps
        _set_all_arguments_from_kwargs(bn, args)
        exported.recompile()
        prepared = prepare_qat_pt2e(exported, self._Quantizer(), fuse_bn_conv=True)
        bn = self._bn_nodes(prepared)[0]
        self.assertIsNotNone(_get_all_arguments_as_kwargs(bn)["weight"])
        self.assertFalse(bn.meta.get("bn_conv_qat_non_affine"))

    def test_bn_conv_qat_shared_qparams(self):
        eager = self._make_model()
        inputs = (torch.randn(2, 3, 6, 6),)
        exported = torch.export.export(
            copy.deepcopy(eager), inputs, strict=True
        ).module()
        prepared = prepare_qat_pt2e(
            exported, self._Quantizer(share_output=True), fuse_bn_conv=True
        )
        prepared(*inputs)
        self._freeze_observers_for_conversion_parity(prepared)
        torchao.quantization.pt2e.move_exported_model_to_eval(prepared)
        expected = prepared(*inputs)
        converted = convert_pt2e(prepared)
        self.assertEqual(self._bn_nodes(converted), [])
        torch.testing.assert_close(converted(*inputs), expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    run_tests()
