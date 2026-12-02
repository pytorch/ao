# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

import copy
import math
from dataclasses import dataclass, replace

import torch
from torch.fx import GraphModule, Node
from torch.fx.passes.shape_prop import _extract_tensor_metadata

from torchao.quantization.pt2e.prepare import _get_edge_or_node_to_qspec
from torchao.quantization.pt2e.qat_utils import (
    _update_special_qspecs_after_replacement,
)
from torchao.quantization.pt2e.quantizer import (
    DerivedQuantizationSpec,
    EdgeOrNode,
    QuantizationAnnotation,
    QuantizationSpecBase,
    SharedQuantizationSpec,
)
from torchao.quantization.pt2e.utils import (
    _fuse_bn_conv_weights,
    _get_all_arguments_as_kwargs,
    _get_bn_conv_fusion_nodes,
    _get_conv_bn_fusion_nodes,
    _get_tensor_constant_from_node,
    _set_all_arguments_from_kwargs,
    get_new_attr_name_with_prefix,
)

_BN_CONV_QAT_KEY = "bn_conv_qat"


@dataclass(frozen=True)
class _BnConvQATInfo:
    bn_name: str
    weight_name: str
    bias_name: str
    input_name: str
    parameters: dict[str, str | None]
    eps: float
    counter_updates: tuple[str, ...]


def _resolve_qspec(
    qspec: QuantizationSpecBase | None,
    *,
    removed_roots: set[EdgeOrNode] | None = None,
) -> QuantizationSpecBase | None:
    seen = set()
    while isinstance(qspec, SharedQuantizationSpec):
        reference = qspec.edge_or_node
        if removed_roots is not None and reference not in removed_roots:
            return qspec
        if reference in seen:
            raise ValueError("Cyclic shared quantization specification")
        seen.add(reference)
        if isinstance(reference, Node):
            annotation = reference.meta.get("quantization_annotation")
            qspec = annotation.output_qspec if annotation is not None else None
        else:
            source, destination = reference
            annotation = destination.meta.get("quantization_annotation")
            qspec = (
                annotation.input_qspec_map.get(source)
                if annotation is not None
                else None
            )
    return qspec


def _edge_qspec(annotation, source: Node):
    result = annotation.input_qspec_map.get(source)
    if result is None:
        producer = source.meta.get("quantization_annotation")
        result = producer.output_qspec if producer is not None else None
    return result


def _preparation_owner(point: EdgeOrNode) -> Node:
    return point if isinstance(point, Node) else point[1]


def _qspec_dependencies(
    qspec: QuantizationSpecBase | None,
) -> tuple[EdgeOrNode, ...]:
    if isinstance(qspec, SharedQuantizationSpec):
        return (qspec.edge_or_node,)
    if isinstance(qspec, DerivedQuantizationSpec):
        return tuple(qspec.derived_from)
    return ()


def _qspec_relocation_is_safe(
    m: GraphModule,
    bn_output: Node,
    raw_edge: tuple[Node, Node],
    weight_edge: tuple[Node, Node],
    input_spec: QuantizationSpecBase | None,
    weight_spec: QuantizationSpecBase | None,
) -> bool:
    bn, conv = raw_edge[1], weight_edge[1]
    routes: dict[EdgeOrNode, EdgeOrNode] = {
        bn_output: raw_edge,
        (bn_output, conv): raw_edge,
        weight_edge[0]: weight_edge,
    }
    specs = _get_edge_or_node_to_qspec(m)
    # Use the old weight edge as a stand-in: prepare visits the new weight
    # edge at the same Conv, before its output.
    removed = set(routes) | {bn}
    removed.update(
        point for point in specs if isinstance(point, tuple) and point[1] in (bn, conv)
    )
    moved = {raw_edge: input_spec, weight_edge: weight_spec}
    projected = {point: spec for point, spec in specs.items() if point not in removed}
    projected.update(moved)
    positions = {node: i for i, node in enumerate(m.graph.nodes)}

    def prepare_order(point: EdgeOrNode) -> tuple[int, bool]:
        # Equal ranks for a consumer's input edges intentionally reject
        # dependencies between such edges rather than guessing insertion order.
        return positions[_preparation_owner(point)], isinstance(point, Node)

    for point, spec in projected.items():
        for dependency in _qspec_dependencies(spec):
            if point not in moved and dependency not in removed:
                continue
            target = routes.get(dependency, dependency)
            # Don't rely on implicit sharing to satisfy a forward dependency.
            if projected.get(target) is None or prepare_order(target) >= prepare_order(
                point
            ):
                return False
    return True


def _relocated_qspecs(m, bn, bn_output, conv, bn_args, conv_args):
    raw = bn_args["input"]
    weight = conv_args["weight"]
    raw_edge = (raw, bn)
    annotation = conv.meta["quantization_annotation"]
    input_spec = _resolve_qspec(
        _edge_qspec(annotation, bn_output),
        removed_roots={bn_output, (bn_output, conv), raw_edge},
    )
    weight_spec = _resolve_qspec(
        _edge_qspec(annotation, weight), removed_roots={weight, (weight, conv)}
    )
    bn_annotation = bn.meta.get("quantization_annotation")
    if bn_annotation is not None:
        if any(
            bn_annotation.input_qspec_map.get(bn_args[name]) is not None
            for name in ("weight", "bias", "running_mean", "running_var")
        ):
            return None
        existing = bn_annotation.input_qspec_map.get(raw)
        if existing is not None and _resolve_qspec(existing) != _resolve_qspec(
            input_spec
        ):
            return None
        if isinstance(existing, SharedQuantizationSpec):
            if (
                isinstance(input_spec, SharedQuantizationSpec)
                and existing != input_spec
            ):
                return None
            input_spec = existing
    raw_annotation = raw.meta.get("quantization_annotation")
    if raw_annotation is not None and raw_annotation.output_qspec is not None:
        if _resolve_qspec(raw_annotation.output_qspec) != _resolve_qspec(input_spec):
            return None
    if _qspec_relocation_is_safe(
        m, bn_output, raw_edge, (weight, conv), input_spec, weight_spec
    ):
        return input_spec, weight_spec
    return None


def _counter_updates(m: GraphModule, running_mean: Node) -> tuple[str, ...] | None:
    target = str(running_mean.target)
    if not target.endswith("running_mean"):
        return ()
    counter_target = target.removesuffix("running_mean") + "num_batches_tracked"
    counters = m.graph.find_nodes(op="get_attr", target=counter_target)
    updates = []
    for counter in counters:
        for user in counter.users:
            if user.target != torch.ops.aten.add_.Tensor or user.users:
                return None
            if _get_all_arguments_as_kwargs(user)["other"] != 1:
                return None
            updates.append(user.name)
    return tuple(updates)


def _qat_state_supported(m: GraphModule, bn_args, conv_args) -> bool:
    if not bn_args.get("training", False):
        return False
    input_value = bn_args["input"].meta.get("val")
    if not isinstance(input_value, torch.Tensor) or input_value.dtype != torch.float32:
        return False
    if not isinstance(bn_args["momentum"], (float, int)):
        return False
    eps = bn_args["eps"]
    if not isinstance(eps, (float, int)) or not math.isfinite(eps) or eps <= 0:
        return False
    parameters = [conv_args["weight"], conv_args["bias"]]
    parameters.extend(
        bn_args[name] for name in ("weight", "bias", "running_mean", "running_var")
    )
    if any(
        _get_tensor_constant_from_node(param, m).dtype != torch.float32
        for param in parameters
        if param is not None
    ):
        return False
    for parameter in (conv_args["bias"], bn_args["weight"], bn_args["bias"]):
        if parameter is not None:
            qinfo = parameter.meta.get("quantization_annotation")
            if qinfo is not None and qinfo.output_qspec is not None:
                return False
    for name in ("running_mean", "running_var"):
        stat = bn_args[name]
        if len(stat.users) != 1:
            return False
        if len(m.graph.find_nodes(op="get_attr", target=stat.target)) != 1:
            return False
    return True


def _eligible_qat_pair(m: GraphModule, bn: Node):
    if _get_conv_bn_fusion_nodes(bn) is not None:
        return None
    pair = _get_bn_conv_fusion_nodes(bn, allow_training=True)
    if pair is None:
        return None
    conv, bn_output = pair
    annotation = conv.meta.get("quantization_annotation")
    if annotation is None or not annotation._annotated:
        return None
    conv_args = _get_all_arguments_as_kwargs(conv)
    if annotation.input_qspec_map.get(conv_args["bias"]) is not None:
        return None
    bn_args = _get_all_arguments_as_kwargs(bn)
    if not _qat_state_supported(m, bn_args, conv_args):
        return None
    if annotation.output_qspec is not None and any(
        user.target
        in (
            torch.ops.aten.batch_norm.default,
            torch.ops.aten._native_batch_norm_legit.default,
        )
        for user in conv.users
    ):
        return None
    qspecs = _relocated_qspecs(m, bn, bn_output, conv, bn_args, conv_args)
    if qspecs is None:
        return None
    updates = _counter_updates(m, bn_args["running_mean"])
    if updates is None:
        return None
    return conv, bn_output, updates, qspecs


def _build_qat_parameters(m: GraphModule, bn: Node, conv: Node, bn_output: Node):
    graph = m.graph
    bn_args = _get_all_arguments_as_kwargs(bn)
    conv_args = _get_all_arguments_as_kwargs(conv)
    weight = _get_tensor_constant_from_node(conv_args["weight"], m)
    weight_shape = (1, -1) + (1,) * (weight.ndim - 2)
    act_shape = weight_shape
    call = graph.call_function
    with graph.inserting_before(bn):
        mean = call(torch.ops.aten.detach.default, (bn_args["running_mean"],))
        mean = call(torch.ops.aten.clone.default, (mean,))
        var = call(torch.ops.aten.detach.default, (bn_args["running_var"],))
        var = call(torch.ops.aten.clone.default, (var,))
        std = call(torch.ops.aten.add.Tensor, (var, bn_args["eps"]))
        std = call(torch.ops.aten.sqrt.default, (std,))
    with graph.inserting_before(conv):
        scale = call(torch.ops.aten.reciprocal.default, (std,))
        if bn_args["weight"] is not None:
            scale = call(torch.ops.aten.mul.Tensor, (scale, bn_args["weight"]))
        shift = call(torch.ops.aten.mul.Tensor, (mean, scale))
        shift = call(torch.ops.aten.neg.default, (shift,))
        if bn_args["bias"] is not None:
            shift = call(torch.ops.aten.add.Tensor, (shift, bn_args["bias"]))
        scale = call(torch.ops.aten.reshape.default, (scale, weight_shape))
        scaled_weight = call(torch.ops.aten.mul.Tensor, (conv_args["weight"], scale))
        shift = call(torch.ops.aten.reshape.default, (shift, weight_shape))
        shifted_weight = call(torch.ops.aten.mul.Tensor, (conv_args["weight"], shift))
        fused_bias = call(
            torch.ops.aten.sum.dim_IntList,
            (shifted_weight, list(range(1, weight.ndim))),
        )
        if conv_args["bias"] is not None:
            fused_bias = call(
                torch.ops.aten.add.Tensor, (fused_bias, conv_args["bias"])
            )
        std = call(torch.ops.aten.reshape.default, (std, act_shape))
        mean = call(torch.ops.aten.reshape.default, (mean, act_shape))
        corrected = call(torch.ops.aten.mul.Tensor, (bn_output, std))
        corrected = call(torch.ops.aten.add.Tensor, (corrected, mean))
    return corrected, scaled_weight, fused_bias


def _qat_tensor_metadata(bn, bn_output, bn_args, conv_args, endpoints):
    values = {
        name: node.meta["val"] if node is not None else None
        for name, node in bn_args.items()
        if name in ("input", "weight", "bias", "running_mean", "running_var")
    }
    original_w = conv_args["weight"].meta["val"]
    mean = values["running_mean"].detach()
    std = torch.sqrt(values["running_var"].detach() + bn_args["eps"])
    shape = (1, -1) + (1,) * (original_w.ndim - 2)
    with torch.enable_grad():
        scale = std.reciprocal()
        if values["weight"] is not None:
            scale = scale * values["weight"]
        shift = -mean * scale
        if values["bias"] is not None:
            shift = shift + values["bias"]
        weight = original_w * scale.reshape(shape)
        bias = (original_w * shift.reshape(shape)).sum(tuple(range(1, original_w.ndim)))
        if conv_args["bias"] is not None:
            bias = bias + conv_args["bias"].meta["val"]
        normalized = bn_output.meta["val"].detach()
        normalized.requires_grad_(values["input"].requires_grad)
        corrected = normalized * std.reshape(shape) + mean.reshape(shape)
    references = (bn_args["input"], conv_args["weight"], conv_args["weight"])
    for node, value, reference in zip(endpoints, (corrected, weight, bias), references):
        node.meta = copy.copy(reference.meta)
        node.meta.pop("quantization_annotation", None)
        node.meta["val"] = value
        node.meta["tensor_meta"] = _extract_tensor_metadata(value)
    bn_output.meta["val"] = normalized
    if bn_output is not bn:
        bn.meta["val"] = (normalized, *bn.meta["val"][1:])


def _capture_qat_info(bn, bn_args, conv_args, endpoints, updates):
    corrected, weight, bias = endpoints
    targets = {"conv_" + name: conv_args[name] for name in ("weight", "bias")}
    targets.update(
        {
            name: bn_args[name]
            for name in ("weight", "bias", "running_mean", "running_var")
        }
    )
    parameters = {
        name: str(node.target) if node is not None else None
        for name, node in targets.items()
    }
    return _BnConvQATInfo(
        bn.name,
        weight.name,
        bias.name,
        corrected.name,
        parameters,
        bn_args["eps"],
        updates,
    )


def _rewrite_qat_pair(
    m: GraphModule, bn: Node, conv: Node, bn_output: Node, updates, qspecs
):
    bn_args = _get_all_arguments_as_kwargs(bn)
    conv_args = _get_all_arguments_as_kwargs(conv)
    original_annotation = conv.meta["quantization_annotation"]
    input_spec, weight_spec = qspecs
    corrected, weight, bias = _build_qat_parameters(m, bn, conv, bn_output)
    _qat_tensor_metadata(bn, bn_output, bn_args, conv_args, (corrected, weight, bias))
    references: dict[EdgeOrNode, EdgeOrNode] = {
        bn_output: (bn_args["input"], bn),
        (bn_output, conv): (bn_args["input"], bn),
        conv_args["weight"]: (weight, conv),
        (conv_args["weight"], conv): (weight, conv),
    }
    if conv_args["bias"] is not None:
        references[(conv_args["bias"], conv)] = (bias, conv)
    weight_annotation = conv_args["weight"].meta.get("quantization_annotation")
    if weight_annotation is not None:
        conv_args["weight"].meta["quantization_annotation"] = replace(
            weight_annotation, output_qspec=None
        )
    conv.meta[_BN_CONV_QAT_KEY] = _capture_qat_info(
        bn, bn_args, conv_args, (corrected, weight, bias), updates
    )
    output_annotation = bn_output.meta.get("quantization_annotation")
    if output_annotation is not None:
        bn_output.meta["quantization_annotation"] = replace(
            output_annotation, output_qspec=None
        )
    bn.meta["bn_conv_qat_non_affine"] = True
    bn.meta["quantization_annotation"] = replace(
        bn.meta.get("quantization_annotation", QuantizationAnnotation()),
        input_qspec_map={bn_args["input"]: input_spec},
        output_qspec=None,
        _annotated=True,
    )
    bn_args["weight"] = bn_args["bias"] = None
    _set_all_arguments_from_kwargs(bn, bn_args)
    conv_args.update(input=corrected, weight=weight, bias=bias)
    _set_all_arguments_from_kwargs(conv, conv_args)
    conv.meta["quantization_annotation"] = replace(
        original_annotation,
        input_qspec_map={corrected: None, weight: weight_spec, bias: None},
    )
    for node in m.graph.nodes:
        _update_special_qspecs_after_replacement(node, {}, references)


def _fuse_bn_conv_qat(m: GraphModule) -> GraphModule:
    """Rewrite eligible BN-to-Conv pairs for quantization-aware training.

    Run after quantizer annotation and before observer/fake-quant insertion.
    Mutates the graph in place, preserving BN's batch-statistic updates and
    gradients to the original Conv and BN affine parameters. Quantization
    moves to the raw input and effective folded weight, not the corrected
    training intermediate. Pairs are marked for ``_fold_bn_conv_qat``.

    Supports tracked FP32 training BN, literal momentum, positive finite
    epsilon, float bias, and private unpadded groups=1 Conv parameters.
    Unsupported pairs or unsafe quantization dependencies are left unchanged.

    Args:
        m: Exported GraphModule with quantizer annotations.

    Returns:
        The same GraphModule, with eligible pairs rewritten.
    """
    targets = {
        torch.ops.aten.batch_norm.default,
        torch.ops.aten._native_batch_norm_legit.default,
        torch.ops.aten._native_batch_norm_legit_no_training.default,
    }
    changed = False
    for bn in list(m.graph.nodes):
        if bn.target not in targets:
            continue
        pair = _eligible_qat_pair(m, bn)
        if pair is not None:
            _rewrite_qat_pair(m, bn, *pair)
            changed = True
    if changed:
        m.graph.lint()
        m.recompile()
    return m


def _materialize_parameters(m: GraphModule, nodes, info: _BnConvQATInfo):
    attrs = {n.target: n for n in m.graph.nodes if n.op == "get_attr"}
    values = {
        name: _get_tensor_constant_from_node(attrs[target], m)
        if target is not None
        else None
        for name, target in info.parameters.items()
    }
    weight, bias = _fuse_bn_conv_weights(
        values["conv_weight"],
        values["conv_bias"],
        values["running_mean"],
        values["running_var"],
        info.eps,
        values["weight"],
        values["bias"],
    )
    for name, value in ((info.weight_name, weight), (info.bias_name, bias)):
        original = nodes[name]
        # The downstream Conv->BN fold reassigns these attributes as parameters.
        attr = get_new_attr_name_with_prefix("_bn_conv_")(m)
        m.register_parameter(
            attr, torch.nn.Parameter(value.detach(), requires_grad=False)
        )
        with m.graph.inserting_before(original):
            constant = m.graph.get_attr(attr)
        constant.meta = copy.copy(original.meta)
        for user in original.users:
            if user.op == "call_module":
                observer = m.get_submodule(str(user.target))
                if hasattr(observer, "disable_observer"):
                    observer.disable_observer()
        original.replace_all_uses_with(constant)
        references = {original: constant}
        for node in m.graph.nodes:
            _update_special_qspecs_after_replacement(node, references)


def _copy_qat_model(m: GraphModule) -> GraphModule:
    original = {node.name: node for node in m.graph.nodes}
    result = copy.deepcopy(m)
    replacements = {original[node.name]: node for node in result.graph.nodes}
    for node in result.graph.nodes:
        annotation = node.meta.get("quantization_annotation")
        if annotation is not None:
            node.meta["quantization_annotation"] = replace(
                annotation, input_qspec_map=dict(annotation.input_qspec_map)
            )
            _update_special_qspecs_after_replacement(node, replacements)
    return result


def _fold_bn_conv_qat(m: GraphModule) -> GraphModule:
    """Finalize marked BN-to-Conv QAT pairs for inference.

    Run on the prepared/trained model before fake-quant modules become Q/DQ.
    Works on a copy when markers exist, remapping annotations to copied nodes.
    Materializes frozen Conv parameters from the final BN running statistics
    while preserving trained weight qparams. Bypasses BN through its actual
    raw-input edge, including any inserted fake quantizer, and removes the
    private BN, correction arithmetic, and counter updates.

    Args:
        m: Prepared/trained GraphModule containing BN-to-Conv QAT markers.

    Returns:
        A copied GraphModule with marked pairs folded, or ``m`` unchanged
        when no pairs are marked.
    """
    if not any(_BN_CONV_QAT_KEY in n.meta for n in m.graph.nodes):
        return m
    m = _copy_qat_model(m)
    nodes = {node.name: node for node in m.graph.nodes}
    for conv in list(m.graph.nodes):
        info = conv.meta.pop(_BN_CONV_QAT_KEY, None)
        if info is None:
            continue
        bn = nodes[info.bn_name]
        weight_fq = _get_all_arguments_as_kwargs(conv)["weight"]
        if weight_fq.op == "call_module":
            observer = m.get_submodule(str(weight_fq.target))
            if hasattr(observer, "disable_observer"):
                observer.disable_observer()
        _materialize_parameters(m, nodes, info)
        raw_input = _get_all_arguments_as_kwargs(bn)["input"]
        corrected = nodes[info.input_name]
        conv.replace_input_with(corrected, raw_input)
        annotation = conv.meta.get("quantization_annotation")
        bn_annotation = bn.meta["quantization_annotation"]
        raw_source, input_spec = next(iter(bn_annotation.input_qspec_map.items()))
        if annotation is not None:
            annotation.input_qspec_map.pop(corrected, None)
            annotation.input_qspec_map[raw_source] = input_spec
        references = {(raw_source, bn): (raw_source, conv)}
        for node in m.graph.nodes:
            _update_special_qspecs_after_replacement(node, {}, references)
        for name in info.counter_updates:
            m.graph.erase_node(nodes[name])
        m.graph.eliminate_dead_code()
        if bn in m.graph.nodes:
            m.graph.erase_node(bn)
    m.graph.eliminate_dead_code()
    m.graph.lint()
    m.recompile()
    return m
