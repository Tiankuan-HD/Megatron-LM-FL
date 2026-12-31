# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Choose a common expert execution path before sending any routed payload."""

from __future__ import annotations

import logging
import os
import struct
from collections import Counter
from dataclasses import dataclass

import torch
import torch.distributed as dist

from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.moe.moe_utils import get_capacity
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.core.utils import ensure_params_ready
from megatron.plugin.platform import get_platform

_LOG = logging.getLogger(__name__)
PROTOCOL_VERSION = 3
_ROUTING_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_VOTE_WIDTH = 96
# Keep the failing operation name even when only a remote rank lacks a binding.
# Diagnostics never control execution. Candidate bits are separate fields.
_REASON = struct.Struct("<8q")
# These exceptions are only handled while inspecting local modules and providers.
# Never wrap a group probe, collective, or the execution of an operation in this catch.
_LOCAL_PROBE_ERRORS = (
    ImportError,
    AttributeError,
    TypeError,
    ValueError,
    OSError,
    RuntimeError,
    IndexError,
    KeyError,
    OverflowError,
)


@dataclass(frozen=True)
class _Decision:
    """One EP vote for one complete forward. A non-empty reason selects ordinary MoE."""

    reason: str
    plain_backward_safe: bool
    num_out_tokens: int | None = None
    unfused_permutation: bool = False


def mc2_switch() -> int:
    """Encode invalid values for collective rejection after the EP vote."""
    return {"0": 0, "1": 1}.get(os.getenv("NPU_MOE_MC2", "0"), -1)


def te_protocol() -> int:
    """Return zero for TE without this protocol and -1 for unknown versions."""
    try:
        from transformer_engine.pytorch import ep
    except (ImportError, AttributeError, RuntimeError, OSError):
        return 0
    version = getattr(ep, "MOE_PROTOCOL_VERSION", 0)
    return version if type(version) is int and version in (0, PROTOCOL_VERSION) else -1


def check_switch(votes: torch.Tensor) -> None:
    """Reject invalid MC2 switches on every EP rank."""
    if (votes < 0).any():
        raise ValueError("NPU_MOE_MC2 must be 0 or 1")


def _record(layer, dtype, mode, stage, reason=""):
    """Keep per-layer diagnostics without caching the decision for the next batch."""
    dispatcher, config = layer.token_dispatcher, layer.config
    key = (mode, stage, reason)
    stats = getattr(layer, "_npu_moe_statistics", None)
    if stats is None:
        stats = layer._npu_moe_statistics = Counter()
    stats[key] += 1
    if stats[key] == 1:
        _LOG.info(
            "MoE layer=%s ep_rank=%s P=%s L=%s K=%s H=%s F=%s dtype=%s mode=%s stage=%s reason=%s",
            layer.layer_number,
            dispatcher.ep_rank,
            dispatcher.ep_size,
            dispatcher.num_local_experts,
            config.moe_router_topk,
            config.hidden_size,
            config.moe_ffn_hidden_size,
            dtype,
            mode,
            stage,
            reason,
        )


def _reason_fields(reason):
    return _REASON.unpack(reason.encode("utf-8")[: _REASON.size].ljust(_REASON.size, b"\0"))


def _group_reason(records, default):
    reasons = {
        _REASON.pack(*row).rstrip(b"\0").decode("utf-8", errors="replace")
        for row in records.tolist()
        if any(row)
    }
    return ",".join(sorted(reasons)) or default


def _dispatcher_rejection(dispatcher):
    if type(dispatcher) is not MoEAlltoAllTokenDispatcher:
        return "custom_dispatcher"
    config = dispatcher.config
    # This is the expert tensor-parallel size, independent of ordinary model TP.
    if dispatcher.tp_size != 1:
        return "expert_tensor_parallel"
    if config.cuda_graph_impl != "none" or config.overlap_moe_expert_parallel_comm:
        return "graph_or_communication_overlap"
    if (
        config.moe_expert_capacity_factor is not None
        or config.moe_expert_rank_capacity_factor is not None
        or config.moe_pad_expert_input_to_capacity
    ):
        return "expert_capacity_or_padding"
    if config.moe_router_padding_for_quantization or config.moe_paged_stash:
        return "quantization_padding_or_paged_stash"
    return ""


def _supported_hooks(experts):
    # The fused sequence bypasses the experts' forward methods. DDP is the only
    # pre-hook whose semantics we reproduce, via ensure_params_ready below.
    hooks = torch.nn.modules.module
    if (
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    ):
        return False
    for module in experts.modules():
        if module._forward_hooks or module._backward_hooks or module._backward_pre_hooks:
            return False
        for hook in module._forward_pre_hooks.values():
            if (
                getattr(hook, "__module__", None)
                != "megatron.core.distributed.distributed_data_parallel"
                or getattr(hook, "__qualname__", None)
                != "DistributedDataParallel._make_forward_pre_hook.<locals>.hook"
            ):
                return False
    return True


def _expert_rejection(layer, x):
    """Check every module and hook that the joint operation bypasses."""
    dispatcher, config, experts = layer.token_dispatcher, layer.config, layer.experts
    reason = _dispatcher_rejection(dispatcher)
    if reason:
        return reason
    if not layer.training:
        return "inference"
    if type(experts) is not TEGroupedMLP or "forward" in vars(experts):
        return "custom_expert_module"
    if experts._with_fused_impl:
        return "local_mlp_fuser"
    if not _supported_hooks(experts):
        return "expert_hooks"
    if config.fp8 or config.fp4:
        return "quantized_experts"
    if config.cpu_offloading or experts.offload_expert_fc1 or experts.offload_moe_act:
        return "expert_activation_offload"
    if (
        config.gradient_accumulation_fusion
        or config.delay_wgrad_compute
        or config.overlap_dispatch_backward_with_experts_wgrad
    ):
        return "incompatible_weight_gradient"
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelGroupedLinear,
        TEGroupedLinear,
        TERowParallelGroupedLinear,
    )

    local = dispatcher.num_local_experts
    hidden, ffn = config.hidden_size, config.moe_ffn_hidden_size
    for linear, expected, inputs, outputs in (
        (experts.linear_fc1, TEColumnParallelGroupedLinear, hidden, 2 * ffn),
        (experts.linear_fc2, TERowParallelGroupedLinear, ffn, hidden),
    ):
        if (
            type(linear) not in (TEGroupedLinear, expected)
            or type(linear).forward is not TEGroupedLinear.forward
            or "forward" in vars(linear)
        ):
            return "custom_linear"
        if not getattr(linear, "_mg_dense_grouped_weight", False):
            return "requires_dense_weights"
        if (
            not linear.single_grouped_weight
            or linear.num_gemms != local
            or linear.in_features != inputs
            or linear.out_features != outputs
            or linear.use_bias
            or linear.delay_wgrad_compute
            or linear.fuse_wgrad_accumulation
        ):
            return "linear_layout_or_gradient"
        weight = linear.weight
        if (
            not isinstance(weight, torch.nn.Parameter)
            or weight.shape != (local, outputs, inputs)
            or weight.device != x.device
            or weight.dtype != x.dtype
            or not weight.is_contiguous()
            or getattr(weight, "quantizer", None) is not None
        ):
            return "expert_weight_shape_layout_or_dtype"
    return _layer_rejection(layer)


def _layer_rejection(layer):
    """Only the standard gated MLP and one application of FP32 probabilities are supported."""
    config, experts = layer.config, layer.experts
    if config.moe_latent_size or config.add_bias_linear or config.moe_apply_probs_on_input:
        return "latent_bias_or_input_weighting"
    clamp = config.activation_func_clamp_value
    if layer.moe_layer_recompute or experts.activation_recompute:
        return "selective_recompute"
    if layer.shared_expert_overlap:
        return "shared_expert_overlap"
    if (
        not config.gated_linear_unit
        or config.activation_func is not torch.nn.functional.silu
        or experts.activation_func is not torch.nn.functional.silu
        or config.glu_linear_offset != 0
        or config.moe_mlp_glu_interleave_size is not None
        or config.activation_func_fp8_input_store
        or config.use_te_activation_func
    ):
        return "unsupported_activation"
    if config.moe_router_dtype != "fp32":
        return "router_weighting"
    if clamp is not None and not 0 < clamp < float("inf"):
        return "invalid_clamp"
    return ""


def _mc2_alignment():
    # Existing deployment profiles qualify the original 256-row buffer layout.
    return 256 if os.getenv("NVTE_MOE_MC2_PROFILE") else 1


def _capability_spec(layer, dtype):
    from transformer_engine.pytorch.ep import EpConfig

    dispatcher, config = layer.token_dispatcher, layer.config
    return EpConfig(
        ep_group=dispatcher.ep_group,
        num_local_experts=dispatcher.num_local_experts,
        hidden_dim=config.hidden_size,
        top_k=config.moe_router_topk,
        ffn_dim=config.moe_ffn_hidden_size,
        alignment=_mc2_alignment(),
        clamp_value=config.activation_func_clamp_value,
        preserve_fp32_scales=True,
        payload_dtype=dtype,
        gated_linear_unit=config.gated_linear_unit,
    )


def _local_moe_probe(layer, x):
    """Check Megatron eligibility. TE resolves its policy and operands in preflight."""
    try:
        from transformer_engine.pytorch import ops
        from transformer_engine.pytorch.ep import (
            EpBuffer,
            EpConfig,
            MoeOverlapUnsupported,
            moe_preflight_exchange,
            query_moe_capabilities,
            reject_moe_preflight,
        )

        if not issubclass(MoeOverlapUnsupported, RuntimeError) or not all(
            callable(op)
            for op in (
                EpBuffer.from_config,
                EpConfig,
                moe_preflight_exchange,
                query_moe_capabilities,
                reject_moe_preflight,
                ops.MoeDispatch,
                ops.GroupedLinear,
                ops.ScaledSwiGLU,
                ops.MoeCombine,
                ops.Sequential,
            )
        ):
            return "five_op_api_unavailable"
        return _expert_rejection(layer, x)
    except _LOCAL_PROBE_ERRORS as exc:
        # A missing optional TE API is local information, never a collective failure.
        return f"five_op_api_unavailable:{type(exc).__name__}"


def _gather_votes(group, record):
    """Keep the wire width independent of model shape, batch and local eligibility."""
    votes = record.new_empty(group.size() * record.numel())
    dist.all_gather_into_tensor(votes, record, group=group)
    return votes.view(group.size(), -1).cpu()


def _vote_device(group):
    """Use the EP backend device even when this rank's local input is malformed."""
    if dist.get_backend(group) == "gloo":
        return torch.device("cpu")
    platform = get_platform()
    return platform.device(platform.current_device())


def _valid_routing_layout(config, x, probs, routing_map):
    return (
        isinstance(x, torch.Tensor)
        and isinstance(probs, torch.Tensor)
        and isinstance(routing_map, torch.Tensor)
        and x.ndim >= 2
        and config.hidden_size > 0
        and x.shape[-1] == config.hidden_size
        and probs.shape
        == routing_map.shape
        == (x.numel() // config.hidden_size, config.num_moe_experts)
        and x.device == probs.device == routing_map.device
        and x.layout == probs.layout == routing_map.layout == torch.strided
        and routing_map.dtype == torch.bool
        and probs.dtype in _ROUTING_DTYPES
        and x.dtype in _ROUTING_DTYPES
    )


def _backward_participation(layer, x, probs):
    """The joint backward always communicates. The ordinary graph has separate edges."""
    if not torch.is_grad_enabled():
        return (0, 0, 0)
    dx = isinstance(x, torch.Tensor) and x.requires_grad
    dp = isinstance(probs, torch.Tensor) and probs.requires_grad
    if layer.config.moe_latent_size:
        dx = dx or any(p.requires_grad for p in layer.fc1_latent_proj.parameters())
    any_grad = dx or dp or any(p.requires_grad for p in layer.experts.parameters())
    return tuple(map(int, (any_grad, dx, dp)))


def _float_bits(value):
    """Encode an exact double in one signed word of the shared record."""
    return struct.unpack("!q", struct.pack("!d", value or 0.0))[0]


def _route_checks(config, is_hash, probs, routing_map, capacity):
    """Launch the three route checks before probing TE. Read them only in the EP vote."""
    missing = None
    if config.moe_pad_expert_input_to_capacity:
        # The ordinary dispatcher uses equal splits without gathering counts.
        counts = routing_map.sum(dim=0, dtype=torch.int32)
        valid = (counts == capacity).all()
    else:
        k = config.moe_router_topk
        rows = routing_map.sum(dim=1, dtype=torch.int32)
        if is_hash or config.moe_expert_capacity_factor is not None:
            valid = (rows <= k).all()
            if config.moe_permute_fusion and rows.numel():
                valid = valid & rows.any()
            # Repeated hash IDs collapse into one boolean slot. With rows <= K,
            # the local deficit also tells every peer whether MC2 must decline.
            missing = (k - rows).sum()
        else:
            valid = (rows == k).all()

    zero = None
    if (
        config.moe_permute_fusion
        and not config.moe_router_padding_for_quantization
        and torch.is_grad_enabled()
        and probs.requires_grad
    ):
        # Fused permutation clears zero-weight inputs needed for dP. The capacity
        # mask cannot distinguish padding from a selected weight rounded to zero.
        zero = (routing_map & (probs == 0)).any()
    return valid, missing, zero


def _local_moe_vote(layer, x, probs, routing_map):
    """Build a fixed-width vote even on ranks that cannot construct the TE sequence."""
    dispatcher, config = layer.token_dispatcher, layer.config
    group = dispatcher.ep_group
    switch = mc2_switch()
    version = te_protocol() if switch == 1 else 0
    valid = _valid_routing_layout(config, x, probs, routing_map)
    vote_device = _vote_device(group)
    start = group.rank() * dispatcher.num_local_experts
    k = config.moe_router_topk
    factor = config.moe_expert_capacity_factor
    padded = config.moe_pad_expert_input_to_capacity
    is_hash = getattr(dispatcher, "is_hash_layer", False)
    valid = (
        valid
        and x.device == vote_device
        and group.size() == dispatcher.ep_size == config.expert_model_parallel_size
        and group.rank() == dispatcher.ep_rank
        and config.num_moe_experts == dispatcher.num_local_experts * group.size()
        and list(dispatcher.local_expert_indices)
        == list(range(start, start + dispatcher.num_local_experts))
        and 0 < k <= config.num_moe_experts
        and dispatcher.num_experts == config.num_moe_experts
        and dispatcher.config.moe_router_topk == k
        and dispatcher.config.moe_permute_fusion == config.moe_permute_fusion
        and dispatcher.config.moe_expert_capacity_factor == factor
        and dispatcher.config.moe_router_padding_for_quantization
        == config.moe_router_padding_for_quantization
        and dispatcher.drop_and_pad == dispatcher.config.moe_pad_expert_input_to_capacity == padded
        and (not padded or (factor is not None and dispatcher.moe_expert_capacity_factor == factor))
    )
    # Uneven token counts are legal. Only fixed-capacity dispatch requires
    # the same per-peer split on every rank.
    capacity = 0
    if valid:
        if padded:
            capacity = get_capacity(routing_map.size(0) * k, config.num_moe_experts, factor)
        checks = _route_checks(config, is_hash, probs, routing_map, capacity)
    else:
        checks = (torch.tensor(False, device=vote_device), None, None)
    candidate = (
        valid and switch == 1 and version == PROTOCOL_VERSION and probs.dtype == torch.float32
    )
    reason = _local_moe_probe(layer, x) if candidate else ""
    backward = _backward_participation(layer, x, probs)
    common = [
        PROTOCOL_VERSION,
        version,
        layer.layer_number or 0,
        group.size(),
        config.num_moe_experts,
        dispatcher.num_local_experts,
        k,
        config.hidden_size,
        config.moe_ffn_hidden_size or 0,
        config.moe_latent_size or 0,
        dispatcher.tp_size,
        _ROUTING_DTYPES.index(x.dtype) if valid else -1,
        _ROUTING_DTYPES.index(probs.dtype) if valid else -1,
        int(is_hash),
        int(config.gated_linear_unit),
        int(config.activation_func_clamp_value is not None),
        _float_bits(config.activation_func_clamp_value),
        int(config.moe_permute_fusion),
        int(config.moe_pad_expert_input_to_capacity),
        int(layer.shared_expert_overlap),
        int(layer.training),
        int(config.moe_expert_capacity_factor is not None),
        int(bool(config.moe_router_padding_for_quantization)),
        int(config.overlap_moe_expert_parallel_comm),
        int(config.moe_apply_probs_on_input),
        config.moe_mlp_glu_interleave_size or 0,
        int(config.activation_func is torch.nn.functional.silu),
        int(config.cuda_graph_impl == "none"),
        int(config.moe_expert_rank_capacity_factor is not None),
        int(config.overlap_dispatch_backward_with_experts_wgrad),
        int(config.moe_paged_stash),
        int(config.add_bias_linear),
        int(config.fp8 is not None and bool(config.fp8)),
        int(bool(config.fp4)),
        int(config.use_te_activation_func),
        int(config.bias_activation_fusion),
        int(config.gradient_accumulation_fusion),
        int(config.delay_wgrad_compute),
        int(layer.moe_layer_recompute),
        _float_bits(config.glu_linear_offset),
        _float_bits(factor),
        _float_bits(config.moe_expert_rank_capacity_factor),
        capacity,
    ]
    # Keep route checks on device until the one metadata copy. Counts whose
    # length depends on E may only be gathered after this agreement.
    eligible = candidate and not reason
    fields = [*common, *_reason_fields(reason), switch, *backward, int(eligible)]
    return eligible, fields, checks


def _agree_moe_mode(layer, probs, fields, checks, te_fields=()):
    """Gather both contracts before any variable-width exchange or routed payload."""
    mg_width = len(fields) + len(checks)
    width = mg_width + len(te_fields)
    if width > _VOTE_WIDTH:
        raise RuntimeError("MoE agreement record exceeds protocol width")
    # Pageable H2D may wait for the router before the EP vote. The pinned
    # allocation belongs to this invocation and is tracked by the async copy.
    device = checks[0].device
    header = torch.tensor(
        [*fields, 0, 0, 0, *te_fields] + [0] * (_VOTE_WIDTH - width),
        dtype=torch.int64,
        device="cpu",
        pin_memory=device.type == "npu",
    )
    record = header.to(device, non_blocking=True)
    for index, value in enumerate(checks, start=len(fields)):
        if value is not None:
            record[index] = value
    votes = _gather_votes(layer.token_dispatcher.ep_group, record)
    decision = _decide_moe_mode(layer, probs, votes[:, :mg_width])
    return decision, votes[:, mg_width:width]


def _decide_moe_mode(layer, probs, votes) -> _Decision:
    """On a Megatron refusal all ranks skip the TE part of the same vote."""
    # Even a unanimous opt-out is per forward. A later layer or recomputation
    # can change the two ordinary backward edges independently on one peer.
    if torch.equal(votes, votes[:1].expand_as(votes)):
        switch, _, _, _, eligible, valid, short, zero = votes[0, -8:].tolist()
        if valid and switch == 0 and not (short or zero):
            return _Decision("disabled", True)
        if valid and switch == 1 and eligible and not short:
            return _Decision("", True, unfused_permutation=bool(zero))
    reasons_width = _REASON.size // 8
    shared, reasons, switches, grads, eligible, routes = votes.split(
        [votes.size(1) - reasons_width - 8, reasons_width, 1, 3, 1, 3], dim=1
    )
    check_switch(switches)
    # The optional TE version is a capability, independent of the Core contract.
    if (
        not routes[:, 0].all()
        or not (shared[:, 0] == PROTOCOL_VERSION).all()
        or not (shared[:, 2:] == shared[0, 2:]).all()
    ):
        raise ValueError(
            f"Invalid MoE router tensors on EP group for layer {layer.layer_number}: "
            "check group membership, model dimensions, dtypes, mask and backward participation"
        )
    same_grads = (grads == grads[0]).all(dim=0)
    if not same_grads[0]:
        raise ValueError(
            f"EP members require different MoE backward participation for layer {layer.layer_number}"
        )
    unfused = bool(routes[:, 2].any())
    if layer.config.moe_permute_fusion and not unfused:
        # The joint permutation links both backward edges when either needs grad.
        joint = grads[:, 1:].any(dim=1)
        plain_safe = bool((joint == joint[0]).all())
    else:
        plain_safe = bool(same_grads.all())
    dispatcher, config = layer.token_dispatcher, layer.config
    count = None
    if (
        getattr(dispatcher, "is_hash_layer", False)
        and config.moe_expert_capacity_factor is None
        and not config.moe_router_padding_for_quantization
    ):
        missing = int(routes[dispatcher.ep_rank, 1])
        if missing:
            count = probs.size(0) * config.moe_router_topk - missing
    if not (switches == switches[0]).all():
        reason = "inconsistent_switch"
    elif not switches[0, 0]:
        reason = "disabled"
    elif not (shared[:, 1] == PROTOCOL_VERSION).all():
        reason = "incompatible_te_protocol"
    elif routes[:, 1].any():
        reason = "short_routes"
    elif probs.dtype != torch.float32:
        reason = "router_probabilities_require_fp32"
    elif not eligible.all():
        reason = _group_reason(reasons, "five_op_peer_rejection")
    else:
        reason = ""
    return _Decision(reason, plain_safe, count, unfused)


def _negotiates(layer):
    """Only eager all-to-all calls in the NPU adapter take metadata votes."""
    dispatcher = getattr(layer, "token_dispatcher", None)
    # A malformed operand on one EP member must still reach the same vote.
    return (
        isinstance(dispatcher, MoEAlltoAllTokenDispatcher)
        and dispatcher.ep_group is not None
        and layer.config.cuda_graph_impl == "none"
        and not layer.config.overlap_moe_expert_parallel_comm
        and get_platform().platform_name() == "npu"
    )


def _topk_from_routing_map(probs, routing_map, top_k):
    """Keep zero-weight routes and the Router's original probability gradient."""
    num_experts = routing_map.size(1)
    # The group vote checks the number of slots before dispatch. Selecting
    # by ID preserves selected zero-weight experts even on a tied row.
    ids = torch.arange(num_experts, dtype=torch.float32, device=routing_map.device)
    indices = torch.where(routing_map, ids, -1.0).topk(top_k, dim=1).indices
    return indices, probs.gather(1, indices)


def _make_overlap_sequence(layer):
    from transformer_engine.pytorch import ops
    from transformer_engine.pytorch.ep import EpBuffer

    config = layer.config
    ep_config = _capability_spec(layer, layer.experts.linear_fc1.weight.dtype)
    buffer = EpBuffer.from_config(ep_config)
    dispatch = ops.MoeDispatch(ep_config, buffer)
    combine = ops.MoeCombine(ep_config, buffer)

    def bind_linear(linear):
        op = ops.GroupedLinear(
            linear.num_gemms,
            linear.in_features,
            linear.out_features,
            device="meta",
            bias=False,
            dtype=linear.weight.dtype,
            single_grouped_weight=True,
            split_alignment=ep_config.alignment,
        )
        op.weight = linear.weight
        return op

    fc1 = bind_linear(layer.experts.linear_fc1)
    fc2 = bind_linear(layer.experts.linear_fc2)
    act = ops.ScaledSwiGLU(
        glu_interleave_size=None,
        clamp_value=config.activation_func_clamp_value,
        preserve_fp32_scales=True,
    )
    dispatch.set_extra_output_channel(0, "tokens_per_expert", output_to_caller=False)
    dispatch.set_extra_output_channel(1, "routing_weights", output_to_caller=False)
    fc1.set_extra_input_channel(0, "tokens_per_expert")
    act.set_extra_input_channel(0, "routing_weights")
    fc2.set_extra_input_channel(0, "tokens_per_expert")
    return ops.Sequential(dispatch, fc1, act, fc2, combine)


def _run_te_fused_moe(layer, hidden_states, probs, routing_map):
    """Retain only immutable operation structure on the layer, never a batch decision."""
    config, dispatcher = layer.config, layer.token_dispatcher
    x = hidden_states.reshape(-1, config.hidden_size).contiguous()
    indices, weights = _topk_from_routing_map(probs, routing_map, config.moe_router_topk)
    w1, w2 = layer.experts.linear_fc1.weight, layer.experts.linear_fc2.weight
    key = (
        dispatcher.ep_group,
        x.device,
        x.dtype,
        dispatcher.num_local_experts,
        config.num_moe_experts,
        config.hidden_size,
        config.moe_ffn_hidden_size,
        config.moe_router_topk,
        config.activation_func_clamp_value,
        _mc2_alignment(),
        *((id(w), w.device, w.dtype, tuple(w.shape), w.stride()) for w in (w1, w2)),
    )
    cached = getattr(layer, "_npu_moe_overlap_ops", None)
    if cached is None or cached[0] != key:
        # A tuple avoids registering original DDP Parameters twice in state_dict.
        try:
            cached = (key, _make_overlap_sequence(layer))
        except _LOCAL_PROBE_ERRORS as exc:
            # The constructor only creates a meta graph. Join the exact vote
            # that peers with cached sequences enter in their Fuser preflight.
            from transformer_engine.pytorch.ep import reject_moe_preflight

            _LOG.warning("MoE sequence setup failed on EP rank %s: %s", dispatcher.ep_rank, exc)
            spec = _capability_spec(layer, x.dtype)
            reject_moe_preflight(spec, x.device)
            raise
        layer._npu_moe_overlap_ops = cached
    return cached[1](x, indices, weights, indices).reshape_as(hidden_states)


def try_fused_routed_experts(
    self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
) -> torch.Tensor | None:
    """Try FusedMoE once. Only a collective refusal before payload can return None."""
    if not _negotiates(self):
        return None
    inputs = (self, hidden_states, probs, routing_map)
    eligible, fields, checks = _local_moe_vote(*inputs)
    stage = "selection"
    if not eligible:
        decision, _ = _agree_moe_mode(self, probs, fields, checks)
        reason = decision.reason
    else:
        from transformer_engine.pytorch.ep import MoeOverlapUnsupported, moe_preflight_exchange

        decision = None

        def exchange(group, te_fields):
            nonlocal decision
            if group is not self.token_dispatcher.ep_group:
                raise RuntimeError("Unexpected MoE preflight group")
            decision, votes = _agree_moe_mode(self, probs, fields, checks, te_fields)
            if decision.reason:
                raise MoeOverlapUnsupported(decision.reason, stage="preflight", collective=True)
            ensure_params_ready((self.experts.linear_fc1.weight, self.experts.linear_fc2.weight))
            return votes

        try:
            with moe_preflight_exchange(exchange):
                result = _run_te_fused_moe(*inputs)
        except MoeOverlapUnsupported as refusal:
            if decision is None or not refusal.can_fallback:
                raise
            reason = refusal.reason
            if not decision.reason:
                stage = refusal.stage
                if stage == "preflight":
                    # A later call can retry an invalid graph. Pending backwards
                    # retain their original operations and saved tensors.
                    self._npu_moe_overlap_ops = None
        else:
            _record(self, hidden_states.dtype, "fused_mc2", "forward")
            return result

    if not decision.plain_backward_safe:
        raise RuntimeError("EP members require different ordinary MoE backward collectives")
    if decision.num_out_tokens is not None or decision.unfused_permutation:
        self.token_dispatcher.set_permutation_metadata(
            routing_map, decision.num_out_tokens, unfused=decision.unfused_permutation
        )
    _record(self, hidden_states.dtype, "plain", stage, reason)
    return None
