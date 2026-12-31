# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""EP agreement and ordinary dispatch after an Ascend MC2 refusal."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.moe import token_dispatcher
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.plugin.Ascend.transformer.moe import fused_experts as mc2


@pytest.fixture
def layer(monkeypatch):
    """Use CPU operands and a distinct EP group for each simulated vote."""
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_dtype="fp32",
        moe_ffn_hidden_size=8,
        moe_token_dispatcher_type="alltoall",
        expert_model_parallel_size=2,
    )
    group = torch.distributed.ProcessGroup(0, 2)
    groups = SimpleNamespace(ep=group, tp_ep=group, expt_tp=None)
    dispatcher_cls = token_dispatcher.MoEAlltoAllTokenDispatcher
    monkeypatch.setattr(dispatcher_cls, "cuda_dtoh_stream", object())
    dispatcher = dispatcher_cls(2, [0, 1], config, groups)
    dispatcher.ep_size = group.size()
    platform = SimpleNamespace(platform_name=lambda: "npu")
    monkeypatch.setattr(mc2, "get_platform", lambda: platform)
    monkeypatch.setattr(mc2.dist, "get_backend", lambda group: "gloo")
    return SimpleNamespace(
        config=config,
        token_dispatcher=dispatcher,
        experts=torch.nn.Module(),
        layer_number=1,
        training=True,
        shared_expert_overlap=False,
        moe_layer_recompute=False,
    )


def _inputs():
    mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
    return torch.ones(2, 8, dtype=torch.bfloat16), mask.float(), mask


@pytest.mark.parametrize("switch", [None, "0"])
def test_disabled_skips_te_but_checks_each_backward(layer, monkeypatch, switch):
    if switch is None:
        monkeypatch.delenv("NPU_MOE_MC2", raising=False)
    else:
        monkeypatch.setenv("NPU_MOE_MC2", switch)
    monkeypatch.setattr(mc2, "te_protocol", lambda: pytest.fail("disabled rank probed TE"))
    calls = []

    def gather(output, record, *, group):
        assert record.shape == (96,) and record.dtype == torch.int64
        calls.append(group)
        output.copy_(record.repeat(2))

    monkeypatch.setattr(mc2.dist, "all_gather_into_tensor", gather)
    first = layer.token_dispatcher.ep_group
    assert mc2.try_fused_routed_experts(layer, *_inputs()) is None
    layer.layer_number = 2
    assert mc2.try_fused_routed_experts(layer, *_inputs()) is None
    assert calls == [first, first]
    assert layer._npu_moe_statistics["plain", "selection", "disabled"] == 2
    monkeypatch.setenv("NPU_MOE_MC2", "0")
    second = layer.token_dispatcher.ep_group = torch.distributed.ProcessGroup(0, 2)
    assert mc2.try_fused_routed_experts(layer, *_inputs()) is None
    assert calls == [first, first, second]
    # A new microbatch can have a frozen router on just one EP member.
    layer.experts = torch.nn.Linear(8, 8)
    x, probs, mask = _inputs()
    probs.requires_grad_()
    _, fields, _ = mc2._local_moe_vote(layer, x, probs, mask)

    def asymmetric(group, record):
        peer = record.clone()
        peer[: len(fields)] = torch.tensor(fields)
        return torch.stack((record, peer))

    monkeypatch.setattr(mc2, "_gather_votes", asymmetric)
    with pytest.raises(RuntimeError, match="ordinary MoE backward"):
        mc2.try_fused_routed_experts(layer, *_inputs())


@pytest.mark.parametrize(
    "case,reason",
    [
        ("switch", "inconsistent_switch"),
        ("version", "incompatible_te_protocol"),
        ("hash", "short_routes"),
        ("invalid_switch", ValueError),
        ("invalid_mask", ValueError),
        ("backward", ValueError),
        ("plain_edges", RuntimeError),
    ],
)
def test_peer_refusal_is_not_cached(layer, monkeypatch, case, reason):
    """Build both records through the real encoder before simulating the exchange."""
    monkeypatch.setenv("NPU_MOE_MC2", "1")
    monkeypatch.setattr(mc2, "te_protocol", lambda: mc2.PROTOCOL_VERSION)
    monkeypatch.setattr(mc2, "_local_moe_probe", lambda *args: "")
    layer.token_dispatcher.is_hash_layer = case == "hash"
    x, probs, mask = _inputs()
    if case == "plain_edges":
        layer.experts = torch.nn.Linear(8, 8)
    records = []

    def gather(group, record):
        assert group is layer.token_dispatcher.ep_group
        assert record.shape == (96,)
        records.append(record)
        return torch.stack([record, records[0]])

    def vote(*inputs):
        eligible, fields, checks = mc2._local_moe_vote(layer, *inputs)
        te_fields = tuple(range(29)) if eligible else ()
        return mc2._agree_moe_mode(layer, inputs[1], fields, checks, te_fields)[0]

    monkeypatch.setattr(mc2, "_gather_votes", gather)
    with monkeypatch.context() as peer:
        if case in ("switch", "plain_edges", "invalid_switch"):
            peer.setenv("NPU_MOE_MC2", "invalid" if case == "invalid_switch" else "0")
        if case == "version":
            peer.setattr(mc2, "te_protocol", lambda: 0)
        if case in ("hash", "invalid_mask"):
            mask[0, 0] = False
        if case in ("backward", "plain_edges"):
            x.requires_grad_()
        if case in ("invalid_switch", "invalid_mask"):
            with pytest.raises(ValueError):
                vote(x, probs, mask)
        else:
            vote(x, probs, mask)

    if reason is ValueError:
        with pytest.raises(ValueError):
            vote(*_inputs())
    elif reason is RuntimeError:
        monkeypatch.setenv("NPU_MOE_MC2", "0")
        with pytest.raises(RuntimeError, match="ordinary MoE backward"):
            mc2.try_fused_routed_experts(layer, *_inputs())
        monkeypatch.setenv("NPU_MOE_MC2", "1")
    else:
        decision = vote(*_inputs())
        assert decision.reason == reason
    records.clear()
    for _ in range(2):
        assert not vote(*_inputs()).reason
    assert len(records) == 2


def test_selected_zero_probability_is_differentiable():
    _, _, mask = _inputs()
    probs = torch.zeros_like(mask, dtype=torch.float32, requires_grad=True)
    indices, weights = mc2._topk_from_routing_map(probs, mask, 2)
    assert indices.tolist() == [[2, 0], [3, 1]]
    weights.backward(torch.tensor([[2.0, 0.0], [-1.0, 3.0]]))
    torch.testing.assert_close(probs.grad, torch.tensor([[0.0, 0, 2, 0], [0, 3, 0, -1]]))


@pytest.mark.parametrize("refusal", [None, "preflight", "prepare"])
def test_zero_weight_hit_or_collective_refusal(layer, monkeypatch, refusal):
    """Keep MC2 hits out of the dispatcher and recheck ordinary edges on a refusal."""
    ep = pytest.importorskip("transformer_engine.pytorch.ep")
    preflight = Mock(wraps=ep.moe_preflight_exchange)
    monkeypatch.setattr(ep, "moe_preflight_exchange", preflight)

    monkeypatch.setenv("NPU_MOE_MC2", "1")
    layer.config.moe_permute_fusion = True
    layer.attn_tp_group = torch.distributed.ProcessGroup(0, 1)
    layer.fwd_execution_map = ("route", "expert_compute", "postprocess")
    layer.shared_experts_compute = lambda x: None
    layer.try_fused_routed_experts = mc2.try_fused_routed_experts.__get__(layer)
    layer.experts.linear_fc1 = torch.nn.Linear(8, 8)
    layer.experts.linear_fc2 = torch.nn.Linear(8, 8)
    x, probs, mask = _inputs()
    probs[0, 0] = 0
    probs.requires_grad_()
    layer.route = lambda *args: (probs, mask)
    monkeypatch.setattr(mc2, "_local_moe_probe", lambda *args: "")
    # One peer needs only dX, the other only dP. MC2 can communicate jointly.
    # With a selected zero, ordinary permutation would have separate edges.
    peer_x = x.clone().requires_grad_()
    _, peer_fields, peer_checks = mc2._local_moe_vote(layer, peer_x, probs.detach(), mask)

    def gather(group, record):
        peer = record.clone()
        peer[: len(peer_fields)] = torch.tensor(peer_fields)
        for index, check in enumerate(peer_checks, start=len(peer_fields)):
            peer[index] = 0 if check is None else check
        return torch.stack((record, peer))

    monkeypatch.setattr(mc2, "_gather_votes", gather)
    monkeypatch.setattr(mc2, "ensure_params_ready", lambda params: None)
    monkeypatch.setattr(token_dispatcher, "permute", lambda *a, **kw: pytest.fail("MC2 permuted"))
    monkeypatch.setattr(
        layer.token_dispatcher, "set_permutation_metadata", lambda *a, **kw: pytest.fail("fallback")
    )

    def sequence(x, indices, weights, _):
        exchange = preflight.call_args.args[0]
        te_fields = tuple(range(29))
        votes = exchange(layer.token_dispatcher.ep_group, te_fields)
        assert votes.tolist() == [list(te_fields)] * 2
        if refusal:
            raise ep.MoeOverlapUnsupported("declined", stage=refusal, collective=True)
        return x * weights.sum(dim=1, keepdim=True)

    monkeypatch.setattr(mc2, "_make_overlap_sequence", lambda layer: sequence)
    if refusal:
        with pytest.raises(RuntimeError, match="ordinary MoE backward"):
            MoELayer.forward(layer, x)
        return
    y, bias = MoELayer.forward(layer, x)
    assert bias is None and layer._npu_moe_statistics["fused_mc2", "forward", ""] == 1
    y.sum().backward()
    torch.testing.assert_close(probs.grad, 8 * mask.float())


def _fixed_capacity(layer, factor):
    dispatcher = layer.token_dispatcher
    layer.config.moe_expert_capacity_factor = dispatcher.moe_expert_capacity_factor = factor
    layer.config.moe_pad_expert_input_to_capacity = dispatcher.drop_and_pad = True
    layer.config.moe_token_drop_policy = "position"


@pytest.mark.parametrize("factor,second", [(1.0, -18), (2.0, 0), (2.0, -18)])
def test_fixed_capacity_zero_and_padding_gradients(layer, monkeypatch, factor, second):
    """A selected FP16 zero can reach the logits. An extra capacity slot cannot."""
    _fixed_capacity(layer, factor)
    layer.config.moe_permute_fusion = True
    layer.config.moe_router_dtype = None
    monkeypatch.setenv("NPU_MOE_MC2", "1")
    monkeypatch.setattr(mc2, "_gather_votes", lambda group, record: record.repeat(2, 1))
    groups = SimpleNamespace(tp=None, cp=None, tp_cp=None, tp_dp_cp=None)
    router = TopKRouter(layer.config, groups)
    logits = torch.tensor(
        [[0, -40, second, -40], [-40, 0, -40, second]], dtype=torch.float16, requires_grad=True
    )
    probs, mask = router.routing(logits.view(2, 1, 4))
    probs.retain_grad()
    _, _, selected = _inputs()
    assert torch.equal(mask, selected if factor == 1 else torch.ones_like(selected))
    assert (probs[selected] == 0).sum() == (2 if second == -18 else 0)
    # Keep the softmax backward signal above the FP16 subnormal range.
    x = torch.full((2, 8), 512.0, dtype=logits.dtype, requires_grad=True)
    dispatcher = layer.token_dispatcher
    assert mc2.try_fused_routed_experts(layer, x, probs, mask) is None
    assert dispatcher._permutation_metadata is not None
    rows, weights = dispatcher.dispatch_preprocess(x, mask, probs)
    assert dispatcher._unfused_permutation and dispatcher.num_out_tokens == int(factor) * 4
    experts = torch.arange(1, 5)
    factors = experts.repeat_interleave(dispatcher.capacity)
    output = dispatcher.combine_postprocess(rows * (weights * factors)[:, None])
    output.sum().backward()

    # Ordinary permutation gathers every capacity slot. Only the original top-k
    # indices participate in the router's scatter backward, even with padding.
    scale = (probs.detach() * experts).sum(1, keepdim=True)
    torch.testing.assert_close(output, x.detach() * scale)
    torch.testing.assert_close(x.grad, scale.expand_as(x))
    torch.testing.assert_close(probs.grad, mask * x.detach().sum(1, keepdim=True) * experts)
    assert not logits.grad[~selected].any()
    assert logits.grad[0, 2] > 0 and logits.grad[1, 3] > 0


@pytest.mark.parametrize("fixed_capacity", [False, True])
@pytest.mark.parametrize("remote_zero", [False, True])
def test_zero_weight_fallback_permutes_once_and_resets(
    layer, monkeypatch, remote_zero, fixed_capacity
):
    dispatcher = layer.token_dispatcher
    if fixed_capacity:
        _fixed_capacity(layer, 1.0)
    layer.config.moe_permute_fusion = True
    monkeypatch.setenv("NPU_MOE_MC2", "0")
    monkeypatch.setattr(
        token_dispatcher, "gather_from_sequence_parallel_region", lambda x, group: x.repeat(2)
    )
    monkeypatch.setattr(dispatcher, "_maybe_dtoh_and_synchronize", lambda point, counts: counts)
    forward = Mock(wraps=token_dispatcher.permute)
    reverse = Mock(wraps=token_dispatcher.unpermute)
    monkeypatch.setattr(token_dispatcher, "permute", forward)
    monkeypatch.setattr(token_dispatcher, "unpermute", reverse)
    x, probs, mask = _inputs()
    x = x.float().requires_grad_()
    probs[0, 0] = 0
    probs.requires_grad_()
    records = []

    def gather(group, record):
        records.append(record)
        return torch.stack((record, records[0]))

    monkeypatch.setattr(mc2, "_gather_votes", gather)
    _, fields, checks = mc2._local_moe_vote(layer, x, probs, mask)
    mc2._agree_moe_mode(layer, probs, fields, checks)
    if remote_zero:
        probs = mask.float().requires_grad_()
    assert mc2.try_fused_routed_experts(layer, x, probs, mask) is None
    assert len(records) == 2 and dispatcher._permutation_metadata is not None
    inputs, weights = dispatcher.dispatch_preprocess(x, mask, probs)
    output = dispatcher.combine_postprocess(inputs * weights[:, None])
    output[0].sum().backward()
    assert forward.call_count == reverse.call_count == 1
    assert forward.call_args.kwargs["fused"] is reverse.call_args.kwargs["fused"] is False
    assert forward.call_args.kwargs["probs"] is probs
    torch.testing.assert_close(probs.grad, torch.tensor([[8.0, 0, 8, 0], [0, 0, 0, 0]]))
    assert dispatcher._permutation_metadata is None
    dispatcher.preprocess(mask)
    assert layer.config.moe_permute_fusion and not dispatcher._unfused_permutation


def test_fixed_capacity_zero_rechecks_backward_edges(layer, monkeypatch):
    """A remote zero separates the ordinary dX and dP collectives before dispatch."""
    _fixed_capacity(layer, 1.0)
    layer.config.moe_permute_fusion = True
    monkeypatch.setenv("NPU_MOE_MC2", "0")
    x, probs, mask = _inputs()
    records = []

    def gather(group, record):
        records.append(record)
        return torch.stack((record, records[0]))

    monkeypatch.setattr(mc2, "_gather_votes", gather)
    probs[0, 0] = 0
    _, fields, checks = mc2._local_moe_vote(layer, x, probs.requires_grad_(), mask)
    mc2._agree_moe_mode(layer, probs, fields, checks)
    with pytest.raises(RuntimeError, match="ordinary MoE backward"):
        mc2.try_fused_routed_experts(layer, x.requires_grad_(), mask.float(), mask)
    assert len(records) == 2 and layer.token_dispatcher._permutation_metadata is None


def test_fixed_capacity_keeps_fusion_without_zero_probability_gradients(layer, monkeypatch):
    _fixed_capacity(layer, 1.0)
    layer.config.moe_permute_fusion = True
    monkeypatch.setenv("NPU_MOE_MC2", "0")
    monkeypatch.setattr(mc2, "_gather_votes", lambda group, record: record.repeat(2, 1))
    x, probs, mask = _inputs()
    assert mc2.try_fused_routed_experts(layer, x, probs.requires_grad_(), mask) is None
    assert layer.token_dispatcher._permutation_metadata is None
    probs = probs.detach()
    probs[0, 0] = 0
    assert mc2.try_fused_routed_experts(layer, x, probs, mask) is None
    assert layer.token_dispatcher._permutation_metadata is None
    with torch.no_grad():
        assert mc2.try_fused_routed_experts(layer, x, probs.requires_grad_(), mask) is None
    assert layer.token_dispatcher._permutation_metadata is None


@pytest.mark.parametrize(
    "case", ["hash", "topk", "capacity", "padded_count", "padded_mask", "dispatcher"]
)
def test_configuration_disagreement_never_publishes_a_count(layer, monkeypatch, case):
    dispatcher = layer.token_dispatcher
    dispatcher.is_hash_layer = True
    monkeypatch.setenv("NPU_MOE_MC2", "0")
    if case in ("capacity", "padded_count", "padded_mask"):
        layer.config.moe_expert_capacity_factor = 1.0
    if case in ("padded_count", "padded_mask"):
        layer.config.moe_pad_expert_input_to_capacity = dispatcher.drop_and_pad = True
        dispatcher.moe_expert_capacity_factor = 1.0
    x, probs, mask = _inputs()
    records = []

    def gather(group, record):
        records.append(record)
        return torch.stack((record, records[0]))

    monkeypatch.setattr(mc2, "_gather_votes", gather)
    assert mc2.try_fused_routed_experts(layer, x, probs, mask) is None
    if case == "hash":
        dispatcher.is_hash_layer = False
    elif case == "topk":
        layer.config.moe_router_topk = 3
    elif case == "capacity":
        layer.config.moe_expert_capacity_factor = 1.5
    elif case == "padded_count":
        x, probs, mask = (value.repeat(2, 1) for value in (x, probs, mask))
    elif case == "padded_mask":
        mask[1] = mask[0]
    else:
        dispatcher.drop_and_pad = True
    with pytest.raises(ValueError, match="Invalid MoE router"):
        mc2.try_fused_routed_experts(layer, x, probs, mask)
    assert dispatcher._permutation_metadata is None
    assert sum(layer._npu_moe_statistics.values()) == 1


def test_hash_duplicates_match_all_to_all_splits_and_gradients(layer, monkeypatch):
    dispatcher = layer.token_dispatcher
    dispatcher.is_hash_layer = True
    router = SimpleNamespace(
        config=layer.config,
        score_function="sigmoid",
        tid2eid=torch.tensor([[0, 0], [1, 2], [2, 2]], dtype=torch.int32),
    )
    logits = torch.zeros(3, 4, requires_grad=True)
    probs, mask = TopKRouter._hash_routing(router, logits, torch.tensor([[0, 1, 2]]))
    probs.retain_grad()
    assert mask.sum(1).tolist() == [1, 2, 1]
    monkeypatch.setattr(
        token_dispatcher, "gather_from_sequence_parallel_region", lambda x, group: x.repeat(2)
    )
    monkeypatch.setattr(dispatcher, "_maybe_dtoh_and_synchronize", lambda point, counts: counts)
    x = torch.arange(24, dtype=torch.float32).reshape(3, 8).requires_grad_()
    monkeypatch.setenv("NPU_MOE_MC2", "0")
    monkeypatch.setattr(mc2, "_gather_votes", lambda group, record: record.repeat(2, 1))
    assert mc2.try_fused_routed_experts(layer, x, probs, mask) is None
    rows, weights = dispatcher.dispatch_preprocess(x, mask, probs)
    assert dispatcher.cuda_sync_point == "before_ep_alltoall"
    assert dispatcher.input_splits.tolist() == [2, 2]
    assert dispatcher.num_out_tokens == len(rows) == len(weights) == 4
    torch.testing.assert_close(rows, x[[0, 1, 1, 2]])
    (rows.sum() + weights.sum()).backward()
    torch.testing.assert_close(x.grad, mask.sum(1, keepdim=True).expand_as(x).float())
    torch.testing.assert_close(probs.grad, mask.float())
    assert dispatcher._permutation_metadata is None
    # A different mask must not consume a short count left by an interrupted call.
    assert mc2.try_fused_routed_experts(layer, x, probs, mask) is None
    dispatcher.preprocess(_inputs()[2].repeat(2, 1))
    assert dispatcher.num_out_tokens == 8 and dispatcher._permutation_metadata is None


@pytest.mark.parametrize("is_hash", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_cuda_dropless_dispatch_keeps_static_size_and_sync(layer, monkeypatch, is_hash, fused):
    dispatcher = layer.token_dispatcher
    dispatcher.is_hash_layer = is_hash
    layer.config.moe_permute_fusion = fused
    monkeypatch.setattr(mc2.get_platform(), "platform_name", lambda: "cuda")
    monkeypatch.setattr(mc2, "_gather_votes", lambda *args: pytest.fail("unexpected EP vote"))
    monkeypatch.setattr(
        token_dispatcher, "gather_from_sequence_parallel_region", lambda x, group: x.repeat(2)
    )
    x, probs, mask = _inputs()
    probs[0, 0] = 0
    probs.requires_grad_()
    if is_hash:
        mask[1, 1] = False
    monkeypatch.setattr(dispatcher, "_maybe_dtoh_and_synchronize", lambda point, counts: counts)
    forward = Mock(return_value=(x, probs, None, None, None))
    monkeypatch.setattr(token_dispatcher, "permute", forward)
    assert mc2.try_fused_routed_experts(layer, x, probs, mask) is None
    dispatcher.dispatch_preprocess(x, mask, probs)
    assert forward.call_count == 1 and forward.call_args.kwargs["fused"] is fused
    assert type(dispatcher.num_out_tokens) is int and dispatcher.num_out_tokens == 4
    assert dispatcher.cuda_sync_point == "before_ep_alltoall"
