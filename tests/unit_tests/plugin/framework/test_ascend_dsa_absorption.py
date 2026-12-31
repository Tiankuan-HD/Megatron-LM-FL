# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Check that DSA only absorbs an unmodified KV projection on every CP rank."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.plugin.Ascend.transformer.experimental_attention_variant import dsa_kernels as dsa
from megatron.plugin.platform import get_platform


def _projection(cls=ColumnParallelLinear):
    config = ModelParallelConfig(use_cpu_initialization=True, perform_initialization=False)
    config.te_fl_prefer = "vendor"
    layer = cls(512, 256, config=config, init_method=None, bias=False, disable_grad_reduce=True)
    with torch.no_grad():
        layer.weight.fill_(0.125)
    return layer


@pytest.mark.parametrize("kind", ["forward_pre", "forward", "full_backward_pre", "full_backward"])
@pytest.mark.parametrize("global_hook", [False, True])
def test_kv_hooks_decline_absorption_until_removed(monkeypatch, kind, global_hook):
    layer = _projection()
    assert dsa._plain_kv_weight(layer) is layer.weight
    owner = torch.nn.modules.module if global_hook else layer
    if global_hook and kind == "full_backward":
        # PyTorch keeps the full/legacy flag even after the handle is removed.
        monkeypatch.setattr(owner, "_global_is_full_backward_hook", None)
    prefix = "register_module_" if global_hook else "register_"
    handle = getattr(owner, f"{prefix}{kind}_hook")(lambda *args: None)
    try:
        assert dsa._plain_kv_weight(layer) is None
    finally:
        handle.remove()
    assert dsa._plain_kv_weight(layer) is layer.weight


@pytest.mark.parametrize(
    "change",
    [
        lambda layer: setattr(layer, "forward", lambda x: (x, None)),
        lambda layer: setattr(layer, "_call_impl", lambda x: (x, None)),
        lambda layer: setattr(layer, "_forward_impl", lambda *args: None),
        lambda layer: setattr(layer, "adapter", torch.nn.Identity()),
        lambda layer: setattr(layer, "lora_A", torch.nn.Parameter(torch.ones(1))),
        lambda layer: setattr(layer, "bias", torch.nn.Parameter(torch.ones(256))),
        lambda layer: setattr(layer, "gradient_accumulation_fusion", True),
        lambda layer: setattr(layer, "te_quant_params", object()),
        lambda layer: torch.nn.utils.parametrize.register_parametrization(
            layer, "weight", torch.nn.Identity()
        ),
    ],
)
def test_modified_projection_keeps_explicit_kv(change):
    layer = _projection()
    change(layer)
    assert dsa._plain_kv_weight(layer) is None


@pytest.mark.parametrize(
    "local,peer,capturing",
    [(False, True, False), (True, False, False), (True, True, True), (True, True, False)],
)
def test_cp_agrees_before_folding(monkeypatch, local, peer, capturing):
    cp = SimpleNamespace(size=lambda: 2)
    cfg = SimpleNamespace(qk_head_dim=8, v_head_dim=8, qk_pos_emb_head_dim=64, kv_lora_rank=512)
    mla = SimpleNamespace(config=cfg, pg_collection=SimpleNamespace(cp=cp))
    monkeypatch.setattr(dsa, "_absorption_weight", lambda *args: object() if local else None)
    monkeypatch.setattr(
        dsa, "get_platform", lambda: SimpleNamespace(is_current_stream_capturing=lambda: capturing)
    )
    fold = Mock()
    monkeypatch.setattr(dsa, "_dsa_prepare_absorbed_inputs", fold)

    def vote(flag, op, group):
        assert group is cp and op == torch.distributed.ReduceOp.MIN
        assert flag.dtype == torch.int32 and flag.tolist() == [int(local and not capturing)]
        if not peer:
            flag.zero_()

    reduce = Mock(side_effect=vote)
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    result = dsa.prepare_absorbed_training_inputs(mla, torch.ones(1), None, None)
    reduce.assert_called_once()
    if local and peer and not capturing:
        fold.assert_called_once()
        assert result is fold.return_value
    else:
        fold.assert_not_called()
        assert result is None


def test_cp_vote_failure_propagates_without_retry(monkeypatch):
    cp = SimpleNamespace(size=lambda: 1)
    mla = SimpleNamespace(pg_collection=SimpleNamespace(cp=cp))
    monkeypatch.setattr(dsa, "_absorption_weight", lambda *args: None)
    reduce = Mock(side_effect=RuntimeError("collective failed"))
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert dsa.prepare_absorbed_training_inputs(mla, torch.ones(1), None, None) is None
    reduce.assert_not_called()
    cp.size = lambda: 2
    with pytest.raises(RuntimeError, match="collective failed"):
        dsa.prepare_absorbed_training_inputs(mla, torch.ones(1), None, None)
    reduce.assert_called_once()


@pytest.mark.parametrize("mode", ["plain", "hook", "adapter"])
@pytest.mark.parametrize("use_te", [False, True], ids=["local", "te"])
def test_npu_kv_projection_output_and_gradients(mode, use_te):
    if get_platform().platform_name() != "npu":
        pytest.skip("Ascend NPU required")

    if use_te:
        from megatron.core.extensions.transformer_engine import HAVE_TE, TEColumnParallelLinear
        from megatron.core.transformer.transformer_config import TransformerConfig

        if not HAVE_TE:
            pytest.skip("Transformer Engine required")
        base = TEColumnParallelLinear
    else:
        base = ColumnParallelLinear

    class Adapter(base):
        def forward(self, x):
            result, bias = super().forward(x)
            return result * 3, bias

    cls = Adapter if mode == "adapter" else base
    if use_te:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=512,
            num_attention_heads=16,
            params_dtype=torch.bfloat16,
            bf16=True,
            use_cpu_initialization=True,
            perform_initialization=False,
            gradient_accumulation_fusion=False,
        )
        layer = cls(
            512,
            256,
            config=config,
            init_method=torch.nn.init.normal_,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
        )
        with torch.no_grad():
            layer.weight.fill_(0.125)
    else:
        layer = _projection(cls)
    layer = layer.to(device="npu", dtype=torch.bfloat16)
    hook = Mock(side_effect=lambda module, args, out: (out[0] * 2, out[1]))
    if mode == "hook":
        layer.register_forward_hook(hook)
    cfg = SimpleNamespace(
        tensor_model_parallel_size=1,
        add_bias_linear=False,
        fp8=False,
        fp4=False,
        delay_wgrad_compute=False,
        dsa_indexer_scoring_relu=True,
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_topk=2,
        dsa_indexer_head_dim=128,
        dsa_indexer_n_heads=8,
        qk_head_dim=8,
        v_head_dim=8,
        qk_pos_emb_head_dim=64,
        kv_lora_rank=512,
    )
    mla = SimpleNamespace(
        config=cfg,
        linear_kv_up_proj=layer,
        recompute_up_proj=False,
        checkpoint_core_attention=False,
        offload_qkv_linear=False,
        offload_core_attention=False,
    )
    latent = torch.full((2, 1, 512), 0.0625, device="npu", dtype=torch.bfloat16, requires_grad=True)
    kv, _ = layer(latent)
    k, v = kv.view(2, 1, 16, 16).chunk(2, -1)
    key = torch.nn.functional.pad(k, (0, 64))
    q = torch.ones_like(key, requires_grad=True)
    folded = dsa.prepare_absorbed_training_inputs(mla, q, key, latent)
    if mode == "plain":
        assert folded is not None
        single_head = dsa.prepare_absorbed_training_inputs(mla, q, key[:, :, :1], latent)
        assert single_head is not None
        for actual, target in zip(single_head, folded):
            torch.testing.assert_close(actual, target, atol=0, rtol=0)
        q_abs, k_abs, wv = folded
        score = (q_abs * k_abs).sum(-1)
        v = torch.einsum("sbc,hdc->sbhd", k_abs[:, :, 0, :512], wv)
    else:
        assert folded is None
        score = (q * key).sum(-1)
    assert hook.call_count == int(mode == "hook")
    factor = {"plain": 1, "hook": 2, "adapter": 3}[mode]
    ref = torch.nn.functional.linear(latent, layer.weight).view(2, 1, 16, 16) * factor
    expected = (q[..., :8] * ref[..., :8]).sum(-1) + ref[..., 8:].sum(-1)
    result = score + v.sum(-1)
    inputs = (q, latent, layer.weight)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    for actual, target in zip(
        torch.autograd.grad(result.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)
    ):
        torch.testing.assert_close(actual, target, atol=0, rtol=0)
