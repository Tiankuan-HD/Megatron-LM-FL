# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Regression coverage for per-model Ascend packed DSA indexer selection."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant import dsa_backend
from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
from megatron.plugin import decorators, override_registry
from megatron.plugin.Ascend.transformer.experimental_attention_variant import csa
from megatron.plugin.platform import platform_manager


@pytest.fixture(autouse=True)
def isolated_dispatch(monkeypatch):
    for name in ("_plugin_registry", "_lazy_registry", "_plugin_impl_cache"):
        monkeypatch.setattr(decorators, name, {})
    monkeypatch.setattr(decorators, "_original_impl_cache", set())
    monkeypatch.delenv("MG_FL_PREFER", raising=False)
    importlib.reload(override_registry)


@pytest.mark.parametrize(
    "enabled,backend,attention,expected",
    [
        (True, "npu", AttnBackend.auto, True),
        (False, "npu", AttnBackend.auto, False),
        (True, "none", AttnBackend.auto, None),
        (True, "npu", AttnBackend.unfused, False),
        (True, "npu", "unfused", False),
    ],
)
def test_packed_dsa_indexer_config_is_forwarded(monkeypatch, enabled, backend, attention, expected):
    config = SimpleNamespace(
        apply_dsa_kernel_fusion=enabled, dsa_kernel_backend=backend, attention_backend=attention
    )
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    indexer = cp_utils.get_packed_dsa_indexer(config, csa)
    assert indexer.func is csa.indexer_topk
    assert indexer.keywords == {"use_native": expected}
    loss = cp_utils.get_packed_dsa_loss(config, csa)
    assert loss.func is csa.attention_with_loss
    assert loss.keywords == {"use_indexer_kl": expected}


def test_packed_dsa_indexer_selection_is_per_model(monkeypatch):
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    config = SimpleNamespace(
        apply_dsa_kernel_fusion=True, dsa_kernel_backend="npu", attention_backend=AttnBackend.auto
    )
    fused = cp_utils.get_packed_dsa_indexer(config, csa)
    config.apply_dsa_kernel_fusion = False
    reference = cp_utils.get_packed_dsa_indexer(config, csa)
    assert fused.keywords == {"use_native": True}
    assert reference.keywords == {"use_native": False}


def test_default_and_external_providers_keep_their_indexer():
    backend = SimpleNamespace(indexer_topk=Mock(), attention_with_loss=Mock())
    assert cp_utils.get_packed_dsa_indexer(object(), backend) is backend.indexer_topk
    assert cp_utils.get_packed_dsa_loss(object(), backend) is backend.attention_with_loss
    assert cp_utils.get_packed_dsa_indexer(None, csa) is csa.indexer_topk
    assert cp_utils.get_packed_dsa_loss(None, csa) is csa.attention_with_loss


@pytest.fixture
def packed_npu_config():
    return SimpleNamespace(
        apply_dsa_kernel_fusion=True,
        dsa_kernel_backend="npu",
        attention_backend=AttnBackend.auto,
        experimental_attention_variant="dsv4_hybrid",
    )


@pytest.mark.parametrize(
    "platform,device,preference,accept",
    [
        ("npu", "npu", None, True),
        ("npu", "npu", "npu", True),
        ("npu", "npu", "", False),
        ("npu", "npu", "cuda", False),
        ("cuda", "cuda", None, False),
        ("cuda", "cuda", "npu", False),
        ("kunlunxin", "cuda", None, False),
        ("musa", "musa", None, False),
        ("cpu", "cpu", None, False),
    ],
)
def test_first_config_lookup(monkeypatch, packed_npu_config, platform, device, preference, accept):
    if preference is not None:
        monkeypatch.setenv("MG_FL_PREFER", preference)
    selected = Mock(platform_name=lambda: platform, device=lambda: SimpleNamespace(type=device))
    detect = Mock(return_value=selected)
    monkeypatch.setattr(platform_manager, "cur_platform", None)
    monkeypatch.setattr(platform_manager, "_select_detected_platform", detect)
    if accept:
        dsa_backend.validate_dsa_kernel_backend(packed_npu_config)
        assert not dsa_backend.use_fused_dsa_kernels(packed_npu_config)
        packed_npu_config.experimental_attention_variant = "dsa"
        with pytest.raises(ValueError, match="packed DeepSeek V4 indexer"):
            dsa_backend.validate_dsa_kernel_backend(packed_npu_config)
    else:
        with pytest.raises(ValueError, match="dsa_kernel_backend must be one of"):
            dsa_backend.validate_dsa_kernel_backend(packed_npu_config)
    detect.assert_called_once_with()


@pytest.mark.parametrize("major,expected", [(9, "triton"), (10, "cudnn")])
def test_builtin_cuda_auto_selection(monkeypatch, packed_npu_config, major, expected):
    packed_npu_config.dsa_kernel_backend = None
    packed_npu_config.dsa_indexer_use_sparse_loss = True
    packed_npu_config.csa_compress_ratios = [4]
    packed_npu_config.csa_dense_mode = False
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (major, 0))
    monkeypatch.setattr(dsa_backend, "import_module", lambda name: Mock())
    monkeypatch.setattr(platform_manager, "cur_platform", None)
    detect = Mock(side_effect=AssertionError("unexpected packed provider lookup"))
    monkeypatch.setattr(platform_manager, "_select_detected_platform", detect)
    dsa_backend.validate_dsa_kernel_backend(packed_npu_config)
    assert packed_npu_config.dsa_kernel_backend == expected
    detect.assert_not_called()


@pytest.mark.parametrize("backend", [None, "none", "triton", "cudnn"])
def test_builtin_dsa_backend_skips_platform_override(monkeypatch, packed_npu_config, backend):
    monkeypatch.setattr(platform_manager, "cur_platform", None)
    detect = Mock(side_effect=AssertionError("unexpected platform lookup"))
    monkeypatch.setattr(platform_manager, "_select_detected_platform", detect)
    packed_npu_config.dsa_kernel_backend = backend
    packed_npu_config.apply_dsa_kernel_fusion = False
    if backend in (None, "none"):
        dsa_backend.validate_dsa_kernel_backend(packed_npu_config)
    assert dsa_backend.use_fused_dsa_kernels(packed_npu_config) is (backend in ("triton", "cudnn"))
    detect.assert_not_called()


@pytest.mark.parametrize(
    "op,keyword",
    [
        ("packed_csa_indexer_topk", "use_native"),
        ("packed_csa_attention_with_loss", "use_indexer_kl"),
    ],
)
def test_old_tefl_indexer_contract(op, keyword):
    def legacy(*args, document_layout=None):
        return document_layout

    manager = Mock()
    manager.resolve.return_value = legacy
    layout = object()
    assert legacy(**csa._indexer_options(manager, op, layout, keyword, None)) is layout
    assert legacy(**csa._indexer_options(manager, op, layout, keyword, False)) is None
    with pytest.raises(RuntimeError, match="Update TransformerEngine-FL"):
        csa._indexer_options(manager, op, layout, keyword, True)


@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend NPU"
)
@pytest.mark.parametrize("topk", [8, 512])
def test_packed_layer_indexer_forward_backward(monkeypatch, topk):
    import torch_npu
    from transformer_engine.plugin.core.backends.vendor.npu import triton_dsa_indexer

    from megatron.core.models.common.embeddings import RotaryEmbedding
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant.csa import (
        CompressedSparseAttention,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils
    from tests.unit_tests.transformer.experimental_attention_variant.test_attention_variant_csa import (
        _make_csa_submodules,
        _make_mla_config,
    )

    monkeypatch.setenv("MG_FL_PREFER", "npu")
    monkeypatch.setenv("TE_FL_PREFER", "vendor")
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, "tracker", {})
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
    Utils.initialize_model_parallel()
    try:
        torch.manual_seed(481)
        model_parallel_cuda_manual_seed(481)
        config = _make_mla_config(
            num_attention_heads=4,
            csa_compress_ratios=[4] * 4,
            dsa_indexer_head_dim=128,
            dsa_indexer_topk=topk,
            dsa_indexer_loss_coeff=0.1,
            dsa_indexer_use_sparse_loss=True,
        )
        config.dsa_kernel_backend = "npu"
        config.attention_backend = AttnBackend.auto
        dsa_backend.validate_dsa_kernel_backend(config)
        pg = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp", "cp"])
        rope = RotaryEmbedding(config.qk_pos_emb_head_dim, rotary_percent=1.0, cp_group=pg.cp)
        layer = CompressedSparseAttention(
            config,
            _make_csa_submodules(),
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            pg_collection=pg,
            rotary_pos_emb=rope,
            compress_ratio=4,
        ).to("npu")
        cu = torch.tensor([0, 64, 160], dtype=torch.int32, device="npu")
        packed = PackedSeqParams(
            qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=96, max_seqlen_kv=96
        )

        def sample(*shape):
            return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

        q = sample(160, config.num_attention_heads, config.v_head_dim)
        kv = sample(160, 1, config.v_head_dim)
        x = sample(160, 1, config.hidden_size)
        qr = sample(160, 1, config.q_lora_rank)
        manager = csa._manager()
        original_call = manager.call
        observed = {}

        def record(op, *args, **kwargs):
            result = original_call(op, *args, **kwargs)
            if op == "packed_csa_indexer_topk":
                observed["keys"] = result.detach().sort(dim=-1).values
            if op == "lightning_indexer":
                observed["native_topk"] = True
            return result

        monkeypatch.setattr(manager, "call", record)
        kl = Mock(wraps=triton_dsa_indexer.kl_rows)
        grad = Mock(wraps=torch_npu.npu_lightning_indexer_grad)
        monkeypatch.setattr(triton_dsa_indexer, "kl_rows", kl)
        monkeypatch.setattr(torch_npu, "npu_lightning_indexer_grad", grad)
        results = []
        for enabled in (False, True):
            observed.clear()
            kl.reset_mock()
            grad.reset_mock()
            layer.zero_grad(set_to_none=True)
            DSAIndexerLossLoggingHelper.clean_loss_in_tracker()
            config.apply_dsa_kernel_fusion = enabled
            out = layer(q, kv, kv, None, x=x, qr=qr, packed_seq_params=packed)
            out.float().mean().backward()
            assert bool(observed.get("native_topk")) == kl.called == grad.called == enabled
            grads = {
                name: param.grad.detach().float().clone()
                for name, param in layer.indexer.named_parameters()
                if param.requires_grad
            }
            results.append(
                (
                    observed["keys"],
                    out.detach().float(),
                    DSAIndexerLossLoggingHelper.tracker["values"][0].clone(),
                    grads,
                )
            )

        ref_keys, ref_out, ref_loss, ref_grads = results[0]
        keys, out, loss, grads = results[1]
        assert (keys >= 0).any()
        torch.testing.assert_close(keys, ref_keys, rtol=0, atol=0)
        torch.testing.assert_close(out, ref_out, rtol=0.02, atol=0.002)
        torch.testing.assert_close(loss, ref_loss, rtol=0.02, atol=1.0e-6)
        assert ref_loss > 0 and ref_grads
        max_grad_error = 0.0
        for name, expected in ref_grads.items():
            error = (grads[name] - expected).norm() / expected.norm().clamp_min(1.0e-12)
            assert error < 0.03, (name, error.item())
            max_grad_error = max(max_grad_error, error.item())
        print(
            f"packed Top-K {topk}: KL off={ref_loss.item():.8g} on={loss.item():.8g}, "
            f"max |output diff|={(ref_out - out).abs().max().item():.8g}, "
            f"max parameter gradient relative L2={max_grad_error:.6g}"
        )
    finally:
        Utils.destroy_model_parallel()
