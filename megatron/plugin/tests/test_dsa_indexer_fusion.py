# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Regression coverage for per-model Ascend packed DSA indexer selection."""

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant import dsa_backend
from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
from megatron.plugin import decorators, override_registry
from megatron.plugin.Ascend.transformer.experimental_attention_variant import csa, dsa
from megatron.plugin.platform import platform_manager


@pytest.fixture(autouse=True)
def isolated_dispatch(monkeypatch):
    for name in ("_plugin_registry", "_lazy_registry", "_plugin_impl_cache"):
        monkeypatch.setattr(decorators, name, {})
    for name in ("_original_impl_cache", "_vendor_match_targets"):
        monkeypatch.setattr(decorators, name, set())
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
    backend = Mock()
    assert cp_utils.get_packed_dsa_indexer.__wrapped__(None, backend) is backend.indexer_topk
    assert csa.get_packed_dsa_indexer(object(), backend) is backend.indexer_topk
    assert csa.get_packed_dsa_indexer(None, csa) is csa.indexer_topk
    assert cp_utils.get_packed_dsa_loss.__wrapped__(None, backend) is backend.attention_with_loss
    assert csa.get_packed_dsa_loss(object(), backend) is backend.attention_with_loss


def test_packed_dsa_backend_uses_platform_hook(monkeypatch):
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    config = SimpleNamespace(
        dsa_kernel_backend="npu",
        experimental_attention_variant="dsv4_hybrid",
        attention_backend=AttnBackend.auto,
    )
    assert dsa_backend._is_packed_dsa_kernel_backend(config)
    dsa_backend.validate_dsa_kernel_backend(config)
    # This provider is consumed by compute_cp_indexer_topk, not the SBHD hooks.
    assert not dsa_backend.use_fused_dsa_kernels(config)
    config.experimental_attention_variant = "dsa"
    with pytest.raises(ValueError, match="packed DeepSeek V4 indexer"):
        dsa.is_packed_dsa_kernel_backend(config)


@pytest.fixture
def packed_npu_config():
    return SimpleNamespace(
        apply_dsa_kernel_fusion=True,
        dsa_kernel_backend="npu",
        attention_backend=AttnBackend.auto,
        experimental_attention_variant="dsv4_hybrid",
    )


@pytest.mark.parametrize(
    "preference,platform",
    [
        ("", "npu"),
        (None, None),
        (None, "cuda"),
        (None, "kunlunxin"),
        (None, "musa"),
        (None, "metax"),
        ("cuda", "npu"),
    ],
)
def test_packed_dsa_requires_npu_vendor(monkeypatch, packed_npu_config, preference, platform):
    if preference is not None:
        monkeypatch.setenv("MG_FL_PREFER", preference)
    selected = None if platform is None else Mock(platform_name=lambda: platform)
    monkeypatch.setattr(platform_manager, "_select_detected_platform", lambda: Mock(platform_name=lambda: "cpu"))
    monkeypatch.setattr(platform_manager, "cur_platform", selected)

    assert not dsa_backend._is_packed_dsa_kernel_backend(packed_npu_config)
    assert cp_utils.get_packed_dsa_indexer(packed_npu_config, csa) is csa.indexer_topk
    assert cp_utils.get_packed_dsa_loss(packed_npu_config, csa) is csa.attention_with_loss


def test_packed_dsa_follows_platform_after_initial_lookup(monkeypatch, packed_npu_config):
    monkeypatch.setattr(platform_manager, "cur_platform", None)
    monkeypatch.setattr(platform_manager, "_select_detected_platform", lambda: Mock(platform_name=lambda: "cpu"))
    assert not dsa_backend._is_packed_dsa_kernel_backend(packed_npu_config)
    assert cp_utils.get_packed_dsa_indexer(packed_npu_config, csa) is csa.indexer_topk
    assert cp_utils.get_packed_dsa_loss(packed_npu_config, csa) is csa.attention_with_loss

    monkeypatch.setattr(platform_manager, "cur_platform", Mock(platform_name=lambda: "npu"))
    assert dsa_backend._is_packed_dsa_kernel_backend(packed_npu_config)
    assert cp_utils.get_packed_dsa_indexer(packed_npu_config, csa).keywords == {"use_native": True}
    assert cp_utils.get_packed_dsa_loss(packed_npu_config, csa).keywords == {"use_indexer_kl": True}

    monkeypatch.setattr(platform_manager, "cur_platform", Mock(platform_name=lambda: "cuda"))
    assert not dsa_backend._is_packed_dsa_kernel_backend(packed_npu_config)
    assert cp_utils.get_packed_dsa_indexer(packed_npu_config, csa) is csa.indexer_topk
    assert cp_utils.get_packed_dsa_loss(packed_npu_config, csa) is csa.attention_with_loss


def test_explicit_npu_config_detects_uninitialized_platform(monkeypatch, packed_npu_config):
    monkeypatch.setattr(platform_manager, "cur_platform", None)
    platform = Mock(platform_name=lambda: "npu")
    detect = Mock(return_value=platform)
    monkeypatch.setattr(platform_manager, "_select_detected_platform", detect)
    dsa_backend.validate_dsa_kernel_backend(packed_npu_config)
    detect.assert_called_once_with()
    assert platform_manager.cur_platform is platform


def test_explicit_npu_rejects_other_vendor(monkeypatch, packed_npu_config):
    monkeypatch.setenv("MG_FL_PREFER", "cuda")
    with pytest.raises(ValueError, match="dsa_kernel_backend must be one of"):
        dsa_backend.validate_dsa_kernel_backend(packed_npu_config)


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


@pytest.mark.parametrize("lazy", [False, True])
def test_explicit_default_on_vendor_matched_target(monkeypatch, lazy):
    target = cp_utils.get_packed_dsa_loss
    key = "cp_utils.get_packed_dsa_loss"
    if lazy:
        decorators.register(
            f"{cp_utils.__name__}.get_packed_dsa_loss",
            f"{csa.__name__}.get_packed_dsa_loss",
        )
        default = csa.get_packed_dsa_loss
    else:
        default = Mock(return_value=object())
        decorators.register_override_method(key, default)
    backend = Mock()
    monkeypatch.setenv("MG_FL_PREFER", "cuda")
    assert decorators.get_override_method(key) is default
    assert target(None, backend) is default(None, backend)
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    assert decorators.get_override_method(key) is csa.get_packed_dsa_loss


@pytest.mark.parametrize("op,keyword", [
    ("packed_csa_indexer_topk", "use_native"),
    ("packed_csa_attention_with_loss", "use_indexer_kl"),
])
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
