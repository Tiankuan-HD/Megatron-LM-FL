# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Exercise real DSA provider registration without requiring vendor hardware."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from megatron.core.transformer.experimental_attention_variant import dsa_kernels
from megatron.plugin import decorators


@pytest.fixture(autouse=True)
def isolate_dispatch(monkeypatch):
    for name in ("_plugin_registry", "_lazy_registry", "_plugin_impl_cache"):
        monkeypatch.setattr(decorators, name, {})
    monkeypatch.setattr(decorators, "_original_impl_cache", set())
    monkeypatch.setattr(dsa_kernels, "_BACKEND", None)
    monkeypatch.setattr(dsa_kernels, "_BACKEND_SELECTION", None)
    runpy.run_path(str(Path(decorators.__file__).with_name("override_registry.py")))


@pytest.mark.parametrize("vendor", ["", "cuda", "musa", "kunlunxin", "metax", "npu"])
def test_dsa_provider_selection(monkeypatch, vendor):
    monkeypatch.setenv("MG_FL_PREFER", vendor)
    cfg = SimpleNamespace(attention_backend="auto", experimental_attention_variant="dsa")
    for name in ("none", "cudnn"):
        cfg.dsa_kernel_backend = name
        assert dsa_kernels.use_fused_dsa_kernels(cfg) == (name != "none")
        mla = SimpleNamespace(config=cfg)
        assert dsa_kernels.prepare_absorbed_training_inputs(mla, None, None, None) is None
    cfg.dsa_kernel_backend = "unknown"
    with pytest.raises(ValueError, match="unknown"):
        dsa_kernels.validate_dsa_kernel_backend(cfg)
    cfg.dsa_kernel_backend = "npu"
    if vendor != "npu":
        with pytest.raises(ValueError, match="npu"):
            dsa_kernels.validate_dsa_kernel_backend(cfg)
        return
    assert dsa_kernels.use_fused_dsa_kernels(cfg)
    cfg.attention_backend = "unfused"
    assert not dsa_kernels.use_fused_dsa_kernels(cfg)
    cfg.attention_backend = "auto"
    cfg.experimental_attention_variant = "dsv4_hybrid"
    assert not dsa_kernels.use_fused_dsa_kernels(cfg)
