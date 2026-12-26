# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Exercise real DSA provider registration without requiring vendor hardware."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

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


def _npu_config(loss_coeff):
    return SimpleNamespace(
        experimental_attention_variant="dsa",
        dsa_kernel_backend="npu",
        attention_backend="auto",
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_loss_coeff=loss_coeff,
    )


def test_ascend_dsa_dependencies(monkeypatch):
    """No TE-FL DSA registrations are required. Split KL is optional without loss."""
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_available=lambda: True), raising=False)
    ops = SimpleNamespace(npu_lightning_indexer=object, npu_sparse_flash_attention=object)
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    with pytest.raises(RuntimeError, match="npu_sparse_flash_attention_grad"):
        dsa_kernels.validate_dsa_kernel_backend(_npu_config(0))
    ops.npu_sparse_flash_attention_grad = object
    dsa_kernels.validate_dsa_kernel_backend(_npu_config(0))
    with pytest.raises(RuntimeError, match="cann_ops_transformer"):
        dsa_kernels.validate_dsa_kernel_backend(_npu_config(0.01))
    cann = SimpleNamespace(
        sparse_lightning_indexer_kl_loss_grad_metadata=object,
        sparse_lightning_indexer_kl_loss_grad=object,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", cann)
    dsa_kernels.validate_dsa_kernel_backend(_npu_config(0.01))


def test_ascend_dsa_calls_native_indexer(monkeypatch):
    """Exercise the Megatron hook with a CPU stub for the native indexer."""
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    backend = dsa_kernels._load_backend(_npu_config(0))
    monkeypatch.setattr(backend, "_supported", lambda *args: True)
    calls = []

    def indexer(q, k, weights, *, sparse_count, sparse_mode):
        calls.append((q.shape, k.shape, weights.shape, sparse_count, sparse_mode))
        return torch.tensor([[[[0, -1]], [[1, 0]]]], dtype=torch.int32), None

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_lightning_indexer=indexer))
    ids, lengths = backend.run_fused_qk_topk(
        q=torch.zeros(2, 1, 8, 128),
        k=torch.zeros(2, 1, 128),
        weights=torch.zeros(2, 1, 8),
        index_topk=2,
        starts=torch.tensor([0, 0]),
        ends=torch.tensor([1, 2]),
        block_size=2,
    )
    assert calls == [((1, 2, 8, 128), (1, 2, 1, 128), (1, 2, 8), 2, 3)]
    assert ids.tolist() == [[[0, -1], [1, 0]]]
    assert lengths.tolist() == [[1, 2]]
