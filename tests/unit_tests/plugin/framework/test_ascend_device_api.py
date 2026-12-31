# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Device services used by the Ascend kernels and bounded FC2 offload."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch

from megatron.plugin.Ascend.fusions import linear_cross_entropy as ce
from megatron.plugin.Ascend.tensor_parallel import row_offload
from megatron.plugin.Ascend.transformer import attention
from megatron.plugin.Ascend.transformer.experimental_attention_variant import dsa_kernels, hadamard
from megatron.plugin.platform import get_platform, platform_npu


def test_runtime_probe_and_device_scope(monkeypatch):
    runtime = MagicMock()
    runtime.device.return_value.__exit__.return_value = False
    monkeypatch.setattr(platform_npu, "torch_npu", SimpleNamespace(npu=runtime), raising=False)
    monkeypatch.setattr(platform_npu, "torch", SimpleNamespace(npu=runtime))
    platform = platform_npu.PlatformNPU()
    runtime.is_available.return_value = False
    assert not platform.is_runtime_available()
    runtime.is_available.side_effect = RuntimeError("runtime failure")
    with pytest.raises(RuntimeError, match="runtime failure"):
        platform.is_runtime_available()
    with pytest.raises(ValueError, match="kernel failure"):
        with platform.device_context(3):
            raise ValueError("kernel failure")
    runtime.device.assert_called_once_with(3)
    runtime.device.return_value.__exit__.assert_called_once()
    for enabled in (True, False):
        runtime.matmul.allow_hf32 = enabled
        assert platform.is_matmul_hf32_enabled() is enabled


def test_vector_cores_cached_per_device_and_failures_propagate(monkeypatch):
    driver = Mock()
    query = driver.active.utils.get_device_properties
    query.side_effect = [
        RuntimeError("unavailable"),
        {"num_vectorcore": 48},
        {"num_vectorcore": 32},
    ]
    monkeypatch.setitem(
        sys.modules, "triton", SimpleNamespace(runtime=SimpleNamespace(driver=driver))
    )
    platform = platform_npu.PlatformNPU()
    with pytest.raises(RuntimeError, match="unavailable"):
        platform.get_vector_core_count(1)
    assert [platform.get_vector_core_count(i) for i in (1, 2, 1)] == [48, 32, 48]
    assert query.call_args_list == [call(1), call(1), call(2)]


def test_kernel_launch_bounds(monkeypatch):
    pytest.importorskip("triton")
    from megatron.plugin.Ascend.fusions import linear_cross_entropy_kernels, weighted_swiglu_kernels
    from megatron.plugin.Ascend.ssm import causal_conv1d_kernels, gated_norm_kernels

    platform = Mock()
    for module in (
        linear_cross_entropy_kernels,
        weighted_swiglu_kernels,
        causal_conv1d_kernels,
        gated_norm_kernels,
    ):
        monkeypatch.setattr(module, "get_platform", lambda: platform)
    tensor = SimpleNamespace(device=SimpleNamespace(index=3), numel=lambda: 2048 * 65536)
    platform.get_vector_core_count.return_value = 0
    assert causal_conv1d_kernels._grid(tensor, 10) == (1,)
    assert linear_cross_entropy_kernels._vector_cores(3) == 1
    platform.get_vector_core_count.return_value = 65536
    assert gated_norm_kernels._launch_options(tensor) == (65535, 2048)
    assert platform.get_vector_core_count.call_args_list == [call(3)] * 3
    platform.get_vector_core_count.return_value = 2
    kernel = MagicMock()
    monkeypatch.setattr(weighted_swiglu_kernels, "_clamped_swiglu_forward", kernel)
    weighted_swiglu_kernels.clamped_swiglu_forward(torch.zeros(32, 64), None, 1.0)
    kernel.__getitem__.assert_called_once_with((2,))


@pytest.mark.parametrize("total,limit", [(8 << 30, 1 << 30), (64 << 30, 4 << 30)])
def test_ce_logits_budget(monkeypatch, total, limit):
    platform = Mock()
    platform.total_memory.return_value = total
    monkeypatch.setattr(ce, "get_platform", lambda: platform)
    assert ce._logits_save_limit_bytes(3) == limit
    platform.total_memory.assert_called_once_with(3)


def test_cpu_fallback_without_npu_services(monkeypatch):
    unavailable = Mock(side_effect=AssertionError("unexpected device probe"))
    for module in (attention, row_offload, dsa_kernels, hadamard):
        monkeypatch.setattr(module, "get_platform", unavailable)
    x = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.bfloat16)
    assert row_offload.offload(x) is None
    assert not dsa_kernels._supports_absorbed_attention_layout(x, x)
    torch.testing.assert_close(attention.apply_output_gate(None, x, torch.zeros_like(x)), x / 2)
    torch.testing.assert_close(hadamard._hadamard_transform(x, 1), x.new_tensor([[6, 2, 0]]))
    unavailable.assert_not_called()


@pytest.fixture
def npu():
    platform = get_platform()
    if platform.platform_name() != "npu":
        pytest.skip("Ascend NPU required")
    return platform


@pytest.mark.parametrize("hf32,capturing", [(False, False), (True, False), (False, True)])
def test_npu_hadamard_policy(monkeypatch, npu, hf32, capturing):
    monkeypatch.setattr(npu, "is_matmul_hf32_enabled", lambda: hf32)
    monkeypatch.setattr(npu, "is_current_stream_capturing", lambda: capturing)
    matrix = Mock(wraps=hadamard._hadamard_matrix)
    monkeypatch.setattr(hadamard, "_hadamard_matrix", matrix)
    x = torch.tensor([[1, 2, 3]], device="npu", dtype=torch.bfloat16, requires_grad=True)
    y = hadamard._hadamard_transform(x, 1.0)
    assert matrix.call_count == int(not hf32 and not capturing)
    torch.testing.assert_close(y, x.new_tensor([[6, 2, 0]]))
    (dx,) = torch.autograd.grad(y.sum(), (x,))
    torch.testing.assert_close(dx, x.new_tensor([[3, 1, 1]]))


@pytest.mark.parametrize("capturing", [False, True])
def test_npu_dsa_capture_policy(monkeypatch, npu, capturing):
    monkeypatch.setattr(npu, "is_current_stream_capturing", lambda: capturing)
    q = torch.empty(2, 1, 16, 576, device="npu", dtype=torch.bfloat16)
    assert dsa_kernels._supports_absorbed_attention_layout(q, q[:, :, :1]) is not capturing
    index_q = q.new_empty(2, 1, 8, 128)
    index_k = q.new_empty(2, 1, 128)
    weights = q.new_empty(2, 1, 8)
    bounds = q.new_empty(2, dtype=torch.int32)
    supported = dsa_kernels._supported(index_q, index_k, weights, bounds, bounds, 2, True, 1)
    assert supported is not capturing


def test_npu_offload_reuses_slot_across_streams(monkeypatch, npu):
    monkeypatch.setattr(row_offload, "_pool", None)
    monkeypatch.setattr(row_offload, "_SLOT_BYTES", 1024)
    monkeypatch.setattr(row_offload, "_MAX_SLOTS", 1)
    outputs = []
    for i in range(4):
        x = torch.full((32,), i, dtype=torch.bfloat16, device="npu")
        shard = row_offload.offload(x)
        assert shard.pool.io.api is npu
        assert row_offload.offload(x) is None
        shard.prefetch()
        outputs.append(shard.load())
    for i, actual in enumerate(outputs):
        torch.testing.assert_close(actual, torch.full_like(actual, i))
    shard = row_offload.offload(x)
    x.add_(1)
    shard.prefetch()
    with pytest.raises(RuntimeError, match="mutated"):
        shard.load()
