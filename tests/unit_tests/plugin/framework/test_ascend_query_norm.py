# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
"""Dispatch and BF16 rounding for DeepSeek V4's query-only normalization."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    _q_rms_norm,
)
from megatron.plugin import decorators
from megatron.plugin.Ascend.transformer.experimental_attention_variant import query_norm
from megatron.plugin.platform import get_platform, platform_npu


def _reference(q, eps):
    return q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)


def test_lazy_registration_and_cpu_fallback(monkeypatch):
    key = "deepseek_v4_hybrid_attention._q_rms_norm"
    assert decorators._lazy_registry[key] == {"npu": f"{query_norm.__name__}.q_rms_norm"}
    monkeypatch.setenv("MG_FL_PREFER", "cuda")
    assert decorators.get_override_method(key) is None
    monkeypatch.setattr(query_norm, "_kernels", Mock(side_effect=AssertionError))
    q = torch.randn(16, 1, 512, requires_grad=True)
    torch.testing.assert_close(query_norm.q_rms_norm(q=q, eps=1e-6), _reference(q, 1e-6))


def test_storage_and_soc_guards(monkeypatch):
    platform = platform_npu.PlatformNPU()
    runtime = SimpleNamespace()
    monkeypatch.setattr(platform_npu, "torch_npu", runtime, raising=False)
    assert not platform.has_plain_storage(None)
    runtime.get_npu_format = lambda t: t.format
    for tag in (0, 2, 3, 29):
        assert platform.has_plain_storage(SimpleNamespace(format=tag)) == (tag in (0, 2))
    monkeypatch.setattr(query_norm, "get_platform", lambda: platform)
    for soc in ("other", "Ascend910_9399", "Ascend910C"):
        monkeypatch.setattr(
            platform, "get_device_properties", lambda i, name=soc: SimpleNamespace(name=name)
        )
        assert query_norm._kernels.__wrapped__(0) is None


def test_kernel_failure_is_not_retried(monkeypatch):
    q = torch.randn(16, 1, 512)
    monkeypatch.setattr(query_norm, "_eligible", lambda *args: True)
    monkeypatch.setattr(query_norm, "_kernels", lambda device: (None, None, 1))
    failing = Mock(side_effect=RuntimeError("launch failed"))
    monkeypatch.setattr(query_norm, "_forward", failing)
    with pytest.raises(RuntimeError, match="launch failed"):
        query_norm.q_rms_norm(q, 1e-6)
    failing.assert_called_once()


@pytest.fixture
def q():
    platform = get_platform()
    if platform.platform_name() != "npu":
        pytest.skip("requires Ascend 910C")
    index = platform.current_device()
    if query_norm._kernels(index) is None:
        pytest.skip("requires the 910C Triton kernels")
    x = torch.randn(33, 64, 512, dtype=torch.bfloat16, device=platform.device(index))
    x[:1].zero_()
    x[1:3].mul_(1e-3)
    x[3:4].mul_(32)
    return x.requires_grad_()


@pytest.mark.parametrize("eps", [1e-6, 1e-5])
@pytest.mark.parametrize("packed", [True, False])
def test_forward_grad_and_recompute(q, eps, packed):
    if not packed:
        q = q.unsqueeze(1)
    before = q.detach().clone()
    dy = torch.randn(*q.shape, 2, device=q.device, dtype=q.dtype)[..., 0]
    ref = _reference(q, eps)
    dx = torch.autograd.grad(ref, q, dy)[0]
    with torch.no_grad():
        assert torch.equal(_q_rms_norm(q, eps), ref)
    with torch.inference_mode():
        assert torch.equal(_q_rms_norm(q, eps), ref)
    out = _q_rms_norm(q=q, eps=eps)
    assert type(out.grad_fn).__name__ == "_QueryNormBackward"
    assert out.dtype == q.dtype and out.data_ptr() != q.data_ptr()
    assert torch.equal(out, ref)
    for retain in (True, False):
        assert torch.equal(torch.autograd.grad(out, q, dy, retain_graph=retain)[0], dx)
    assert torch.equal(q, before)
    leaf = q.detach().requires_grad_()
    checkpoint(_q_rms_norm, leaf, eps, use_reentrant=True).backward(dy)
    assert torch.equal(leaf.grad, dx)


def test_eager_fallbacks(q, monkeypatch):
    for t in (q.half(), q.float(), q[:0], q[:, :1], q[:, :, :256], q.transpose(0, 1)):
        assert not query_norm._eligible(t, 1e-6)
        assert torch.equal(_q_rms_norm(t, 1e-6), _reference(t, 1e-6))
    t = q[:1, :17].contiguous()
    assert not query_norm._eligible(t, 1e-6)
    assert not query_norm._eligible(q, 0.01)
    with torch.autocast("npu", dtype=torch.bfloat16):
        assert not query_norm._eligible(q, 1e-6)
        assert torch.equal(_q_rms_norm(q, 1e-6), _reference(q, 1e-6))
    platform = get_platform()
    monkeypatch.setattr(platform, "current_device", lambda: q.device.index + 1)
    assert not query_norm._eligible(q, 1e-6)
    monkeypatch.setattr(platform, "current_device", lambda: q.device.index)
    monkeypatch.setattr(platform, "is_current_stream_capturing", lambda: True)
    assert not query_norm._eligible(q, 1e-6)
    assert torch.equal(_q_rms_norm(q, 1e-6), _reference(q, 1e-6))


def test_version_and_higher_derivatives(q):
    dy, grad = torch.randn_like(q), torch.randn_like(q)

    def derivatives(fn, use_view, dtype=torch.bfloat16):
        x = q.detach().to(dtype, copy=True).requires_grad_()
        if use_view:
            x = x.view_as(x)
        dx = torch.autograd.grad(fn(x, 1e-6), x, dy.to(dtype), create_graph=True)[0]
        return dx, torch.autograd.grad(dx, x, grad.to(dtype))[0]

    for view in (True, False):
        dx, hvp = derivatives(_q_rms_norm, view)
        ref_dx, ref_hvp = derivatives(_reference, view)
        _, fp32 = derivatives(_reference, view, torch.float32)
        assert torch.equal(dx, ref_dx)
        # Even a nested eager VJP can change the addition order for the three
        # BF16 contributions to the Hessian-vector product.
        assert (hvp.float() - ref_hvp.float()).norm() < 0.005 * ref_hvp.float().norm()
        assert (hvp.float() - fp32).norm() < 0.02 * fp32.norm()
    y = _q_rms_norm(q, 1e-6)
    with torch.no_grad():
        q.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.backward(dy)


def test_batched_gradients_and_forward_ad(q, monkeypatch):
    x = q[1:2].detach().requires_grad_()
    dy = torch.randn(2, *x.shape, device=q.device, dtype=q.dtype)

    def batched(fn):
        return torch.autograd.grad(fn(x, 1e-6), x, dy, is_grads_batched=True)[0]

    assert torch.equal(batched(_q_rms_norm), batched(_reference))
    # transfer_to_npu disables TorchScript, including the optional JVP decompositions.
    monkeypatch.setenv("PYTORCH_JIT", "0")
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, dy[0])
        assert not query_norm._eligible(dual, 1e-6)
        a = torch.autograd.forward_ad.unpack_dual(_q_rms_norm(dual, 1e-6))
        b = torch.autograd.forward_ad.unpack_dual(_reference(dual, 1e-6))
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_backward_rechecks_storage_and_capture(q, monkeypatch):
    grad = torch.randn_like(q)
    y = _q_rms_norm(q, 1e-6)
    monkeypatch.setattr(get_platform(), "is_current_stream_capturing", lambda: True)
    assert torch.equal(
        torch.autograd.grad(y, q, grad)[0], torch.autograd.grad(_reference(q, 1e-6), q, grad)[0]
    )


def test_recomputed_higher_grad_does_not_call_leaf_hook_twice(q):
    calls = []
    q.register_hook(lambda t: calls.append(t))
    torch.autograd.grad(_q_rms_norm(q, 1e-6).sum(), q, create_graph=True)
    assert len(calls) == 1
