# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for grouped output projection, including a CPU operator stand-in."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    _grouped_output_projection,
    _project_and_flatten_groups,
)
from megatron.plugin.Ascend.transformer.experimental_attention_variant import (
    grouped_output_projection as ascend,
)
from megatron.plugin.platform import get_platform


def _reference(x, w):
    return torch.einsum("...gd,grd->...gr", x, w)


def _bmm(x, w, *, perm_x1, perm_y, perm_x2=(0, 1, 2)):
    return torch.bmm(x.permute(perm_x1), w.permute(perm_x2)).permute(perm_y).contiguous()


@pytest.fixture
def simulated_op(monkeypatch):
    """Replace only the device checks and operator, keeping the real shape guards and autograd."""
    op = Mock(side_effect=_bmm)
    monkeypatch.setattr(ascend, "_eager_npu", lambda x, w: True)
    monkeypatch.setattr(ascend, "_transpose_bmm", lambda device: op)
    return op


def _inputs(device="cpu"):
    # Small integers make these contractions exactly representable in BF16.
    def make(*shape):
        return torch.randint(-1, 2, shape, device="cpu").to(device=device, dtype=torch.bfloat16)

    return make(8, 2, 4, 256), make(4, 128, 256), make(8, 2, 4, 128)


def _check(y, x, w, dy):
    inputs = [t for t in (x, w) if t.requires_grad]
    ref = _reference(x, w)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    grads = torch.autograd.grad(y, inputs, dy)
    expected = torch.autograd.grad(ref, inputs, dy)
    for actual, wanted in zip(grads, expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


@pytest.mark.parametrize("need_x,need_w", [(True, True), (False, True), (True, False)])
@pytest.mark.parametrize("strided_grad", [False, True])
def test_projection_and_gradients(simulated_op, need_x, need_w, strided_grad):
    x, w, dy = _inputs()
    x.requires_grad_(need_x)
    w.requires_grad_(need_w)
    if strided_grad:
        dy = torch.stack((dy, dy), dim=-1)[..., 0]
    saved = []

    def pack(tensor):
        saved.append(tensor.data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = ascend.grouped_output_projection(x=x, weight=w)
    assert saved == [t.data_ptr() for t, need in ((x, need_w), (w, need_x)) if need]
    assert y.is_contiguous() and y.flatten(-2).data_ptr() == y.data_ptr()
    _check(y, x, w, dy)
    assert simulated_op.call_count == 1 + int(need_x and not strided_grad)


def test_eligibility_is_per_call(simulated_op):
    """The same plugin handles different shapes, interleaved with unsupported projections."""
    x, w, _ = _inputs()
    other = torch.randint(-1, 2, (7, 3, 128), dtype=x.dtype)
    param = torch.nn.Parameter(torch.randint(-1, 2, (3, 256, 128), dtype=x.dtype))
    for a, b, expected_calls in (
        (x, w, 1),
        (x.float(), w.float(), 1),
        (other, param, 2),
        (x.transpose(0, 1), w, 2),
        (x[:1], w, 3),
    ):
        out = ascend.grouped_output_projection(a, b)
        torch.testing.assert_close(out, _reference(a, b), rtol=0, atol=0)
        assert simulated_op.call_count == expected_calls


def test_no_grad_forward_uses_no_autograd_context(simulated_op):
    x, w, _ = _inputs()
    x.requires_grad_()
    w.requires_grad_()
    with patch.object(ascend._GroupBmm, "apply", side_effect=AssertionError):
        for context in (torch.no_grad(), torch.inference_mode()):
            with context:
                y = ascend.grouped_output_projection(x, w)
                torch.testing.assert_close(y, _reference(x, w), rtol=0, atol=0)
                assert y.is_contiguous() and not y.requires_grad
    assert simulated_op.call_count == 2


def test_recompute_and_flat_parameter_accumulation(simulated_op):
    x, w, dy = _inputs()
    param = torch.nn.Parameter(w.flatten(0, 1))
    x.requires_grad_()
    passes = []

    def project(t):
        passes.append(torch.is_grad_enabled())
        return ascend.grouped_output_projection(t, param.view_as(w)).flatten(-2)

    for _ in range(2):
        checkpoint(project, x, use_reentrant=True).backward(dy.flatten(-2))
    dx, dw = torch.autograd.grad(_reference(x, param.view_as(w)), (x, param), dy)
    torch.testing.assert_close(x.grad, 2 * dx, rtol=0, atol=0)
    torch.testing.assert_close(param.grad, 2 * dw, rtol=0, atol=0)
    assert passes == [False, True] * 2
    assert simulated_op.call_count == 6


def test_differentiable_backward():
    x = torch.randn(5, 2, 3, dtype=torch.double, requires_grad=True)
    w = torch.randn(2, 4, 3, dtype=torch.double, requires_grad=True)
    with patch.object(ascend, "_eager_npu", return_value=True):
        assert torch.autograd.gradgradcheck(
            lambda a, b: ascend._GroupBmm.apply(a, b, _bmm), (x, w), fast_mode=True
        )


def test_forward_ad_and_vmap_use_original(simulated_op):
    x, w, _ = _inputs()
    project = ascend.grouped_output_projection
    actual = torch.vmap(project, in_dims=(0, None))(x, w)
    torch.testing.assert_close(actual, _reference(x, w), rtol=0, atol=0)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(w, torch.ones_like(w))
        y = torch.autograd.forward_ad.unpack_dual(project(x, dual))
        torch.testing.assert_close(y.tangent, _reference(x, torch.ones_like(w)), rtol=0, atol=0)
    simulated_op.assert_not_called()


def test_batched_gradients_skip_fused_dx(simulated_op):
    x, w, dy = _inputs()
    x.requires_grad_()
    w.requires_grad_()
    grads = torch.stack((dy, -dy))

    def vjp(fn):
        return torch.autograd.grad(fn(x, w), (x, w), grads, is_grads_batched=True)

    torch.testing.assert_close(
        vjp(ascend.grouped_output_projection), vjp(_reference), rtol=0, atol=0
    )
    simulated_op.assert_called_once()


def test_tracing_uses_original(simulated_op):
    x, w, _ = _inputs()
    for project in (ascend.grouped_output_projection, _project_and_flatten_groups):
        expected = _reference(x, w)
        if project is _project_and_flatten_groups:
            expected = expected.flatten(-2)
        for traced in (
            torch.fx.symbolic_trace(project),
            torch.jit.trace(project, (x, w), check_trace=False),
        ):
            torch.testing.assert_close(traced(x, w), expected, rtol=0, atol=0, check_stride=True)
    simulated_op.assert_not_called()


def test_tensor_subclasses_keep_original_dispatch(simulated_op):
    class CustomTensor(torch.Tensor):
        pass

    x, w, _ = _inputs()
    for a, b in ((x.as_subclass(CustomTensor), w), (x, w.as_subclass(CustomTensor))):
        out = ascend.grouped_output_projection(a, b)
        assert isinstance(out, CustomTensor)
        torch.testing.assert_close(out, _reference(a, b), rtol=0, atol=0, check_stride=True)
    simulated_op.assert_not_called()


def test_fullgraph_projection():
    """A fresh override lookup or a warmed cache must not break the projection graph."""
    x, w, dy = _inputs()
    x.requires_grad_()
    w.requires_grad_()
    compiled = torch.compile(_project_and_flatten_groups, backend="eager", fullgraph=True)
    out = compiled(x, w)
    assert out.shape == dy.flatten(-2).shape
    _check(out.view_as(dy), x, w, dy)


def test_fallbacks_preserve_einsum_semantics(simulated_op):
    x, w, _ = _inputs()
    for a, b in (
        (x[:0], w),
        (x.transpose(0, 1), w),
        (x, w.transpose(1, 2).contiguous().transpose(1, 2)),
        (x.float(), w.float()),
        (x, w[:, :127].contiguous()),
        (x[..., :127].contiguous(), w[..., :127].contiguous()),
        (x[:, :, :1].contiguous(), w),  # Broadcast allowed by einsum.
        (x[0, 0], w),
    ):
        actual = ascend.grouped_output_projection(a, b)
        torch.testing.assert_close(actual, _reference(a, b), rtol=0, atol=0, check_stride=True)
    with pytest.raises(RuntimeError):
        ascend.grouped_output_projection(x, w[:2])
    simulated_op.assert_not_called()


@pytest.mark.parametrize("width,rank", [(256, 128), (128, 256)])
def test_group_stride_limit(simulated_op, width, rank):
    x = torch.empty(16, 256, width, dtype=torch.bfloat16, device="meta")
    w = torch.empty(256, rank, width, dtype=x.dtype, device="meta")
    assert ascend._projection_op(x, w) is None


def test_missing_operator(monkeypatch, simulated_op):
    monkeypatch.setattr(ascend, "_transpose_bmm", lambda device: None)
    x, w, dy = _inputs()
    x.requires_grad_()
    w.requires_grad_()
    _check(ascend.grouped_output_projection(x, w), x, w, dy)
    simulated_op.assert_not_called()


def test_device_and_capture_guards(monkeypatch):
    x = SimpleNamespace(device=SimpleNamespace(type="npu", index=0), dtype=torch.bfloat16)
    w = SimpleNamespace(format=2)
    x.format = 0
    extension = SimpleNamespace(get_npu_format=lambda t: t.format)
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    platform = Mock()
    platform.platform_name.return_value = "npu"
    platform.current_device.return_value = 1
    monkeypatch.setattr(ascend, "get_platform", lambda: platform)
    assert not ascend._eager_npu(x, w)
    platform.current_device.return_value = 0
    platform.is_current_stream_capturing.return_value = True
    assert not ascend._eager_npu(x, w)
    platform.is_current_stream_capturing.return_value = False
    runtime = Mock(wraps=torch)
    monkeypatch.setattr(ascend, "torch", runtime)
    runtime.is_autocast_enabled.return_value = True
    runtime.get_autocast_dtype.return_value = torch.float16
    assert not ascend._eager_npu(x, w)
    runtime.get_autocast_dtype.return_value = torch.bfloat16
    assert ascend._eager_npu(x, w)
    x.format = 2
    assert ascend._eager_npu(x, w)
    w.format = 29
    assert not ascend._eager_npu(x, w)
    x.format, w.format = 3, 2
    assert not ascend._eager_npu(x, w)
    extension.get_npu_format = None
    assert not ascend._eager_npu(x, w)
    del extension.get_npu_format
    assert not ascend._eager_npu(x, w)


def test_operator_availability(monkeypatch):
    platform = Mock()
    monkeypatch.setattr(ascend, "get_platform", lambda: platform)
    resolve = ascend._transpose_bmm.__wrapped__  # Do not populate the device cache with a mock.
    platform.get_device_properties.return_value.name = "Ascend910_9382"
    platform.is_bf16_supported.return_value = True
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    assert resolve(0) is None
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_transpose_batchmatmul=None))
    assert resolve(0) is None
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_transpose_batchmatmul=_bmm))
    assert resolve(0) is _bmm
    platform.get_device_properties.return_value.name = "Ascend910C"
    assert resolve(0) is _bmm
    platform.is_bf16_supported.return_value = False
    assert resolve(0) is None
    platform.is_bf16_supported.return_value = True
    for name in ("Ascend910B", "Ascend950", "", None):
        platform.get_device_properties.return_value.name = name
        assert resolve(0) is None


@pytest.mark.parametrize("phase", ["forward", "backward"])
def test_device_failure_is_not_retried(simulated_op, phase):
    x, w, dy = _inputs()
    x.requires_grad_()
    if phase == "backward":
        y = ascend.grouped_output_projection(x, w)
    simulated_op.side_effect = RuntimeError("operator failed")
    with pytest.raises(RuntimeError, match="operator failed"):
        if phase == "forward":
            ascend.grouped_output_projection(x, w)
        else:
            y.backward(dy)
    assert simulated_op.call_count == (1 if phase == "forward" else 2)


def test_non_npu_keeps_original_path():
    device = "cuda" if get_platform().platform_name() == "cuda" else "cpu"
    x, w, dy = _inputs(device)
    x.requires_grad_()
    w.requires_grad_()
    with patch.object(ascend, "_transpose_bmm", side_effect=AssertionError):
        for _ in range(2):  # Cold and cached override lookup.
            y = _grouped_output_projection(x=x, weight=w)
            assert y.stride() == _reference(x, w).stride()
            _check(y, x, w, dy)


def test_910c_dispatch_and_gradients():
    """Eligible 910C calls should automatically use the operator on cold and warm dispatch."""
    platform = get_platform()
    if platform.platform_name() != "npu" or not platform.get_device_properties().name.startswith(
        ("Ascend910_93", "Ascend910C")
    ):
        pytest.skip("Requires Ascend 910C")
    x, w, dy = _inputs("npu")
    x.requires_grad_()
    w.requires_grad_()
    with patch.object(ascend, "_token_major_bmm", wraps=ascend._token_major_bmm) as bmm:
        for _ in range(2):
            y = _grouped_output_projection(x, w)
            _check(y, x, w, dy)
            assert y.is_contiguous()
        platform.synchronize()
        assert bmm.call_count == 4
