# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""GDN dispatch, fallback, and Ascend training regression tests."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.plugin import decorators

P = importlib.import_module("megatron.plugin.Ascend.ssm.chunk_gated_delta_rule")
C = importlib.import_module("megatron.plugin.Ascend.ssm.causal_conv1d")


@pytest.fixture(autouse=True)
def isolate_dispatch(monkeypatch):
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    for name in ("_plugin_registry", "_lazy_registry", "_plugin_impl_cache"):
        monkeypatch.setattr(decorators, name, {})
    monkeypatch.setattr(decorators, "_original_impl_cache", set())
    for method, module, impl in (
        ("_normalize_qk", "chunk_gated_delta_rule", "normalize_qk"),
        ("_gated_delta_rule", "chunk_gated_delta_rule", "gated_delta_rule"),
        ("_causal_conv1d", "causal_conv1d", "gated_delta_net_conv1d"),
    ):
        decorators.register(
            target="megatron.core.ssm.gated_delta_net.GatedDeltaNet." + method,
            impl="megatron.plugin.Ascend.ssm." + module + "." + impl,
            vendor="npu",
        )
    P._load_kernels.cache_clear()
    P._get_gdn_function.cache_clear()
    yield
    P._load_kernels.cache_clear()
    P._get_gdn_function.cache_clear()


@pytest.mark.parametrize("vendor,deterministic", [("npu", False), ("npu", True), ("cpu", False)])
def test_recurrence_dispatch(monkeypatch, vendor, deterministic):
    from megatron.core.ssm.gated_delta_net import GatedDeltaNet

    monkeypatch.setenv("MG_FL_PREFER", vendor)
    optimized, native = Mock(), Mock()
    monkeypatch.setattr(P, "chunk_gated_delta_rule", optimized)
    layer = SimpleNamespace(
        config=SimpleNamespace(deterministic_mode=deterministic), gated_delta_rule=native
    )
    args = (object(), object(), object())
    options = dict(cu_seqlens=object(), initial_state=object(), output_final_state=True)
    selected = native if deterministic or vendor == "cpu" else optimized
    assert GatedDeltaNet._gated_delta_rule(layer, *args, **options) is selected.return_value
    selected.assert_called_once_with(*args, **options)
    (optimized if selected is native else native).assert_not_called()


@pytest.mark.parametrize("vendor", ["npu", "cpu"])
@pytest.mark.parametrize("method", ["_normalize_qk", "_causal_conv1d"])
def test_helper_dispatch(monkeypatch, vendor, method):
    core = importlib.import_module("megatron.core.ssm.gated_delta_net")
    monkeypatch.setenv("MG_FL_PREFER", vendor)
    name = "l2norm" if method == "_normalize_qk" else "causal_conv1d"
    target = (P if name == "l2norm" else C) if vendor == "npu" else core
    replacement = Mock()
    monkeypatch.setattr(target, name, replacement, raising=False)
    x = object()
    if name == "l2norm":
        result = core.GatedDeltaNet._normalize_qk(object(), x)
        replacement.assert_called_once_with(x)
    else:
        result = core.GatedDeltaNet._causal_conv1d(object(), x=x, activation="silu")
        replacement.assert_called_once_with(x=x, activation="silu")
    assert result is replacement.return_value


def test_fallback_preserves_arguments(monkeypatch):
    fallback = Mock()
    monkeypatch.setitem(
        sys.modules, "fla.ops.gated_delta_rule", SimpleNamespace(chunk_gated_delta_rule=fallback)
    )
    values = [object() for _ in range(5)]
    options = dict(
        scale=0.2,
        initial_state=object(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=object(),
        head_first=True,
    )
    assert P.chunk_gated_delta_rule(*values, **options) is fallback.return_value
    fallback.assert_called_once_with(**dict(zip(("q", "k", "v", "g", "beta"), values)), **options)


@pytest.mark.parametrize("missing", ["fla_npu", "fla_npu.ops.triton", "unrelated_dependency"])
def test_optional_import(monkeypatch, missing):
    def fail(name):
        raise ModuleNotFoundError(name=missing)

    monkeypatch.setattr(P.importlib, "import_module", fail)
    if missing == "fla_npu":
        assert P._optional_module("fla_npu.ops.triton") is None
    else:
        with pytest.raises(ModuleNotFoundError):
            P._optional_module("fla_npu.ops.triton")


def test_kernel_execution_error_propagates(monkeypatch):
    kernel = Mock(side_effect=ImportError("kernel execution failed"))
    monkeypatch.setattr(P, "_optional_module", lambda name: SimpleNamespace(l2norm=kernel))
    with pytest.raises(ImportError, match="kernel execution failed"):
        P.l2norm(
            SimpleNamespace(
                device=SimpleNamespace(type="npu"),
                dtype=torch.float32,
                shape=(16, 128),
                numel=lambda: 2048,
            )
        )


def test_kernel_loading_retry_and_cache(monkeypatch):
    importer = Mock(side_effect=ImportError("broken installation"))
    monkeypatch.setattr(P.importlib, "import_module", importer)
    with pytest.raises(ImportError, match="broken installation"):
        P._load_kernels()
    assert P._load_kernels.cache_info().currsize == 0
    importer.side_effect = None
    first = P._load_kernels()
    importer.reset_mock()
    assert P._load_kernels() is first
    importer.assert_not_called()


@pytest.mark.parametrize("rows", [7, 16, 17])
def test_normalization_backend(monkeypatch, rows):
    native, fallback = Mock(), Mock()
    monkeypatch.setattr(P, "_has_dynamic_l2norm", lambda: False)
    monkeypatch.setattr(P, "_optional_module", lambda name: SimpleNamespace(l2norm=native))
    monkeypatch.setitem(sys.modules, "fla.modules.l2norm", SimpleNamespace(l2norm=fallback))
    x = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.bfloat16,
        shape=(rows, 128),
        numel=lambda: rows * 128,
    )
    selected = fallback if rows % 16 else native
    assert P.l2norm(x, eps=1e-5, output_dtype=torch.float32) is selected.return_value
    selected.assert_called_once_with(x, eps=1e-5, output_dtype=torch.float32)


@pytest.mark.parametrize(
    "device,dtype,width,disabled,use_fla",
    [
        ("npu", torch.bfloat16, 128, False, True),
        ("npu", torch.float16, 128, False, True),
        ("npu", torch.bfloat16, 128, True, False),
        ("npu", torch.float32, 128, False, False),
        ("npu", torch.bfloat16, 64, False, False),
        ("cpu", torch.bfloat16, 128, False, True),
    ],
)
def test_dynamic_normalization_dispatch(monkeypatch, device, dtype, width, disabled, use_fla):
    native, fla = Mock(), Mock()
    backend = SimpleNamespace(backend_type="triton_ascend", l2norm_fwd=Mock(), l2norm_bwd=Mock())
    registry = SimpleNamespace(get_active=lambda: backend)
    monkeypatch.setenv("FLA_DISABLE_BACKEND_DISPATCH", "1" if disabled else "0")
    monkeypatch.setitem(
        sys.modules, "fla.modules.backends", SimpleNamespace(modules_registry=registry)
    )
    monkeypatch.setitem(sys.modules, "fla.modules.l2norm", SimpleNamespace(l2norm=fla))
    monkeypatch.setattr(P, "_optional_module", lambda name: SimpleNamespace(l2norm=native))
    x = SimpleNamespace(
        device=SimpleNamespace(type=device),
        dtype=dtype,
        shape=(1, 24688, 8, width),
        numel=lambda: 24688 * 8 * width,
    )
    selected = fla if use_fla else native
    assert P.l2norm(x, eps=1e-5, output_dtype=torch.float32) is selected.return_value
    selected.assert_called_once_with(x, eps=1e-5, output_dtype=torch.float32)
    (native if use_fla else fla).assert_not_called()


def test_normalization_missing_backends(monkeypatch):
    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)
    monkeypatch.setitem(sys.modules, "fla.modules.backends", None)
    assert not P._has_dynamic_l2norm()
    backend = SimpleNamespace(backend_type="triton_ascend", l2norm_fwd=Mock())
    registry = SimpleNamespace(get_active=lambda: backend)
    monkeypatch.setitem(
        sys.modules, "fla.modules.backends", SimpleNamespace(modules_registry=registry)
    )
    assert not P._has_dynamic_l2norm()
    fallback = Mock()
    monkeypatch.setitem(sys.modules, "fla.modules.l2norm", SimpleNamespace(l2norm=fallback))
    monkeypatch.setattr(P, "_optional_module", lambda name: None)
    x = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.bfloat16,
        shape=(16, 128),
        numel=lambda: 2048,
    )
    assert P.l2norm(x) is fallback.return_value
    fallback.assert_called_once_with(x, eps=1e-6, output_dtype=None)


@pytest.mark.parametrize(
    "options",
    [
        dict(backend="cuda"),
        dict(custom_option=3),
        dict(cu_seqlens=object()),
        dict(initial_state=object()),
        dict(output_final_state=True),
    ],
)
def test_convolution_fallback(monkeypatch, options):
    fallback = Mock()
    monkeypatch.setitem(
        sys.modules, "fla.modules.convolution", SimpleNamespace(causal_conv1d=fallback)
    )
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), ndim=3)
    assert C.causal_conv1d(x, weight=object(), **options) is fallback.return_value
    for key, value in options.items():
        assert fallback.call_args.kwargs[key] is value


@pytest.fixture
def supported_inputs():
    device = SimpleNamespace(type="npu")
    tensors = [
        SimpleNamespace(device=device, dtype=torch.bfloat16, shape=(1, 65, 2, 128), ndim=4)
        for _ in range(3)
    ]
    tensors.extend(
        SimpleNamespace(device=device, dtype=dtype, shape=(1, 65, 2), ndim=3)
        for dtype in (torch.float32, torch.bfloat16)
    )
    return dict(
        zip(("q", "k", "v", "g", "beta"), tensors),
        initial_state=None,
        output_final_state=False,
        cu_seqlens=None,
    )


@pytest.mark.parametrize("layout", [{}, {"head_first": False}], ids=["default", "sequence_first"])
def test_packed_fallback_uses_default_layout(monkeypatch, supported_inputs, layout):
    fallback = Mock()
    monkeypatch.setitem(
        sys.modules, "fla.ops.gated_delta_rule", SimpleNamespace(chunk_gated_delta_rule=fallback)
    )
    supported_inputs["cu_seqlens"] = torch.tensor([0, 1, 65], dtype=torch.int32)
    assert P.chunk_gated_delta_rule(**supported_inputs, **layout) is fallback.return_value
    fallback.assert_called_once_with(**supported_inputs, scale=None, use_qk_l2norm_in_kernel=False)


def test_supported_input(supported_inputs):
    assert P._npu_kernels_support(**supported_inputs)


@pytest.mark.parametrize(
    "target,change",
    [
        ("q", dict(device=SimpleNamespace(type="cpu"))),
        ("k", dict(device=SimpleNamespace(type="npu", index=1))),
        ("k", dict(dtype=torch.float32)),
        ("v", dict(shape=(1, 66, 2, 128))),
        ("g", dict(ndim=4)),
        ("g", dict(shape=(1, 66, 2))),
        ("g", dict(dtype=torch.bfloat16)),
        ("beta", dict(dtype=torch.float32)),
        ("qkv", dict(shape=(1, 65, 2, 64))),
        ("all", dict(shape=(1, 0, 2))),
        ("initial_state", object()),
        ("output_final_state", True),
        ("cu_seqlens", object()),
    ],
)
def test_unsupported_input(supported_inputs, target, change):
    assert P._npu_kernels_support(**supported_inputs)
    if target in ("initial_state", "output_final_state", "cu_seqlens"):
        supported_inputs[target] = change
    else:
        names = (
            ("q", "k", "v")
            if target == "qkv"
            else ("q", "k", "v", "g", "beta") if target == "all" else (target,)
        )
        for name in names:
            attrs = dict(change)
            if target == "all" and name in ("q", "k", "v"):
                attrs["shape"] += (128,)
            vars(supported_inputs[name]).update(attrs)
    assert not P._npu_kernels_support(**supported_inputs)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [7, 16, 17])
def test_npu_normalization_gradients(dtype, rows, record_property):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    pytest.importorskip("fla.modules.l2norm")
    torch.manual_seed(153)
    x = torch.randn((rows, 128), device="npu", dtype=dtype)
    x[0].zero_()
    x.requires_grad_()
    reference = x.detach().float().requires_grad_()
    expected = reference * (reference.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    actual = P.l2norm(x)
    gradient = torch.randn_like(actual)
    dx = torch.autograd.grad(actual, x, gradient)[0]
    expected_dx = torch.autograd.grad(expected, reference, gradient.float())[0]
    record_property("dtype", str(dtype))
    record_property("rows", rows)
    for name, result, ref in (("output", actual, expected), ("dx", dx, expected_dx)):
        # The zero row's 1/sqrt(eps) gradient would dominate the other rows.
        torch.testing.assert_close(result[0].float(), ref[0], rtol=0.006, atol=1e-5)
        error = ((result[1:].float() - ref[1:]).norm() / ref[1:].norm()).item()
        record_property(name + "_relative_l2", error)
        assert torch.isfinite(result).all()
        assert error < 0.006


@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("residual", [False, True])
def test_npu_convolution_gradients(activation, residual, monkeypatch):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    monkeypatch.setattr(torch.npu.conv, "allow_hf32", False)
    torch.manual_seed(153)
    x = torch.randn((1, 17, 8), device="npu", requires_grad=True)
    weight = torch.randn((8, 4), device="npu", requires_grad=True)
    bias = torch.randn((8,), device="npu", requires_grad=True)
    skip = torch.randn_like(x) if residual else None
    actual, state = C.causal_conv1d(x, weight, bias, residual=skip, activation=activation)
    outputs = []
    for i in range(x.shape[1]):
        value = bias.expand(x.shape[0], -1)
        for j in range(weight.shape[1]):
            position = i + j - weight.shape[1] + 1
            if position >= 0:
                value = value + x[:, position] * weight[:, j]
        outputs.append(value)
    expected = torch.stack(outputs, dim=1)
    if activation == "silu":
        expected = torch.nn.functional.silu(expected)
    if skip is not None:
        expected = expected + skip
    assert state is None
    gradient = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, (x, weight, bias), gradient)
    ref_grads = torch.autograd.grad(expected, (x, weight, bias), gradient)
    for result, ref in zip((actual, *grads), (expected, *ref_grads)):
        torch.testing.assert_close(result, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "bias,activation,index_dtype", [(False, "silu", torch.int32), (True, "swish", torch.int64)]
)
def test_npu_packed_convolution_gradients(bias, activation, index_dtype, monkeypatch):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    pytest.importorskip("fla.ops.utils")
    from megatron.plugin.Ascend.ssm import causal_conv1d_kernels as kernels

    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)
    backward = Mock(wraps=kernels.packed_backward)
    monkeypatch.setattr(kernels, "packed_backward", backward)
    torch.manual_seed(153)
    lengths = [1, 2, 63, 64, 65, 3]
    cu = torch.tensor([0, *lengths], dtype=index_dtype).cumsum(0, dtype=index_dtype).npu()
    options = dict(device="npu", dtype=torch.bfloat16)
    x = torch.randn(1, sum(lengths), 216, **options)[..., :128].requires_grad_()
    weight = torch.randn(128, 4, **options).requires_grad_()
    b = torch.randn(128, **options).requires_grad_() if bias else None
    inputs = (x, weight, b) if bias else (x, weight)
    y, state = C.causal_conv1d(x, weight, b, activation=activation, cu_seqlens=cu)
    assert state is None
    dy = torch.randn(1, sum(lengths), 256, **options)[..., ::2]
    dy[:, :3] = 0
    dx, *params = torch.autograd.grad(y, inputs, dy)
    backward.assert_called_once()
    assert torch.count_nonzero(dx[:, :3]).item() == 0

    # Each document has its own zero-padded history, including the last partial tile.
    refs = [t.detach().cpu().float().requires_grad_() for t in inputs]
    outputs = []
    for doc in refs[0].split(lengths, dim=1):
        windows = torch.nn.functional.pad(doc, (0, 0, 3, 0)).unfold(1, 4, 1)
        linear = (windows * refs[1]).sum(-1)
        if bias:
            linear = linear + refs[2]
        outputs.append(torch.nn.functional.silu(linear))
    expected = torch.cat(outputs, dim=1)
    grads = torch.autograd.grad(expected, refs, dy.cpu().float())
    for result, ref in zip((y, dx, *params), (expected, *grads)):
        assert result.dtype == x.dtype and result.shape == ref.shape
        assert (result.detach().cpu().float() - ref).norm() < 0.006 * ref.norm()


def test_npu_packed_convolution_updated_boundaries(monkeypatch):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    pytest.importorskip("fla.ops.utils")
    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)
    cu = torch.tensor([0, 64, 128], device="npu", dtype=torch.int32)
    x = torch.ones(1, 128, 64, device="npu", dtype=torch.bfloat16)
    weight = torch.ones(64, 4, device="npu", dtype=x.dtype)
    with torch.no_grad():
        original, _ = C.causal_conv1d(x, weight, activation="silu", cu_seqlens=cu)
        # The second document now needs a second tile for its last token.
        cu[1] = 63
        updated, _ = C.causal_conv1d(x, weight, activation="silu", cu_seqlens=cu)
        expected = torch.cat([original[:, :63], original[:, 64:], original[:, -1:]], dim=1)
        torch.testing.assert_close(updated, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_packed_convolution_fallback(device, monkeypatch):
    if device == "npu" and (not hasattr(torch, "npu") or not torch.npu.is_available()):
        pytest.skip("Ascend NPU required")
    monkeypatch.setenv("FLA_DISABLE_BACKEND_DISPATCH", "1" if device == "npu" else "0")
    fallback = Mock()
    monkeypatch.setitem(
        sys.modules, "fla.modules.convolution", SimpleNamespace(causal_conv1d=fallback)
    )
    x = torch.randn(1, 5, 64, dtype=torch.bfloat16, device=device)
    weight = torch.randn(64, 4, dtype=x.dtype, device=device)
    cu = torch.tensor([0, 1, 5], dtype=torch.int32, device=device)
    assert C.causal_conv1d(x, weight, activation="silu", cu_seqlens=cu) is fallback.return_value
    assert fallback.call_args.kwargs["cu_seqlens"] is cu


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("length", [65, 128])
@pytest.mark.parametrize("normalize", [False, True])
def test_npu_recurrence_gradients(dtype, length, normalize, record_property, monkeypatch):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    pytest.importorskip("fla_npu")
    forward = Mock(wraps=P.flash_chunk_gated_delta_rule_fwd)
    backward = Mock(wraps=P.flash_chunk_gated_delta_rule_bwd)
    monkeypatch.setattr(P, "flash_chunk_gated_delta_rule_fwd", forward)
    monkeypatch.setattr(P, "flash_chunk_gated_delta_rule_bwd", backward)
    torch.manual_seed(153)
    shape = (1, length, 2, 128)
    q, k, v = [torch.randn(shape, device="npu", dtype=dtype) * 0.1 for _ in range(3)]
    g = -torch.rand(shape[:3], device="npu", dtype=torch.float32) * 0.1
    beta = torch.rand(shape[:3], device="npu", dtype=dtype)
    inputs = [t.detach().requires_grad_() for t in (q, k, v, g, beta)]
    refs = [t.detach().float().requires_grad_() for t in inputs]
    qr, kr, vr, gr, br = refs
    if normalize:
        qr = qr * (qr.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        kr = kr * (kr.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    state = torch.zeros((1, 2, 128, 128), device="npu")
    outputs = []
    for i in range(length):
        state = state * gr[:, i].exp()[..., None, None]
        delta = (vr[:, i] - (state * kr[:, i, :, :, None]).sum(-2)) * br[:, i, :, None]
        state = state + kr[:, i, :, :, None] * delta[..., None, :]
        outputs.append((state * qr[:, i, :, :, None]).sum(-2) * 128**-0.5)
    reference = torch.stack(outputs, dim=1)
    output, final = P.chunk_gated_delta_rule(*inputs, use_qk_l2norm_in_kernel=normalize)
    assert final is None
    gradient = torch.randn_like(output)
    actual_grads = torch.autograd.grad(output, inputs, gradient)
    forward.assert_called_once()
    backward.assert_called_once()
    ref_grads = torch.autograd.grad(reference, refs, gradient.float())
    tolerance = 0.015 if dtype == torch.bfloat16 else 0.004
    record_property("dtype", str(dtype))
    record_property("length", length)
    record_property("normalize", normalize)
    for name, actual, expected in zip(
        ("output", "dq", "dk", "dv", "dg", "dbeta"),
        (output, *actual_grads),
        (reference, *ref_grads),
    ):
        error = (actual.float() - expected).norm() / expected.norm().clamp_min(1e-8)
        record_property(name + "_relative_l2", error.item())
        assert torch.isfinite(actual).all()
        assert error.item() < tolerance, error.item()
