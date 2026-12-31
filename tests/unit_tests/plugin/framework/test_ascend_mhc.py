# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Check outside-root RMS, stream order, replay and gradients through the mHC override."""

import math
from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.hyper_connection import HyperConnectionModule
from megatron.plugin.Ascend.fusions import mhc
from megatron.plugin.platform import get_platform


def _module(width, device):
    def parameter(t):
        return torch.nn.Parameter(t.to(device))

    return SimpleNamespace(
        config=SimpleNamespace(use_fused_mhc=True, mhc_fused_backend="native"),
        n=4,
        hidden_size=width,
        sinkhorn_iterations=20,
        norm_eps=1e-6,
        compute_h_eps=1e-6,
        sinkhorn_eps=1e-6,
        mapping_proj=SimpleNamespace(
            weight=parameter(torch.randn(24, 4 * width) / math.sqrt(4 * width))
        ),
        alpha_pre=parameter(torch.tensor([0.3])),
        alpha_post=parameter(torch.tensor([0.2])),
        alpha_res=parameter(torch.tensor([0.1])),
        bias=parameter(torch.randn(24) * 0.1),
    )


def _reference(module, x):
    t = x.float()
    rms = t.norm(dim=-1, keepdim=True) / math.sqrt(x.size(-1))
    scales = torch.cat(
        (module.alpha_pre.expand(4), module.alpha_post.expand(4), module.alpha_res.expand(16))
    )
    h = (t @ module.mapping_proj.weight.T) * scales / (rms + module.norm_eps) + module.bias
    pre = (h[..., :4].sigmoid() + module.compute_h_eps).to(x.dtype)
    post = (h[..., 4:8].sigmoid() * 2).to(x.dtype)
    res = h[..., 8:].reshape(*x.shape[:2], 4, 4).softmax(-1) + module.sinkhorn_eps
    for i in range(module.sinkhorn_iterations):
        if i:
            res = res / (res.sum(-1, keepdim=True) + module.sinkhorn_eps)
        res = res / (res.sum(-2, keepdim=True) + module.sinkhorn_eps)
    aggregate = (x.unflatten(-1, (4, -1)) * pre.unsqueeze(-1)).sum(2)
    return aggregate, res.to(x.dtype), post, x


@pytest.mark.parametrize("change", ["disabled", "width", "iterations", "backend"])
def test_ineligible_mhc_uses_original_once(change, monkeypatch):
    module = _module(128, "cpu")
    monkeypatch.setenv("MG_ASCEND_MHC", "0" if change == "disabled" else "1")
    if change == "width":
        module.hidden_size = 60
    if change == "iterations":
        module.sinkhorn_iterations = 1
    if change == "backend":
        module.config.mhc_fused_backend = "triton"
    dummy = SimpleNamespace(
        device=SimpleNamespace(type="npu"),
        dtype=torch.float16,
        layout=torch.strided,
        ndim=3,
        numel=lambda: 512,
        size=lambda _: 512,
    )
    calls = []
    monkeypatch.setattr(
        HyperConnectionModule._forward_normal, "__wrapped__", lambda *args: calls.append(args)
    )
    monkeypatch.setattr(
        mhc, "_get_cann_pre_sinkhorn", lambda: pytest.fail("unexpected CANN import")
    )
    mhc.mhc_pre_sinkhorn_forward(module, dummy)
    assert calls == [(module, dummy)]


@pytest.mark.skipif(get_platform().platform_name() != "npu", reason="Ascend mHC")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "width,force_cann", [(4096, False), (4096, True), (512, False), (512, True)]
)
def test_pre_sinkhorn_outside_root(dtype, width, force_cann, monkeypatch):
    monkeypatch.setenv("MG_ASCEND_MHC", "1")
    torch.manual_seed(623)
    device = get_platform().device(get_platform().current_device())
    module = _module(width, device)
    scales = torch.tensor([0.0, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-3, 1.0], device=device)
    x = (torch.randn(23, 6, 4 * width, device=device) * scales[:, None]).to(dtype).transpose(0, 1)
    x.requires_grad_()
    params = (
        x,
        module.mapping_proj.weight,
        module.alpha_pre,
        module.alpha_post,
        module.alpha_res,
        module.bias,
    )
    if force_cann:
        monkeypatch.setattr(mhc, "_get_triton_pre_sinkhorn", lambda _: None)
    expected = _reference(module, x)
    calls = []
    monkeypatch.setattr(mhc, "_log_pre_sinkhorn", calls.append)
    with torch.no_grad():
        first = HyperConnectionModule._forward_normal(module, x)
    actual = HyperConnectionModule._forward_normal(module, x)
    if not calls:
        pytest.skip("No supported mHC implementation on this device")
    assert len(calls) == 2 and calls[0] == calls[1]
    assert ("Triton" in calls[0]) == (
        width in (512, 4096)
        and not force_cann
        and not get_platform().is_matmul_hf32_enabled()
        and mhc._get_triton_pre_sinkhorn(device) is not None
    )
    assert actual[-1].data_ptr() == x.data_ptr()
    for index, (z, y, ref) in enumerate(zip(first, actual, expected)):
        assert z.shape == y.shape == ref.shape and z.dtype == y.dtype == ref.dtype
        torch.testing.assert_close(z, y, atol=0, rtol=0)
        # Bound every scale separately. Large ordinary rows must not hide an error near eps.
        for a, b in zip(y.float(), ref.float()):
            # CANN mixes the four products in FP32. Core rounds each product to
            # FP16 first. Four half-ULPs at the FP16 subnormal floor are 2**-23.
            if (
                index == 0
                and dtype == torch.float16
                and "cann" in calls[0]
                and b.abs().max() < 2**-14
            ):
                assert (a - b).abs().max() <= 2**-23
            else:
                rel = (a - b).norm() / b.norm().clamp_min(1e-12)
                assert rel < (0.008 if dtype == torch.bfloat16 else 0.003)
    grads = tuple(torch.randn_like(v) * 0.01 for v in actual)
    ga = torch.autograd.grad(actual, params, grads)
    ge = torch.autograd.grad(expected, params, grads)
    for a, b in zip(ga, ge):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(
            a.float(), b.float(), rtol=0.04, atol=0.01 if a.numel() < 100 else 0.6
        )
        rel = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-5)
        assert rel < (0.04 if dtype == torch.bfloat16 else 0.01)


@pytest.mark.skipif(get_platform().platform_name() != "npu", reason="Ascend mHC")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["cann", "Triton"])
@pytest.mark.parametrize(
    "value,output,upstream",
    [
        (2**-11, 2, 4096),  # Sum of 4 x 128 correction gradients overflows FP16.
        (2**-16, 2, 16384),  # A single correction gradient overflows FP16.
        (2**-18, 2, 4096),  # The two RMS branches overflow before cancellation.
        (1.0, 2, 4096),  # Projection and RMS almost cancel for a constant input.
        (0.0, 0, 2**-18),  # A small aggregate gradient must survive on zero rows.
    ],
)
def test_mhc_compensation_gradients(dtype, backend, value, output, upstream, monkeypatch):
    """Compare finite input and parameter gradients for the same FP16 and BF16 rows."""
    monkeypatch.setenv("MG_ASCEND_MHC", "1")
    device = get_platform().device(get_platform().current_device())
    if backend == "cann":
        monkeypatch.setattr(mhc, "_get_triton_pre_sinkhorn", lambda _: None)
        if mhc._get_cann_pre_sinkhorn() is None:
            pytest.skip("CANN mHC operator is unavailable")
    elif get_platform().is_matmul_hf32_enabled() or mhc._get_triton_pre_sinkhorn(device) is None:
        pytest.skip("Ascend Triton mHC is unavailable")
    calls = []
    monkeypatch.setattr(mhc, "_log_pre_sinkhorn", calls.append)
    width = 512
    module = _module(width, device)
    weight = module.mapping_proj.weight
    with torch.no_grad():
        weight.zero_()
        weight[4].fill_(1 / (4 * width))
        module.alpha_post.fill_(1.0)
        module.bias.zero_()

    x = torch.full((1, 1, 4 * width), value, dtype=dtype, device=device, requires_grad=True)
    params = (x, weight, module.alpha_pre, module.alpha_post, module.alpha_res, module.bias)
    expected = _reference(module, x)
    actual = HyperConnectionModule._forward_normal(module, x)
    assert len(calls) == 1 and backend in calls[0]
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0.01, atol=0)

    grad = torch.zeros_like(actual[output])
    grad[..., 0] = upstream
    ga = torch.autograd.grad(actual[output], params, grad)
    ge = torch.autograd.grad(expected[output], params, grad)
    assert ge[0][0, 0, 0] != 0
    for a, b in zip(ga, ge):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, rtol=0.01, atol=0)
