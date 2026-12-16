"""Packed GDN shape checks and Ascend parity against the installed FLA implementation."""

from types import SimpleNamespace

import pytest
import torch

from megatron.plugin.Ascend.ssm import chunk_gated_delta_rule as gdn
from megatron.plugin.Ascend.ssm import packed_compat as compat


@pytest.mark.parametrize(
    "name, field, value",
    [
        ("q", "shape", (2, 128, 12, 128)),
        ("k", "dtype", torch.float16),
        ("v", "shape", (1, 128, 4, 128)),
        ("g", "dtype", torch.bfloat16),
        ("beta", "shape", (1, 128, 4)),
        ("cu_seqlens", "dtype", torch.float32),
        ("cu_seqlens", "device", torch.device("cpu")),
    ],
)
def test_packed_guard(monkeypatch, name, field, value):
    device = SimpleNamespace(type="npu")

    def tensor(shape, dtype):
        return SimpleNamespace(shape=shape, dtype=dtype, device=device, ndim=len(shape))

    tensors = {k: tensor((1, 128, 12, 128), torch.bfloat16) for k in ("q", "k", "v")}
    tensors["g"] = tensor((1, 128, 12), torch.float32)
    tensors["beta"] = tensor((1, 128, 12), torch.bfloat16)
    tensors["cu_seqlens"] = tensor((3,), torch.int32)
    tensors["cu_seqlens"].numel = lambda: 3
    monkeypatch.setattr(compat, "supports_fla", lambda: True)
    assert compat.supports_packed_gdn(**tensors)
    setattr(tensors[name], field, value)
    assert not compat.supports_packed_gdn(**tensors)


def test_version_guard(monkeypatch):
    monkeypatch.delenv("FLA_DISABLE_BACKEND_DISPATCH", raising=False)
    monkeypatch.setattr(compat.metadata, "version", lambda _: "0.4.0")
    assert not compat.supports_fla.__wrapped__()


@pytest.fixture
def npu():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("Ascend NPU required")
    if not compat.supports_fla():
        pytest.skip("Requires a compatible FLA Triton-Ascend backend")
    torch.manual_seed(179)
    return torch.device("npu")


@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16])
def test_packed_recurrence_matches_fla(npu, beta_dtype):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    lengths = [1, 31, 32, 33, 63, 64, 65, 129]
    cu = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32).to(npu)
    shape = (1, sum(lengths), 12, 128)
    q, k, v, do = [torch.randn(shape, dtype=torch.bfloat16, device=npu) * 0.08 for _ in range(4)]
    g = -torch.rand(shape[:-1], device=npu) * 0.1
    beta = torch.rand_like(g).to(beta_dtype)
    inputs = tuple(t.requires_grad_() for t in (q, k, v, g, beta))
    layer = SimpleNamespace(
        config=SimpleNamespace(deterministic_mode=False), gated_delta_rule=chunk_gated_delta_rule
    )
    kwargs = dict(g=g, beta=beta, cu_seqlens=cu, output_final_state=False)
    actual, final = gdn.gated_delta_rule(layer, q, k, v, **kwargs)
    assert final is None
    assert type(actual.grad_fn).__name__ == "_PackedGatedDeltaRuleBackward"
    expected, _ = chunk_gated_delta_rule(q, k, v, **kwargs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for out, ref in zip(
        torch.autograd.grad(actual, inputs, do),
        torch.autograd.grad(expected, inputs, do),
        strict=True,
    ):
        torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_packed_recurrence_rebuilds_chunk_map(npu):
    """Moving a boundary can change the chunk count without changing the token count."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    shape = (1, 128, 12, 128)
    q, k, v = [torch.randn(shape, device=npu, dtype=torch.bfloat16) * 0.08 for _ in range(3)]
    g = -torch.rand(shape[:-1], device=npu) * 0.1
    beta = torch.rand_like(g)
    cu = torch.tensor([0, 64, 128], device=npu, dtype=torch.int32)
    with torch.no_grad():
        gdn.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu)
        cu[1] = 1
        actual, _ = gdn.chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu)
        expected, _ = chunk_gated_delta_rule(q, k, v, g, beta, cu_seqlens=cu.clone())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
