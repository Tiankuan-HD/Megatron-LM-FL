# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
"""Ascend implementation of DeepSeek V4's unweighted query normalization."""

import logging
from functools import cache, lru_cache

import torch

from megatron.plugin.platform import get_platform


@cache
def _kernels(device):
    platform = get_platform()
    name = getattr(platform.get_device_properties(device), "name", "")
    if name != "Ascend910_9382":
        return None
    try:
        from .query_norm_kernels import query_rms_backward, query_rms_forward
    except (ImportError, OSError):
        return None
    cores = platform.get_vector_core_count(device)
    return (query_rms_forward, query_rms_backward, cores) if cores > 0 else None


@lru_cache(maxsize=8)
def _rounded_eps(eps):
    # Tensor + scalar casts the scalar to the input dtype before the add.
    return float(torch.tensor(eps, dtype=torch.bfloat16, device="cpu"))


@cache
def _log_dispatch():
    logging.getLogger(__name__).info("Ascend query RMSNorm using Triton BF16, head dim 512")


def _plain_input(t):
    return (
        type(t) is torch.Tensor
        and t.device.type == "npu"
        and t.dtype == torch.bfloat16
        and t.layout == torch.strided
        and not t.is_nested
        and not t.has_names()
        and not t.is_neg()
        and not torch._C._functorch.is_legacy_batchedtensor(t)
        and torch.autograd.forward_ad.unpack_dual(t).tangent is None
    )


def _eligible(q, eps):
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or type(eps) is not float
        or eps not in (1e-6, 1e-5)
        or not _plain_input(q)
        or q.ndim not in (3, 4)
        or q.size(-1) != 512
        or not 0 < q.numel() <= torch.iinfo(torch.int32).max
        or q.numel() % (16 * 512)
        or not q.is_contiguous()
        # Autocast promotes square and rsqrt to FP32 even with BF16 inputs.
        or torch.is_autocast_enabled("npu")
    ):
        return False
    platform = get_platform()
    return (
        platform.platform_name() == "npu"
        and q.device.index == platform.current_device()
        and not platform.is_current_stream_capturing()
        and platform.has_plain_storage(q)
    )


def _forward(q, eps, kernels):
    forward, _, cores = kernels
    tiles = q.numel() // (16 * 512)
    out = torch.empty_like(q)
    inv = q.new_empty((*q.shape[:-1], 1))
    forward[(min(tiles, cores),)](q, out, inv, _rounded_eps(eps), tiles, enable_fp_fusion=False)
    _log_dispatch()
    return out, inv


class _QueryNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, eps, kernels):
        out, inv = _forward(q, eps, kernels)
        ctx.save_for_backward(q, inv)
        ctx.eps = eps
        ctx.kernels = kernels
        return out

    @staticmethod
    def backward(ctx, grad):
        q, inv = ctx.saved_tensors
        if (
            torch.is_grad_enabled()
            or not _plain_input(grad)
            or not _eligible(q, ctx.eps)
            or not get_platform().has_plain_storage(grad)
            or not inv.is_contiguous()
            or not get_platform().has_plain_storage(inv)
        ):
            # Build a differentiable VJP for higher orders and support batched gradients.
            with torch.autocast(device_type=q.device.type, enabled=False):
                if torch.is_grad_enabled():
                    # Rebuild the exact autograd graph, including its BF16 reduction order.
                    # Differentiate through a view so hooks on q still run only once.
                    x = q.view_as(q)
                    y = _original(x, ctx.eps)
                    return torch.autograd.grad(y, x, grad, create_graph=True)[0], None, None
                dm = -0.5 * (grad * q).sum(-1, keepdim=True) * inv.pow(3)
                return grad * inv + (dm / 512) * (2 * q), None, None
        _, backward, cores = ctx.kernels
        tiles = q.numel() // (16 * 512)
        dq = torch.empty_like(q)
        backward[(min(tiles, cores),)](q, grad.contiguous(), inv, dq, tiles, enable_fp_fusion=False)
        return dq, None, None


def _original(q, eps):
    from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
        _q_rms_norm,
    )

    return _q_rms_norm.__wrapped__(q, eps)


def q_rms_norm(q: torch.Tensor, eps: float) -> torch.Tensor:
    """Normalize the full query head before the positional rotation."""
    kernels = _kernels(q.device.index) if _eligible(q, eps) else None
    if kernels is None:
        return _original(q, eps)
    if torch.is_grad_enabled() and q.requires_grad:
        return _QueryNorm.apply(q, eps, kernels)
    return _forward(q, eps, kernels)[0]
