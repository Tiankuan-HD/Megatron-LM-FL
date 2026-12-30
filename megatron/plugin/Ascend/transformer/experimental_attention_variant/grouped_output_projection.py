# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Token-major BF16 grouped output projection for Ascend 910C."""

from functools import cache

import torch

from megatron.plugin.platform import get_platform


@cache
def _transpose_bmm(device):
    """Resolve the optional operator once per device, without retaining any tensors."""
    platform = get_platform()
    name = getattr(platform.get_device_properties(device), "name", None)
    if not isinstance(name, str) or not name.startswith(("Ascend910_93", "Ascend910C")):
        return None
    if not platform.is_bf16_supported():
        return None
    try:
        from torch_npu import npu_transpose_batchmatmul
    except (ImportError, OSError):
        return None
    return npu_transpose_batchmatmul if callable(npu_transpose_batchmatmul) else None


def _eager_npu(x, w):
    if x.device.type != "npu":
        return False
    platform = get_platform()
    if (
        platform.platform_name() != "npu"
        or x.device.index != platform.current_device()
        or platform.is_current_stream_capturing()
        or (torch.is_autocast_enabled("npu") and torch.get_autocast_dtype("npu") != x.dtype)
    ):
        return False
    # A contiguous PyTorch view can still use blocked storage (e.g. FRACTAL_NZ).
    # Plain 4-D activations may keep their NCHW (0) tag when viewed as 3-D ND (2).
    try:
        from torch_npu import get_npu_format
    except (ImportError, OSError):
        return False
    return callable(get_npu_format) and get_npu_format(x) in (0, 2) and get_npu_format(w) == 2


def _plain_bf16(t):
    # is_grads_batched wraps dY without activating the torch.func transform stack.
    return (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.dtype == torch.bfloat16
        and t.layout == torch.strided
        and not t.is_nested
        and not torch._C._functorch.is_legacy_batchedtensor(t)
        and t.is_contiguous()
        and torch.autograd.forward_ad.unpack_dual(t).tangent is None
    )


def _eager_pair(x, w):
    return (
        not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch._C._are_functorch_transforms_active()
        and _plain_bf16(x)
        and _plain_bf16(w)
        and x.device == w.device
    )


def _projection_op(x, w):
    if (
        not _eager_pair(x, w)
        or x.ndim < 3
        or w.ndim != 3
        or x.shape[-2:] != (w.size(0), w.size(2))
        or not x.numel()
        or not w.numel()
    ):
        return None
    # Use the conservative TorchAir K/N alignment and G*K bounds in both directions.
    groups, rank, width = w.shape
    if rank % 128 or width % 128 or groups * max(rank, width) >= 65536:
        return None
    return _transpose_bmm(x.device) if _eager_npu(x, w) else None


def _token_major_bmm(op, x, w):
    # [tokens, groups, K] @ [groups, K, N] -> [tokens, groups, N].
    return op(x, w, perm_x1=[1, 0, 2], perm_y=[1, 0, 2])


class _GroupBmm(torch.autograd.Function):
    """Supply gradients for the forward-only transpose-batchmatmul operator."""

    @staticmethod
    def forward(ctx, x, w, op):
        ctx.save_for_backward(
            x if ctx.needs_input_grad[1] else None, w if ctx.needs_input_grad[0] else None
        )
        ctx.op = op
        return _token_major_bmm(op, x, w.transpose(1, 2))

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[1]:
            # Match einsum's contraction order and let Megatron accumulate the parameter grad.
            dw = torch.bmm(x.permute(1, 2, 0), dy.transpose(0, 1)).transpose(1, 2)
        if ctx.needs_input_grad[0]:
            if not torch.is_grad_enabled() and _eager_pair(dy, w) and _eager_npu(dy, w):
                dx = _token_major_bmm(ctx.op, dy, w)
            else:
                dx = torch.bmm(dy.transpose(0, 1), w).transpose(0, 1)
        return dx, dw, None


def grouped_output_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Use a token-major BMM when eligible, including the no-grad checkpoint forward."""
    op = _projection_op(x, weight)
    if op is None:
        from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
            _grouped_output_projection,
        )

        return _grouped_output_projection.__wrapped__(x, weight)

    tokens = x.view(-1, *x.shape[-2:])
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        out = _GroupBmm.apply(tokens, weight, op)
    else:
        # The first pass of reentrant checkpointing needs no autograd context.
        out = _token_major_bmm(op, tokens, weight.transpose(1, 2))
    return out.view(*x.shape[:-1], weight.size(1))
