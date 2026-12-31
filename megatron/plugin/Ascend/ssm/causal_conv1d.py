# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

import os

import torch
import torch.nn.functional as F

from megatron.plugin.platform import get_platform


def _reference(x, weight, bias, activation):
    output = F.conv1d(x.transpose(1, 2).contiguous(), weight.unsqueeze(1), bias,
                      padding=weight.shape[-1] - 1, groups=x.shape[-1])
    output = output[..., :x.shape[1]]
    if activation:
        output = F.silu(output)
    return output.transpose(1, 2)


class _CausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, silu):
        from .causal_conv1d_kernels import forward

        output, linear = forward(x, weight, bias, silu, save_linear=silu)
        ctx.save_for_backward(x, weight, bias, linear)
        ctx.silu = silu
        return output

    @staticmethod
    def backward(ctx, grad):
        x, weight, bias, linear = ctx.saved_tensors
        if torch.is_grad_enabled():
            inputs = [v for v in (x, weight, bias) if v is not None and v.requires_grad]
            output = _reference(x, weight, bias, ctx.silu)
            grads = iter(torch.autograd.grad(output, inputs, grad, create_graph=True))
            return tuple(next(grads) if v is not None and v.requires_grad else None
                         for v in (x, weight, bias)) + (None,)
        from .causal_conv1d_kernels import backward, silu_backward

        dconv = silu_backward(linear, grad) if ctx.silu else grad.contiguous()
        dx, dw, db = backward(x, weight, dconv, *ctx.needs_input_grad[:3])
        return dx, dw, db, None


def _supports_packed(x, weight, bias, cu_seqlens):
    """Check the packed layout after GatedDeltaNet has validated the document boundaries."""
    if not isinstance(cu_seqlens, torch.Tensor) or x.device.type != "npu":
        return False
    if x.ndim != 3 or x.shape[0] != 1 or not x.numel() or x.stride(-1) != 1:
        return False
    channels = x.shape[-1]
    if channels % 64 or x.stride(1) < channels or weight.shape != (channels, 4):
        return False
    if bias is not None and (bias.shape != (channels,) or not bias.is_contiguous()):
        return False
    for tensor in (x, weight, bias):
        if tensor is not None and (tensor.device != x.device or tensor.dtype != torch.bfloat16):
            return False
    if cu_seqlens.device != x.device or cu_seqlens.dtype not in (torch.int32, torch.int64):
        return False
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2 or not cu_seqlens.is_contiguous():
        return False
    if os.getenv("FLA_DISABLE_BACKEND_DISPATCH") == "1":
        return False
    from fla.ops import utils

    return hasattr(utils, "prepare_chunk_indices")


class _PackedConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, cu_seqlens):
        from fla.ops.utils import prepare_chunk_indices

        from .causal_conv1d_kernels import PACKED_BT, packed_silu

        with get_platform().device_context(x.device):
            # FLA caches by object identity. A fresh view invalidates stale tiles after
            # in-place edits without copying the boundaries or synchronizing the host.
            boundaries = cu_seqlens
            if cu_seqlens.is_inference() or cu_seqlens._version:
                boundaries = cu_seqlens.view_as(cu_seqlens)
            indices = prepare_chunk_indices(boundaries, PACKED_BT)
            ctx.save_for_backward(x, weight, bias, cu_seqlens, indices)
            return packed_silu(x, weight, bias, cu_seqlens, indices)

    @staticmethod
    def backward(ctx, grad):
        from .causal_conv1d_kernels import packed_backward, packed_silu

        x, weight, bias, cu_seqlens, indices = ctx.saved_tensors
        with get_platform().device_context(x.device):
            dconv = packed_silu(x, weight, bias, cu_seqlens, indices, grad.contiguous())
            dx, dw, db = packed_backward(
                x, weight, dconv, cu_seqlens, indices, *ctx.needs_input_grad[:3]
            )
        return dx, dw, db, None


def causal_conv1d(x, weight=None, bias=None, residual=None, initial_state=None,
                  output_final_state=False, activation=None, backend="triton",
                  cu_seqlens=None, **kwargs):
    supported = (
        backend == "triton"
        and not kwargs
        and weight is not None
        and initial_state is None
        and not output_final_state
        and activation in (None, "silu", "swish")
    )
    if supported and cu_seqlens is not None:
        supported = (
            residual is None
            and activation is not None
            and _supports_packed(x, weight, bias, cu_seqlens)
        )
    if not supported:
        from fla.modules.convolution import causal_conv1d as original

        return original(x=x, weight=weight, bias=bias, residual=residual,
                        initial_state=initial_state, output_final_state=output_final_state,
                        activation=activation, backend=backend, cu_seqlens=cu_seqlens, **kwargs)
    if cu_seqlens is not None:
        return _PackedConv1d.apply(x, weight.t().contiguous(), bias, cu_seqlens), None
    silu = activation in ("silu", "swish")
    if torch.is_autocast_enabled(x.device.type) and x.dtype != torch.float64:
        dtype = torch.get_autocast_dtype(x.device.type)
        x, weight, bias = (v.to(dtype) if v is not None else None for v in (x, weight, bias))
    if x.stride(-1) != 1:
        x = x.contiguous()
    if x.dtype == torch.float64 or not x.numel():
        output = _reference(x, weight, bias, silu)
    elif torch.is_grad_enabled() and any(v is not None and v.requires_grad for v in (x, weight, bias)):
        output = _CausalConv1d.apply(x, weight, bias, silu)
    else:
        from .causal_conv1d_kernels import forward

        output = forward(x, weight, bias, silu)[0]
    if residual is not None:
        output = output + residual
    return output, None


def gated_delta_net_conv1d(self, **kwargs):
    return causal_conv1d(**kwargs)
