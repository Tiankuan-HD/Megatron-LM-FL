# Copyright 2026 FlagOS Contributors
"""Ascend mixing fast paths for Megatron hyper-connections."""

import logging
import math
import os
from functools import cache
from typing import TYPE_CHECKING, Optional

import torch
from torch import Tensor

from megatron.plugin.platform import get_platform

if TYPE_CHECKING:
    from megatron.core.fusions.fused_mhc_kernels import MHCBackend
    from megatron.core.transformer.hyper_connection import HyperConnectionModule

logger = logging.getLogger(__name__)


@cache
def _get_cann_pre_sinkhorn():
    try:
        from cann_ops_transformer.ops.mhc.mhc_pre_sinkhorn import mhc_pre_sinkhorn
    except (ImportError, OSError):
        logger.warning(
            "mHC pre + Sinkhorn: CANN operator unavailable, using Megatron", exc_info=True
        )
        return None
    return mhc_pre_sinkhorn


@cache
def _log_pre_sinkhorn(backend):
    logger.info("mHC pre + Sinkhorn backend: %s", backend)


@cache
def _get_triton_pre_sinkhorn(device):
    name = getattr(get_platform().get_device_properties(device), "name", "")
    if not isinstance(name, str) or not name.startswith(("Ascend910_93", "Ascend910C")):
        return None
    try:
        from .mhc_kernels import pre_sinkhorn
    except (ImportError, OSError):
        return None
    return pre_sinkhorn


def _supports_cann_mhc_shape(num_streams: int, hidden_size: int) -> bool:
    # Ascend 910C pre + Sinkhorn backward and post share these shape constraints.
    return num_streams == 4 and 0 < hidden_size < 100_000 and hidden_size % 128 == 0


def _can_use_pre_sinkhorn(module: "HyperConnectionModule", hidden_states: Tensor) -> bool:
    if (
        not module.config.use_fused_mhc
        or module.config.mhc_fused_backend != "native"
        or os.environ.get("MG_ASCEND_MHC", "0") != "1"
        or hidden_states.device.type != "npu"
        or hidden_states.dtype not in (torch.bfloat16, torch.float16)
        or hidden_states.layout != torch.strided
        or hidden_states.ndim != 3
        or hidden_states.numel() == 0
        or not _supports_cann_mhc_shape(module.n, module.hidden_size)
        or hidden_states.size(-1) != module.n * module.hidden_size
        # The 910C combined op requires 20 iterations and uses one epsilon for both steps.
        or module.sinkhorn_iterations != 20
        or module.sinkhorn_eps != module.compute_h_eps
        or module.norm_eps <= 0
        or module.mapping_proj.weight.shape != (24, 4 * module.hidden_size)
        or module.bias.shape != (24,)
        or any(p.shape != (1,) for p in (module.alpha_pre, module.alpha_post, module.alpha_res))
    ):
        return False

    parameters = (
        module.mapping_proj.weight,
        module.alpha_pre,
        module.alpha_post,
        module.alpha_res,
        module.bias,
    )
    return all(p.device == hidden_states.device and p.dtype == torch.float32 for p in parameters)


def _cann_with_rms_correction(op, x, weight, alpha, bias, norm_eps, eps):
    """Supply the missing 2*r*eps term to CANN without changing the projection."""
    rows, streams, width = x.shape
    # CANN computes sqrt(mean(x**2) + norm_eps). A zero-weight extension of each
    # stream contributes exactly 2*r*eps before the new width is accounted for.
    # Scale the numerator and the epsilon floor by the same width ratio.
    pad = 128
    ratio = width / (width + pad)
    rms = torch.linalg.vector_norm(x.flatten(1), dim=-1, dtype=torch.float32) / math.sqrt(
        streams * width
    )
    correction = rms.sqrt() * math.sqrt(2 * norm_eps * width / pad)
    extra = correction.to(x.dtype).view(rows, 1, 1).expand(-1, streams, pad)
    padded = torch.cat((x, extra), dim=-1)
    projection = torch.nn.functional.pad(weight.reshape(-1, streams, width), (0, pad)).flatten(1)
    aggregated, post, res = op(
        padded.unsqueeze(0),
        projection,
        alpha * math.sqrt(ratio),
        bias,
        streams,
        20,
        hc_eps=eps,
        norm_eps=norm_eps**2 * ratio,
    )
    return aggregated[..., :width].contiguous(), post, res


class _CannPreSinkhorn(torch.autograd.Function):
    """Run the fused forward and differentiate Megatron's unpadded RMS expression."""

    @staticmethod
    def forward(ctx, op, x, weight, alpha, bias, norm_eps, eps):
        ctx.save_for_backward(x, weight, alpha, bias)
        ctx.norm_eps = norm_eps
        ctx.eps = eps
        ctx.set_materialize_grads(False)
        # CANN selects its training path from requires_grad, even inside no_grad.
        return _cann_with_rms_correction(
            op, x.detach(), weight.detach(), alpha.detach(), bias.detach(), norm_eps, eps
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_aggregate, grad_post, grad_res):
        # CANN rounds dX to the activation dtype before reducing the repeated
        # correction channels. Even a single channel can overflow before the
        # projection and RMS terms cancel. Keep both terms in FP32 instead.
        from megatron.core.fusions.fused_mhc_kernels import (
            fused_h_aggregate,
            fused_proj_rms_compute_h,
            fused_sinkhorn,
        )

        x, weight, alpha, bias = (t.detach().requires_grad_() for t in ctx.saved_tensors)
        rows, streams, _ = x.shape
        with torch.enable_grad(), torch.autocast(device_type=x.device.type, enabled=False):
            pre, post, logits, _ = fused_proj_rms_compute_h(
                x.flatten(1),
                weight,
                *alpha.split(1),
                bias,
                streams,
                ctx.norm_eps,
                ctx.eps,
                backend="native",
            )
            outputs, upstream = [], []
            if grad_aggregate is not None:
                aggregate = fused_h_aggregate(
                    x.unsqueeze(0), pre.to(x.dtype).unsqueeze(0), backend="native"
                )
                outputs.append(aggregate)
                upstream.append(grad_aggregate)
            if grad_post is not None:
                outputs.append(post)
                upstream.append(grad_post.reshape_as(post))
            if grad_res is not None:
                res = fused_sinkhorn(
                    logits.reshape(rows, streams, streams), 20, ctx.eps, backend="native"
                )
                outputs.append(res)
                upstream.append(grad_res.reshape_as(res))
            grads = torch.autograd.grad(outputs, (x, weight, alpha, bias), upstream)
        return None, *grads, None, None


def mhc_pre_sinkhorn_forward(
    module: "HyperConnectionModule", hidden_states: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Apply outside-root RMS normalization and 20 Sinkhorn iterations on Ascend."""
    if _can_use_pre_sinkhorn(module, hidden_states):
        s, b, _ = hidden_states.shape
        n, c = module.n, module.hidden_size
        platform = get_platform()
        kernel = None
        if (
            c in (512, 4096)
            and hidden_states.numel() <= torch.iinfo(torch.int32).max
            and platform.current_device() == hidden_states.device.index
            and not torch.compiler.is_compiling()
            and not platform.is_current_stream_capturing()
            and not platform.is_matmul_hf32_enabled()
        ):
            kernel = _get_triton_pre_sinkhorn(hidden_states.device)
        cann = _get_cann_pre_sinkhorn() if kernel is None and c + 128 < 100_000 else None
        if kernel is not None or cann is not None:
            x = hidden_states.reshape(s * b, n, c).contiguous()
            weight = module.mapping_proj.weight
            alpha = torch.cat((module.alpha_pre, module.alpha_post, module.alpha_res))
            bias = module.bias
            if kernel is not None:
                h_in, h_post, h_res = kernel(
                    x, weight, alpha, bias, module.norm_eps, module.compute_h_eps
                )
                _log_pre_sinkhorn("Ascend Triton 4-stream RMS + Sinkhorn")
            else:
                h_in, h_post, h_res = _CannPreSinkhorn.apply(
                    cann, x, weight, alpha, bias, module.norm_eps, module.compute_h_eps
                )
                _log_pre_sinkhorn("cann_ops_transformer.mhc_pre_sinkhorn with RMS correction")
            return (
                h_in.view(s, b, c),
                h_res.view(s, b, n, n).to(hidden_states.dtype),
                h_post.view(s, b, n).to(hidden_states.dtype),
                hidden_states.view_as(hidden_states),
            )

    from megatron.core.transformer.hyper_connection import HyperConnectionModule

    return HyperConnectionModule._forward_normal.__wrapped__(module, hidden_states)


@cache
def _get_cann_post():
    try:
        from torch_npu import npu_mhc_post
    except ImportError:
        logger.warning("mHC post: torch_npu.npu_mhc_post unavailable, using Megatron")
        return None
    return npu_mhc_post


@cache
def _log_cann_post():
    logger.info("mHC post backend: torch_npu.npu_mhc_post")


def _can_use_cann_post(
    h_res: Tensor, residual: Tensor, h_post: Tensor, x: Tensor, bias: Optional[Tensor]
) -> bool:
    if (
        os.environ.get("MG_ASCEND_MHC", "0") != "1"
        or residual.device.type != "npu"
        or residual.dtype not in (torch.bfloat16, torch.float16)
        or residual.ndim != 4
        or residual.numel() == 0
    ):
        return False

    s, b, n, c = residual.shape
    if not _supports_cann_mhc_shape(n, c):
        return False

    inputs = (h_res, residual, h_post, x) if bias is None else (h_res, residual, h_post, x, bias)
    return (
        all(t.device == residual.device and t.layout == torch.strided for t in inputs)
        and x.dtype == residual.dtype
        and h_res.dtype in (residual.dtype, torch.float32)
        and h_post.dtype in (residual.dtype, torch.float32)
        and h_res.shape == (s, b, n, n)
        and h_post.shape == (s, b, n)
        and x.shape == (s, b, c)
        and (bias is None or (bias.dtype == x.dtype and bias.numel() == c))
    )


def fused_h_post_bda(
    h_res: Tensor,
    original_residual: Tensor,
    h_post: Tensor,
    x: Tensor,
    bias: Optional[Tensor],
    *,
    backend: "MHCBackend" = "auto",
) -> Tensor:
    """Run CANN post mixing for supported BF16 or FP16 inputs using the fused native backend."""
    if backend == "native" and _can_use_cann_post(h_res, original_residual, h_post, x, bias):
        op = _get_cann_post()
        if op is not None:
            s, b, n, c = original_residual.shape
            if bias is not None:
                x = x + bias.reshape(c)

            # Post mixes streams within each token, so S and B can share one axis.
            output = op(
                original_residual.reshape(s * b, n, c).contiguous(),
                h_res.reshape(s * b, n, n).float().contiguous(),
                x.reshape(s * b, c).contiguous(),
                h_post.reshape(s * b, n).float().contiguous(),
            )
            _log_cann_post()
            return output.view(s, b, n, c)

    from megatron.core.fusions.fused_mhc_kernels import fused_h_post_bda

    return fused_h_post_bda.__wrapped__(h_res, original_residual, h_post, x, bias, backend=backend)
