# Copyright 2026 FlagOS Contributors
"""Ascend mixing fast paths for Megatron hyper-connections."""

import logging
import os
from functools import cache
from typing import TYPE_CHECKING, Optional

import torch
from torch import Tensor

if TYPE_CHECKING:
    from megatron.core.fusions.fused_mhc_kernels import MHCBackend
    from megatron.core.transformer.hyper_connection import HyperConnectionModule

logger = logging.getLogger(__name__)


@cache
def _get_cann_pre_sinkhorn():
    try:
        from cann_ops_transformer.ops.mhc.mhc_pre_sinkhorn import mhc_pre_sinkhorn
    except (ImportError, OSError):
        logger.warning("mHC pre + Sinkhorn: CANN operator unavailable, using Megatron", exc_info=True)
        return None
    return mhc_pre_sinkhorn


@cache
def _log_cann_pre_sinkhorn():
    logger.info("mHC pre + Sinkhorn backend: cann_ops_transformer.mhc_pre_sinkhorn")


def _supports_cann_mhc_shape(num_streams: int, hidden_size: int) -> bool:
    # Ascend 910C pre + Sinkhorn backward and post share these shape constraints.
    return num_streams == 4 and 0 < hidden_size < 100_000 and hidden_size % 128 == 0


def _can_use_cann_pre_sinkhorn(module: "HyperConnectionModule", hidden_states: Tensor) -> bool:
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


def mhc_pre_sinkhorn_forward(
    module: "HyperConnectionModule", hidden_states: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Run the CANN combined pre and Sinkhorn op for the fused native backend."""
    if _can_use_cann_pre_sinkhorn(module, hidden_states):
        op = _get_cann_pre_sinkhorn()
        if op is not None:
            s, b, _ = hidden_states.shape
            n, c = module.n, module.hidden_size
            alpha = torch.cat((module.alpha_pre, module.alpha_post, module.alpha_res))
            # Ascend 910C requires [B, S, N, C]. Mixing is independent for each token.
            # CANN adds epsilon inside the square root. Square it to align the denominator floor.
            h_in, h_post, h_res = op(
                hidden_states.reshape(1, s * b, n, c).contiguous(),
                module.mapping_proj.weight,
                alpha,
                module.bias,
                n,
                module.sinkhorn_iterations,
                hc_eps=module.compute_h_eps,
                norm_eps=module.norm_eps**2,
            )
            _log_cann_pre_sinkhorn()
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
