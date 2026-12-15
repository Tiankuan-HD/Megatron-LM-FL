"""Compatibility checks for optional packed GDN kernels on Ascend."""

import os
from functools import lru_cache
from importlib import metadata

import torch


@lru_cache(maxsize=1)
def supports_fla() -> bool:
    """Keep FLA's default route if the tested Triton-Ascend API is unavailable."""
    if os.environ.get("FLA_DISABLE_BACKEND_DISPATCH") == "1":
        return False
    # The packed kernels share the tiling and launch helpers from fla-core.
    # Validate its API version before importing backend-specific modules.
    try:
        if metadata.version("fla-core").split("+", 1)[0] != "0.5.2":
            return False
        import triton.language as tl
        from fla.utils import IS_NPU
    except (metadata.PackageNotFoundError, ImportError):
        return False
    return IS_NPU and hasattr(tl, "extract_slice")


def supports_packed_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> bool:
    """Check the packed training layout without synchronizing device tensors."""
    return (
        q.device.type == "npu"
        and q.ndim == 4
        and q.shape == k.shape == v.shape
        and q.shape[0] == 1
        and 0 < q.shape[1] <= 65536
        and q.shape[2:] == (12, 128)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and g.shape == beta.shape == q.shape[:3]
        and g.dtype == torch.float32
        and beta.dtype in (torch.float32, torch.bfloat16)
        and cu_seqlens.ndim == 1
        and cu_seqlens.numel() >= 2
        and cu_seqlens.dtype in (torch.int32, torch.int64)
        and all(t.device == q.device for t in (k, v, g, beta, cu_seqlens))
        and supports_fla()
    )
