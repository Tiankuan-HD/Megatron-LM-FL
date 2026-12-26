"""Ascend layout conversion for DeepSeek V4 interleaved RoPE."""

import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils


def apply_dsv4_rope(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: torch.Tensor | None = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    *,
    inverse: bool = False,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Align DSv4 document positions and frequency pairs for the TE RoPE API."""
    if t.device.type != "npu" or (
        cu_seqlens_q is not None and position_ids is None and cp_size != 1
    ):
        return cp_utils.apply_dsv4_rope.__wrapped__(
            t,
            cos,
            sin,
            nope_dim,
            emb_dim,
            cu_seqlens_q,
            cp_rank,
            cp_size,
            inverse=inverse,
            position_ids=position_ids,
        )

    if t.size(-1) != nope_dim + emb_dim:
        raise ValueError(
            f"Expected head dimension {nope_dim + emb_dim} (nope_dim + emb_dim), got {t.size(-1)}."
        )

    def interleave(table: torch.Tensor) -> torch.Tensor:
        rows = table.size(0)
        pairs = table.reshape(rows, 2, emb_dim // 2).transpose(1, 2)
        return pairs.reshape(1, rows, 1, emb_dim)

    if position_ids is not None:
        # Local CP and compressed rows already have document-relative positions.
        if position_ids.shape != (t.size(0),):
            raise ValueError("Expected one RoPE position per token.")
        positions = position_ids.long()
        cos, sin = cos.index_select(0, positions), sin.index_select(0, positions)
        cu_seqlens_q = None
    elif cu_seqlens_q is None:
        cos, sin = cos[: t.size(0)], sin[: t.size(0)]

    from transformer_engine.pytorch.attention.rope import apply_dsa_rope

    cos, sin = interleave(cos), interleave(-sin if inverse else sin)
    if cu_seqlens_q is not None:
        return apply_dsa_rope(t, cos, sin, cu_seqlens_q)

    x = t.unsqueeze(0) if t.ndim == 3 else t.transpose(0, 1)
    output = apply_dsa_rope(x, cos, sin)
    return output.squeeze(0) if t.ndim == 3 else output.transpose(0, 1)
