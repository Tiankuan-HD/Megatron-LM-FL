"""Ascend override for DeepSeek V4 interleaved RoPE."""

import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils


def apply_dsv4_rope(
    operation,
    t,
    cos,
    sin,
    nope_dim,
    emb_dim,
    cu_seqlens_q=None,
    cp_rank=0,
    cp_size=1,
    rotary_interleaved=False,
    inverse=False,
    remove_interleaving=False,
    position_ids=None,
):
    """Rotate the DSv4 activation in private storage, including retained attention outputs."""
    if (
        t.device.type != "npu"
        or rotary_interleaved
        or not remove_interleaving
        or (cu_seqlens_q is not None and position_ids is None and cp_size != 1)
    ):
        return operation(
            t,
            cos,
            sin,
            nope_dim,
            emb_dim,
            cu_seqlens_q,
            cp_rank,
            cp_size,
            rotary_interleaved,
            inverse,
            remove_interleaving,
            position_ids,
        )

    if cu_seqlens_q is not None and position_ids is None:
        position_ids = cp_utils._thd_cp_position_ids(cu_seqlens_q, 0, t.size(0))
    if position_ids is None:
        cos, sin = cos[: t.size(0)], sin[: t.size(0)]
    else:
        positions = position_ids.long()
        cos, sin = cos.index_select(0, positions), sin.index_select(0, positions)
    content, rotary = t.split((nope_dim, emb_dim), dim=-1)
    from transformer_engine.plugin.core.manager import get_default_manager

    rotated = get_default_manager().call("mla_interleaved_rope", rotary, cos, sin, inverse=inverse)
    return torch.cat((content, rotated), dim=-1)
