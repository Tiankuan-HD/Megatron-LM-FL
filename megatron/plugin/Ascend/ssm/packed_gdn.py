# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Adapted from flash-linear-attention. See THIRD_PARTY_LICENSES.txt for the MIT license.

"""Packed BF16 Gated DeltaNet for the Ascend override."""

import torch
from fla.ops.common.chunk_o import chunk_fwd_o
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd, recompute_w_u_fwd
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices
from fla.ops.utils.constant import RCP_LN2
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

from megatron.plugin.Ascend.tensor_parallel.recompute import active_replay

from .packed_dqkwg import chunk_bwd_dqkwg_npu
from .packed_dv import packed_dv
from .packed_h import packed_state_backward, packed_state_forward
from .packed_intra import packed_inverse

_CHUNK_SIZE = 64


class _PackedGatedDeltaRule(torch.autograd.Function):
    """Keep WY factors and chunk states local to this autograd invocation."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, beta, scale, cu_seqlens):
        # FLA caches chunk maps by tensor identity. Avoid a stale map if a caller
        # updates the boundaries in place between two packed batches.
        if cu_seqlens.is_inference() or cu_seqlens._version:
            cu_seqlens = cu_seqlens.view_as(cu_seqlens)
        indices = prepare_chunk_indices(cu_seqlens, _CHUNK_SIZE)
        packed = dict(cu_seqlens=cu_seqlens, chunk_indices=indices)
        g = chunk_local_cumsum(g, chunk_size=_CHUNK_SIZE, scale=RCP_LN2, **packed)
        recording = active_replay()
        if recording is None or cu_seqlens.is_inference():
            inverse = packed_inverse(k, g, beta, cu_seqlens, indices)
        else:
            # Only the inverse is reusable. Rebuild WY and the autograd context on replay.
            layout = tuple((t.device, t.dtype, t.shape, t.stride()) for t in (k, g, beta, indices))
            key = (layout, cu_seqlens.data_ptr(), cu_seqlens._version, cu_seqlens.shape)
            inverse = recording.apply(
                "gdn", key, lambda: packed_inverse(k, g, beta, cu_seqlens, indices)
            )
        w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=inverse, g=g, **packed)
        h, v_new, _ = packed_state_forward(
            k=k, w=w, u=u, g=g, chunk_size=_CHUNK_SIZE, **packed
        )
        out = chunk_fwd_o(
            q=q, k=k, v=v_new, h=h, g=g, scale=scale, chunk_size=_CHUNK_SIZE, **packed
        )
        ctx.save_for_backward(q, k, v, g, beta, inverse, cu_seqlens, indices, w, h, v_new)
        ctx.scale = scale
        return out.to(q.dtype)

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do):
        q, k, v, g, beta, inverse, cu_seqlens, indices, w, h, v_new = ctx.saved_tensors
        packed = dict(cu_seqlens=cu_seqlens, chunk_indices=indices)
        common = dict(q=q, k=k, g=g, do=do, scale=ctx.scale, chunk_size=_CHUNK_SIZE, **packed)
        dv = packed_dv(**common)
        dh, _, dv = packed_state_backward(w=w, dv=dv, **common)
        dq, dk, dw, dg = chunk_bwd_dqkwg_npu(v=v_new, w=w, h=h, dv=dv, dh=dh, **common)
        dk2, dv, db, dg2 = prepare_wy_repr_bwd(
            k=k, v=v, beta=beta, g=g, A=inverse, dw=dw, du=dv, **packed
        )
        dk.add_(dk2)
        dg.add_(dg2)
        dg = chunk_local_cumsum(dg, chunk_size=_CHUNK_SIZE, reverse=True, **packed)
        return dq.to(q), dk.to(k), dv.to(v), dg.to(g), db.to(beta), None, None
