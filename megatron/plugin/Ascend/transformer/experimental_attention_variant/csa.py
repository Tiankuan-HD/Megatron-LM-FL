# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Ascend operator bindings for DeepSeek V4 packed attention."""

import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    packed_layout,
)


def get_packed_csa_backend(device):
    if device is None or device.type != "npu":
        return cp_utils.get_packed_csa_backend.__wrapped__(device)
    from megatron.plugin.Ascend.transformer.experimental_attention_variant import csa

    return csa


def _manager():
    from transformer_engine.plugin.core.manager import get_default_manager

    return get_default_manager()


def validate_backend(attention, device):
    from transformer_engine.plugin.core.backends.vendor.npu import npu

    config = attention.config
    has_indexer = attention.indexer is not None
    training = attention.training and torch.is_grad_enabled()
    use_loss = has_indexer and training and (config.dsa_indexer_loss_coeff or 0) > 0
    npu.validate_packed_csa_backend(
        device, has_indexer=has_indexer, use_loss=use_loss,
        sparse_loss=use_loss and config.dsa_indexer_use_sparse_loss,
        needs_grad=torch.is_grad_enabled(), fused_rope=config.apply_rope_fusion,
    )


def build_document_layout(
    cu, real, global_start, halo, window, ratio, cu_compressed, mapping, topk, indices,
    for_indexer_loss,
):
    """Project official packed indices into this rank's query, raw KV and compressed spans."""
    from transformer_engine.plugin.core.backends.vendor.npu import npu

    if not npu.native_packed_csa_enabled():
        return None
    rows = indices.size(0)
    real_lengths = (cu if real is None else real).diff()
    q_start = (cu[:-1] - global_start).clamp(0, rows)
    q_end = (cu[:-1] + real_lengths - global_start).clamp(0, rows)
    window_col = topk.size(1) if for_indexer_loss else 0
    raw_start = indices[q_start.clamp_max(rows - 1).long(), window_col]
    raw_end = q_end + halo
    if cu_compressed is None:
        cmp_start = cmp_end = residual = torch.zeros_like(q_start)
    else:
        cmp_start = cu_compressed[:-1]
        prefix = (global_start + q_end - cu[:-1]).clamp_min(0)
        cmp_end = cmp_start + prefix // ratio
        residual = prefix % ratio
    segments = torch.stack(
        (q_start, q_end, raw_start, raw_end, cmp_start, cmp_end, residual), dim=1
    )
    if topk is not None:
        column = 0 if for_indexer_loss else window
        topk = topk.masked_fill(indices[:, column : column + topk.size(1)] < 0, -1)
    return segments, halo + rows, window, ratio, mapping, topk


def topk_alignment():
    return 1


def defer_reduce_scatter_wait(tensor, range_name):
    """Gather autograd owns dK/dKV reduce-scatter for the Ascend loss path.

    Together with gathered_for_loss, this leaves a single gradient route to
    each local producer. TE backward does not consume deferred local edges.
    """
    return None, None


def gathered_for_loss(tensor):
    # TE autograd reaches the local producer through the original CP gather.
    return tensor


def _key_ranges(cu_q, cu_k, offsets, rows, ratio):
    lengths = packed_layout.build_seq_lens(cu_q, cu_k, rows, ratio, offsets)
    documents = torch.bucketize(
        torch.arange(rows, device=cu_q.device, dtype=cu_q.dtype), cu_q[1:], right=True
    )
    return cu_k[documents], lengths


def indexer_topk(
    q,
    k,
    weights,
    topk,
    ratio=4,
    indexer_softmax_scale=1.0,
    *,
    cu_seqlens_q,
    cu_seqlens_kv,
    max_seqlen_q,
    max_seqlen_kv,
    q_causal_offsets=None,
):
    starts, lengths = _key_ranges(cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, q.size(0), ratio)
    indices = _manager().call(
        "packed_csa_indexer_topk",
        q,
        k,
        weights,
        starts,
        lengths,
        max_seqlen_kv,
        topk,
        indexer_softmax_scale,
        document_layout=(cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, ratio),
    )
    return indices, (indices >= 0).sum(-1, dtype=torch.int32)


def csa_sparse_attn(
    query,
    kv,
    attn_sink,
    topk_idxs,
    softmax_scale,
    topk_length=None,
    kv_reconstruction_parts=None,
    q_padding_mask=None,
    document_layout=None,
):
    return _manager().call(
        "packed_csa_attention", query, kv, attn_sink, topk_idxs, softmax_scale,
        document_layout=document_layout,
    )


def attention_with_loss(
    query,
    kv_full,
    attn_sink,
    topk_idxs,
    q_indexer,
    k_indexer,
    weights,
    indexer_topk_idxs,
    compressed_kv,
    softmax_scale,
    indexer_softmax_scale,
    loss_coeff,
    loss_divisor,
    sparse_loss,
    ratio,
    max_seqlen_q,
    indexer_layout,
    q_padding_mask,
    local_k_indexer,
    local_compressed_kv,
    cp_group,
    compressed_kv_start,
    indexer_rank_map,
    indexer_k_reduce_scatter_state,
    compressed_kv_reduce_scatter_state,
    logical_window_width,
    kv_reconstruction_parts,
    document_layout=None,
):
    """Use gather autograd instead of the default backend's deferred RS inputs."""
    keys = indexer_topk_idxs
    if not sparse_loss:
        starts, lengths = _key_ranges(*indexer_layout, query.size(0), ratio)
        keys = (starts, lengths, max_seqlen_q // ratio)
    output, loss = _manager().call(
        "packed_csa_attention_with_loss",
        query,
        kv_full,
        attn_sink,
        topk_idxs,
        softmax_scale,
        q_indexer,
        k_indexer,
        weights,
        compressed_kv,
        keys,
        logical_window_width,
        indexer_softmax_scale,
        q_padding_mask,
        document_layout=document_layout if sparse_loss else None,
    )
    return output, loss * loss_coeff / loss_divisor
