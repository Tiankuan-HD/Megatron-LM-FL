# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4 packed CSA on Ascend, with deferred CP gradient reductions."""

from contextlib import contextmanager
from functools import partial

import torch

from megatron.core.tensor_parallel.mappings import (
    async_gather_from_sequence_parallel_region,
    async_reduce_scatter_along_first_dim,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
from megatron.core.transformer.experimental_attention_variant.csa_utils.packed_sparse_attention import (
    defer_reduce_scatter_wait,
)
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
    rotate_activation,
)
from megatron.core.utils import nvtx_range_pop, nvtx_range_push


@contextmanager
def _profile(name):
    nvtx_range_push(name)
    try:
        yield
    finally:
        nvtx_range_pop(name)


class _GatheredKeys(torch.autograd.Function):
    """Launch both rank-major reductions before either compressor consumes its gradient."""

    @staticmethod
    def forward(ctx, local_kv, local_k, gathered_kv, gathered_k, kv_state, k_state, cp):
        ctx.kv_state, ctx.k_state, ctx.cp = kv_state, k_state, cp
        return gathered_kv, gathered_k

    @staticmethod
    def backward(ctx, grad_kv, grad_k):
        with _profile("dsv4_cp_attention_kv_reduce_scatter_launch"):
            kv = async_reduce_scatter_along_first_dim(grad_kv, group=ctx.cp)
        with _profile("dsv4_cp_indexer_k_reduce_scatter_launch"):
            k = async_reduce_scatter_along_first_dim(grad_k, group=ctx.cp)
        ctx.kv_state.handle, ctx.k_state.handle = kv, k
        return kv.tensor, k.tensor, None, None, None, None, None


def validate_packed_backend(config, device, attention):
    """Validate explicit native requests before the hybrid layer exchanges CP boundaries."""
    if device is None or device.type != "npu":
        return cp_utils._validate_packed_backend.__wrapped__(config, device, attention)

    from . import packed_sparse_attention as kernels

    if not kernels.native_enabled():
        return
    if attention is None:
        raise ValueError("Native packed CSA validation requires the active attention layer.")
    has_indexer = attention.indexer is not None
    needs_grad = torch.is_grad_enabled()
    use_loss = (
        has_indexer
        and attention.training
        and needs_grad
        and (config.dsa_indexer_loss_coeff or 0) > 0
    )
    kernels.validate_native_ops(
        device,
        has_indexer=has_indexer,
        use_loss=use_loss,
        sparse_loss=use_loss and config.dsa_indexer_use_sparse_loss,
        needs_grad=needs_grad,
    )


def _project_indexer(indexer, x, qr, cu, start, max_len, config):
    q, weights = indexer.project_packed_queries(x.detach(), qr.detach())
    pos = indexer.qk_pos_emb_head_dim
    nope = indexer.index_head_dim - pos
    if config.apply_rope_fusion:
        cos, sin = indexer.rotary_pos_emb.get_cached_cos_sin(
            max_len, dtype=q.dtype, packed_seq=True, mscale=1.0
        )
        q = cp_utils.apply_thd_cp_local_rope_fused(q, cos, sin, nope, pos, cu, start)
    else:
        rope = indexer.rotary_pos_emb(max_len, packed_seq=True)
        freqs = rope[0] if isinstance(rope, tuple) else rope
        q = cp_utils.apply_thd_cp_local_rope_unfused(q, freqs, nope, pos, cu, start, config)
    return rotate_activation(q), weights


def forward_packed(self, query, key, x, qr, boundary_hidden, boundary_kv, packed_seq_params):
    """Execute THD attention. Keep both CP gathers live for backward, including empty shards."""
    if query.device.type != "npu":
        from megatron.core.transformer.experimental_attention_variant.csa import (
            CompressedSparseAttention,
        )

        return CompressedSparseAttention._forward_packed.__wrapped__(
            self, query, key, x, qr, boundary_hidden, boundary_kv, packed_seq_params
        )

    from . import packed_sparse_attention as kernels
    from .layout import get_packed_layout, prepare_attention_indices, select_indexer_topk

    if query.size(0) != key.size(0):
        raise RuntimeError("DSv4 THD CP path currently supports self-attention only.")
    if boundary_hidden is None or boundary_kv is None:
        raise RuntimeError("Packed CSA requires hidden and KV boundary tensors.")

    cp = self.pg_collection.cp
    rows, cp_size = query.size(0), cp.size()
    start, halo = cp.rank() * rows, boundary_hidden.size(0)
    ratio, window = self.compress_ratio, self.window_size
    params = packed_seq_params
    max_len = int(params.max_seqlen_q)
    real, padded = params.cu_seqlens_q, params.cu_seqlens_q_padded
    cu = real if padded is None else padded
    unpadded = real if cu.data_ptr() != real.data_ptr() else None
    layout = get_packed_layout(params, start, rows, cp_size, halo, window, ratio)
    local = key.squeeze(-2).squeeze(1)
    left = boundary_kv.squeeze(-2).squeeze(1)
    compressed_kv = local.new_empty((0, local.size(-1)))
    compressed = mapping = topk = None
    indexer = self.indexer
    training = self.training and torch.is_grad_enabled()
    coeff = self.config.dsa_indexer_loss_coeff or 0.0
    sparse = self.config.dsa_indexer_use_sparse_loss

    if self.compressor is not None and ratio > 1:
        if layout is None or layout.versions is None:
            inputs = cp_utils.prepare_cp_compressor_input(
                x, boundary_hidden, cu, start, cp_size, ratio
            )
        else:
            inputs = layout.compressor.gather(x, boundary_hidden)
        compact, groups, positions, compressed, mapping = inputs
        meta = dict(
            max_seqlen_q=max_len, compressed_group_ids=groups, compressed_position_ids=positions
        )
        overlap = (
            cp_size > 1
            and layout is not None
            and indexer is not None
            and training
            and sparse
            and coeff > 0
        )
        # Every rank launches K before KV. The two projections below overlap the
        # gathers and must not consume the output buffers until wait() returns.
        if indexer is not None:
            if x.size(1) != 1:
                raise RuntimeError("DSv4 THD CP indexer expects bsz=1.")
            with _profile("dsv4_cp_indexer_k_compressor"):
                k_local = indexer.compressor.forward_packed(compact.detach(), cu, **meta)
            with _profile("dsv4_cp_indexer_k_all_gather_launch"):
                k_local = k_local.squeeze(1)
                if overlap:
                    k_edge, k_state = defer_reduce_scatter_wait(
                        k_local, "dsv4_cp_indexer_k_reduce_scatter_wait"
                    )
                    k_local = k_local.detach()
                k_handle = async_gather_from_sequence_parallel_region(k_local, group=cp)

        with _profile("dsv4_cp_attention_kv_compressor"):
            kv_local = self.compressor.forward_packed(compact, cu, **meta)
        with _profile("dsv4_cp_attention_kv_all_gather_launch"):
            kv_local = kv_local.squeeze(1)
            if overlap:
                kv_edge, kv_state = defer_reduce_scatter_wait(
                    kv_local, "dsv4_cp_attention_kv_reduce_scatter_wait"
                )
                kv_local = kv_local.detach()
            kv_handle = async_gather_from_sequence_parallel_region(kv_local, group=cp)

        if indexer is not None:
            with _profile("dsv4_cp_indexer_q_weights"):
                iq, weights = _project_indexer(indexer, x, qr, cu, start, max_len, self.config)
            with _profile("dsv4_cp_indexer_k_all_gather_wait"):
                ik = k_handle.wait()
            with _profile("dsv4_cp_indexer_topk"):
                # Only dense KL differentiates through the sequence-major view.
                # The sparse objective consumes the original rank-major gather.
                dense_grad = training and coeff > 0 and not sparse
                order = mapping.clamp_min(0)
                seq_k = torch.index_select(ik if dense_grad else ik.detach(), 0, order)
                topk, ranges, scores = select_indexer_topk(
                    indexer,
                    iq,
                    seq_k,
                    weights,
                    layout,
                    cu,
                    compressed,
                    start,
                    ratio,
                    max_len,
                    return_scores=training and coeff > 0 and sparse and layout is not None,
                )
        with _profile("dsv4_cp_attention_kv_all_gather_wait"):
            compressed_kv = kv_handle.wait()
        if overlap:
            compressed_kv, ik = _GatheredKeys.apply(
                kv_edge, k_edge, compressed_kv, ik, kv_state, k_state, cp
            )
    elif indexer is not None:
        raise ValueError("Packed CSA with an indexer requires an active compressor.")

    kv = torch.cat((left, local, compressed_kv), dim=0)
    with_loss = training and topk is not None and coeff > 0
    width = topk.size(-1) if topk is not None else (max_len // ratio if ratio > 1 else 0)
    indices, options = prepare_attention_indices(
        layout,
        cu,
        start,
        rows,
        halo,
        window,
        ratio,
        width,
        compressed_topk=topk,
        cu_seqlens_compressed=compressed,
        seq_to_rank_row=mapping,
        for_indexer_loss=with_loss,
        compressed_rows=compressed_kv.size(0),
        cu_seqlens_unpadded=unpadded,
        sparse_indexer_loss=sparse,
    )
    ids, _, loss_keys, padding = indices
    sink = self.attn_sink.float()
    if with_loss:
        teacher = None
        if not sparse:
            ik = seq_k
            teacher = torch.index_select(compressed_kv.detach(), 0, order)
            loss_keys = (ranges.starts, ranges.lengths, max_len // ratio)
        divisor = 1
        if not self.config.calculate_per_token_loss:
            divisor = rows * cp_size if unpadded is None else unpadded[-1].clamp_min(1)
        record_loss = partial(
            DSAIndexerLossLoggingHelper.save_loss_to_tracker,
            layer_number=self.layer_number,
            num_layers=self.config.num_layers + (self.config.mtp_num_layers or 0),
            reduce_group=cp,
        )

        def backward_loss(loss):
            record_loss(loss * coeff / divisor)
            scale = DSAIndexerLossAutoScaler.main_loss_backward_scale
            return (scale.to(loss.device) if scale is not None else 1.0) / divisor * coeff

        output, loss = kernels.sparse_attention_with_loss(
            query,
            kv,
            sink,
            ids,
            self.softmax_scale,
            iq,
            ik,
            weights,
            teacher,
            loss_keys,
            window,
            indexer.softmax_scale,
            padding,
            topk_scores=scores,
            backward_loss=backward_loss,
            **options,
        )
        if loss is not None:
            loss = loss * coeff / divisor
            record_loss(loss)
            output = DSAIndexerLossAutoScaler.apply(output, loss)
    else:
        output = kernels.csa_sparse_attn(query, kv, sink, ids, self.softmax_scale, **options)
        if training and indexer is not None:
            # Keep a zero-gradient edge to the indexer K collective even on empty packs.
            zero = kernels.zero_indexer_loss(iq, ik, weights)
            output = DSAIndexerLossAutoScaler.apply(output, zero)
    return output.unsqueeze(1)
