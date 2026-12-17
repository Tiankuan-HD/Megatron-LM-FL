# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Ascend provider for Megatron's backend-neutral DSA kernel hooks."""

import torch


def _manager():
    from transformer_engine.plugin.core.manager import get_default_manager

    return get_default_manager()


def supports_attention_variant(config):
    """The packed V4 layer has its own attention and Indexer dispatch."""
    return config.experimental_attention_variant == "dsa"


def validate_dsa_kernel_backend(config):
    if not torch.npu.is_available():
        raise RuntimeError("dsa_kernel_backend='npu' requires an available NPU.")
    if not supports_attention_variant(config):
        return
    manager = _manager()
    manager.resolve("dsa_prepare_absorbed_inputs")
    manager.resolve("dsa_qk_topk")
    manager.resolve("dsa_absorbed_sparse_attention")
    manager.resolve("dsa_attention")
    if config.dsa_indexer_use_sparse_loss and (config.dsa_indexer_loss_coeff or 0.0) > 0:
        manager.resolve("dsa_qk_topk_with_loss")


def use_fused_topk_with_reference_loss(indexer_query):
    return indexer_query.device.type == "npu"


def prepare_absorbed_training_inputs(mla, query, key, kv_compressed):
    """Use the K and V slices of the model's existing per-head KV up projection."""
    cfg = mla.config
    if (
        cfg.tensor_model_parallel_size != 1
        or cfg.add_bias_linear or cfg.fp8 or cfg.fp4 or cfg.delay_wgrad_compute
        or mla.recompute_up_proj or mla.checkpoint_core_attention
        or mla.offload_qkv_linear or mla.offload_core_attention
        or not cfg.dsa_indexer_scoring_relu or not cfg.dsa_indexer_use_sparse_loss
        or not 1 <= cfg.dsa_indexer_topk <= 2048
        or cfg.dsa_indexer_head_dim != 128 or cfg.dsa_indexer_n_heads > 64
    ):
        return None
    projection = mla.linear_kv_up_proj
    # Absorption uses the normalized latent directly. A fused LayerNormLinear
    # would apply its normalization inside the projection instead.
    if getattr(projection, "layer_norm_weight", None) is not None:
        return None
    weight = getattr(projection, "weight", None)
    if weight is None:
        return None
    return _manager().call(
        "dsa_prepare_absorbed_inputs", query, key, kv_compressed, weight,
        cfg.qk_head_dim, cfg.v_head_dim, cfg.qk_pos_emb_head_dim, cfg.kv_lora_rank,
    )


def _single_tp_rank(pg_collection):
    """Return whether the current indexer loss is local to one TP rank."""
    group = getattr(pg_collection, "tp", None) if pg_collection is not None else None
    if group is None:
        return True
    distributed = torch.distributed
    return distributed.is_available() and distributed.is_initialized() and (
        distributed.get_world_size(group) == 1
    )


def _supports_unpacked_indexer_call(
    use_local_indexer_varlen,
    single_packed_thd_sequence,
    local_packed_cp_query_start,
    local_packed_cp_query_len,
    packed_seq_params,
    rows,
):
    return (
        not use_local_indexer_varlen
        and not single_packed_thd_sequence
        and local_packed_cp_query_start == 0
        and (local_packed_cp_query_len is None or local_packed_cp_query_len == rows)
        and packed_seq_params is None
    )


def run_fused_qk_topk(
    *,
    q,
    k,
    weights,
    index_topk,
    starts,
    ends,
    block_size,
    use_relu=True,
    use_local_indexer_varlen=False,
    single_packed_thd_sequence=False,
    local_packed_cp_rank=0,
    local_packed_cp_query_start=0,
    local_packed_cp_query_len=None,
    packed_seq_params=None,
    cp_size=1,
):
    """Fuse Indexer scoring and Top-K through the registered CANN operator.

    Unpacked all-gather CP passes global KV and per-local-query causal bounds.
    """
    if packed_seq_params is not None:
        return None
    return _manager().call(
        "dsa_qk_topk", q=q, k=k, weights=weights, index_topk=index_topk,
        starts=starts, ends=ends, use_relu=use_relu, cp_size=cp_size,
    )


def run_fused_qk_topk_with_loss(
    *,
    config=None,
    q,
    k,
    weights,
    index_topk,
    starts,
    ends,
    block_size,
    query,
    key,
    softmax_scale,
    loss_coeff,
    pg_collection,
    query_valid_rows=None,
    calculate_per_token_loss=False,
    use_relu=True,
    use_local_indexer_varlen=False,
    single_packed_thd_sequence=False,
    local_packed_cp_rank=0,
    local_packed_cp_query_start=0,
    local_packed_cp_query_len=None,
    packed_seq_params=None,
    cp_size=1,
):
    """Fuse Indexer Top-K, sparse attention target generation, and Indexer KL loss."""
    del config
    if not _supports_unpacked_indexer_call(
        use_local_indexer_varlen,
        single_packed_thd_sequence,
        local_packed_cp_query_start,
        local_packed_cp_query_len,
        packed_seq_params,
        q.size(0),
    ):
        return None
    if not _single_tp_rank(pg_collection):
        return None
    return _manager().call(
        "dsa_qk_topk_with_loss", q=q, k=k, weights=weights, index_topk=index_topk,
        starts=starts, ends=ends, query=query, key=key, softmax_scale=softmax_scale,
        loss_coeff=loss_coeff, query_valid_rows=query_valid_rows,
        calculate_per_token_loss=calculate_per_token_loss, use_relu=use_relu, cp_size=cp_size,
    )


def run_fused_absorbed_sparse_attention(
    query, key, topk_indices, softmax_scale, v_channels, topk_length=None,
):
    return _manager().call(
        "dsa_absorbed_sparse_attention", query, key, topk_indices,
        softmax_scale, v_channels, topk_length,
    )


def run_fused_cp_absorbed_sparse_attention(
    query, key, topk_indices, softmax_scale, v_channels, topk_length, starts, ends, cp_size,
):
    return _manager().call(
        "dsa_absorbed_sparse_attention", query, key, topk_indices,
        softmax_scale, v_channels, topk_length, starts=starts, ends=ends, cp_size=cp_size,
    )


def run_fused_dsa_attention(
    *,
    config,
    query,
    key,
    value,
    up_v_weight,
    q_indexer,
    k_indexer,
    indexer_weights,
    indexer_topk,
    softmax_scale,
    loss_coeff,
    sparse_loss,
    calculate_per_token_loss,
    absorbed_mla,
    cp_size,
    attn_mask_type,
    packed_seq_params,
    varlen_starts,
    varlen_ends,
    key_positions,
    query_valid_rows,
    varlen_is_plain_causal=False,
    use_relu=True,
    use_local_indexer_varlen=False,
    single_packed_thd_sequence=False,
    local_packed_cp_rank=0,
    local_packed_cp_query_start=0,
    local_packed_cp_query_len=None,
    pg_collection=None,
):
    """Compose DSA Indexer, sparse MLA attention, and optional sparse Indexer KL."""
    del config
    from megatron.core.transformer.enums import AttnMaskType

    if (
        not absorbed_mla
        or value is not None
        or up_v_weight is None
        or attn_mask_type != AttnMaskType.causal
        or packed_seq_params is not None
        or use_local_indexer_varlen
        or single_packed_thd_sequence
        or local_packed_cp_query_start != 0
        or local_packed_cp_query_len not in (None, query.size(0))
        or key_positions is not None
        or (not sparse_loss and loss_coeff > 0)
        or (cp_size == 1 and varlen_starts is not None and not varlen_is_plain_causal)
        or (cp_size == 1 and varlen_ends is not None and not varlen_is_plain_causal)
        or not _single_tp_rank(pg_collection)
    ):
        return None
    return _manager().call(
        "dsa_attention", query=query, key=key, up_v_weight=up_v_weight,
        q_indexer=q_indexer, k_indexer=k_indexer, indexer_weights=indexer_weights,
        indexer_topk=indexer_topk, softmax_scale=softmax_scale, loss_coeff=loss_coeff,
        calculate_per_token_loss=calculate_per_token_loss, cp_size=cp_size,
        varlen_starts=varlen_starts, varlen_ends=varlen_ends,
        query_valid_rows=query_valid_rows, use_relu=use_relu,
    )
