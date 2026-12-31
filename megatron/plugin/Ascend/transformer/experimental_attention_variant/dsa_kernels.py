# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Ascend provider for Megatron's backend-neutral DSA kernel hooks."""

import torch

from megatron.plugin.platform import get_platform

# Validated Ascend layouts. The standalone indexer accepts wider lists than sparse MLA.
_KV_DIM, _ROPE_DIM = 512, 64
_SUPPORTED_DSA_HEAD_COUNTS = (16, 64)
_INDEXER_HEAD_DIM = 128
_MAX_INDEXER_HEADS = 64
_MAX_ATTENTION_TOPK = 2048
_MAX_INDEXER_TOPK = 8192
_INDEXER_TOPK_ALIGNMENT = 1024
_INDEXER_LOSS_EPS = 1.0e-10


def supports_attention_variant(config):
    """The packed V4 layer has its own attention and Indexer dispatch."""
    return config.experimental_attention_variant == "dsa"


def validate_dsa_kernel_backend(config):
    """Check Ascend dependencies only for the selected DSA provider."""
    if not supports_attention_variant(config):
        return
    from megatron.plugin.platform.platform_npu import PlatformNPU

    try:
        import torch_npu
    except (ImportError, OSError) as exc:
        raise RuntimeError("dsa_kernel_backend='npu' requires torch_npu.") from exc
    if not PlatformNPU.is_runtime_available():
        raise RuntimeError("dsa_kernel_backend='npu' requires an available NPU.")

    for name in (
        "npu_lightning_indexer",
        "npu_sparse_flash_attention",
        "npu_sparse_flash_attention_grad",
    ):
        if not callable(getattr(torch_npu, name, None)):
            raise RuntimeError(f"dsa_kernel_backend='npu' requires torch_npu.{name}.")
    # Some layouts always use the split KL path, even when native KL is installed.
    if config.dsa_indexer_use_sparse_loss and (config.dsa_indexer_loss_coeff or 0.0) > 0:
        if not _has_sparse_indexer_loss():
            raise RuntimeError(
                "DSA sparse loss requires cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad "
                "and sparse_lightning_indexer_kl_loss_grad_metadata."
            )


def use_fused_topk_with_reference_loss(indexer_query):
    return indexer_query.device.type == "npu"


def _plain_kv_weight(projection):
    """Only fold a plain, bias-free projection whose output is defined by its weight."""
    from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    # MLA has already called the module. Rebuilding K/V from a wrapper's base
    # weight would discard adapter updates or the effects of its hooks.
    if type(projection) not in (ColumnParallelLinear, TEColumnParallelLinear):
        return None
    hooks = torch.nn.modules.module
    if (
        projection._forward_pre_hooks
        or projection._forward_hooks
        or projection._backward_pre_hooks
        or projection._backward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_backward_pre_hooks
        or hooks._global_backward_hooks
        or projection._modules
        or "forward" in vars(projection)
        or "_forward_impl" in vars(projection)
        or "_call_impl" in vars(projection)
        or getattr(projection, "_compiled_call_impl", None) is not None
        or getattr(projection, "layer_norm_weight", None) is not None
        or getattr(projection, "te_quant_params", None) is not None
        or getattr(projection, "wgrad_accumulation_and_reduce_hooks", None)
        or getattr(projection, "gradient_accumulation_fusion", False)
        or getattr(projection, "fuse_wgrad_accumulation", False)
    ):
        return None
    # TE represents a disabled bias with an empty unregistered tensor.
    bias = getattr(projection, "bias", None)
    if bias is not None and (not isinstance(bias, torch.Tensor) or bias.numel() != 0):
        return None
    if any(name != "weight" and p is not None for name, p in projection._parameters.items()):
        return None
    weight = projection._parameters.get("weight")
    return weight if type(weight) is torch.nn.Parameter else None


def _absorption_weight(mla, query, key, kv_compressed):
    """Check local eligibility without doing any projection or communication."""
    cfg = mla.config
    if (
        cfg.tensor_model_parallel_size != 1
        or cfg.add_bias_linear
        or cfg.fp8
        or cfg.fp4
        or cfg.delay_wgrad_compute
        or mla.recompute_up_proj
        or mla.checkpoint_core_attention
        or mla.offload_qkv_linear
        or mla.offload_core_attention
        or not cfg.dsa_indexer_scoring_relu
        or not cfg.dsa_indexer_use_sparse_loss
        or not 1 <= cfg.dsa_indexer_topk <= _MAX_ATTENTION_TOPK
        or cfg.dsa_indexer_head_dim != _INDEXER_HEAD_DIM
        or cfg.dsa_indexer_n_heads > _MAX_INDEXER_HEADS
        or query.device.type != "npu"
        or query.dtype != torch.bfloat16
        or cfg.kv_lora_rank != _KV_DIM
        or cfg.qk_pos_emb_head_dim != _ROPE_DIM
        or query.ndim != 4
        or query.size(2) not in _SUPPORTED_DSA_HEAD_COUNTS
        or query.size(3) != cfg.qk_head_dim + _ROPE_DIM
        or key.ndim != 4
        or key.shape[:2] != query.shape[:2]
        or key.size(2) not in (1, query.size(2))
        or key.size(3) != query.size(3)
        or kv_compressed.shape != (*query.shape[:2], _KV_DIM)
    ):
        return None
    weight = _plain_kv_weight(mla.linear_kv_up_proj)
    expected = (query.size(2) * (cfg.qk_head_dim + cfg.v_head_dim), _KV_DIM)
    if weight is None or weight.shape != expected:
        return None
    if any(t.device != query.device or t.dtype != query.dtype for t in (key, kv_compressed, weight)):
        return None
    return weight


def prepare_absorbed_training_inputs(mla, query, key, kv_compressed):
    """Use the K and V slices of the model's existing per-head KV up projection."""
    weight = _absorption_weight(mla, query, key, kv_compressed)
    cp = getattr(getattr(mla, "pg_collection", None), "cp", None)
    if cp is not None and cp.size() > 1:
        # DSAttention gathers only K after absorption, otherwise both K and V.
        # Even ranks with a local hook must vote before either gather starts.
        eligible = (
            weight is not None
            and not torch.compiler.is_compiling()
            and not get_platform().is_current_stream_capturing()
        )
        vote = query.new_full((1,), int(eligible), dtype=torch.int32)
        torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=cp)
        if not eligible or not vote.item():
            return None
    if weight is None:
        return None
    cfg = mla.config
    return _dsa_prepare_absorbed_inputs(
        query,
        key,
        kv_compressed,
        weight,
        cfg.qk_head_dim,
        cfg.v_head_dim,
        cfg.qk_pos_emb_head_dim,
        cfg.kv_lora_rank,
    )


def _single_tp_rank(pg_collection):
    """Return whether the current indexer loss is local to one TP rank."""
    group = getattr(pg_collection, "tp", None) if pg_collection is not None else None
    if group is None:
        return True
    distributed = torch.distributed
    return (
        distributed.is_available()
        and distributed.is_initialized()
        and (distributed.get_world_size(group) == 1)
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
    """Fuse Indexer scoring and Top-K with the native Ascend indexer.

    Unpacked all-gather CP passes global KV and per-local-query causal bounds.
    """
    if packed_seq_params is not None:
        return None
    result = _select_topk(q, k, weights, index_topk, starts, ends, use_relu, cp_size)
    return None if result is None else result[:2]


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
    if not _supports_absorbed_attention_layout(query, key) or not _all_query_rows_valid(
        query_valid_rows
    ):
        return None
    if query.shape[:2] != q.shape[:2] or key.shape[:2] != k.shape[:2] or query.device != q.device:
        return None

    topk_result = _select_topk(q, k, weights, index_topk, starts, ends, use_relu, cp_size)
    if topk_result is None:
        return None
    topk_indices, topk_length, spans = topk_result
    if loss_coeff <= 0:
        return topk_indices, topk_length, torch.zeros((), device=q.device, dtype=torch.float32)
    topk_indices = _prepare_sparse_indices(query, topk_indices, topk_length, key.size(0), ends)
    if topk_indices is None:
        return None

    loss = _indexer_loss(
        q,
        k,
        weights,
        query,
        key,
        topk_indices,
        spans,
        softmax_scale,
        loss_coeff,
        calculate_per_token_loss,
    )
    return None if loss is None else (topk_indices, topk_length, loss)


def run_fused_absorbed_sparse_attention(
    query, key, topk_indices, softmax_scale, v_channels, topk_length=None
):
    return _dsa_absorbed_sparse_attention(
        query, key, topk_indices, softmax_scale, v_channels, topk_length
    )


def run_fused_cp_absorbed_sparse_attention(
    query, key, topk_indices, softmax_scale, v_channels, topk_length, starts, ends, cp_size
):
    return _dsa_absorbed_sparse_attention(
        query,
        key,
        topk_indices,
        softmax_scale,
        v_channels,
        topk_length,
        starts=starts,
        ends=ends,
        cp_size=cp_size,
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
    from megatron.core.transformer.enums import AttnMaskType

    if (
        not absorbed_mla
        or value is not None
        or up_v_weight is None
        or attn_mask_type != AttnMaskType.causal
        or not _supports_unpacked_indexer_call(
            use_local_indexer_varlen,
            single_packed_thd_sequence,
            local_packed_cp_query_start,
            local_packed_cp_query_len,
            packed_seq_params,
            query.size(0),
        )
        or key_positions is not None
        or (not sparse_loss and loss_coeff > 0)
        or (
            cp_size == 1
            and not varlen_is_plain_causal
            and (varlen_starts is not None or varlen_ends is not None)
        )
        or not _single_tp_rank(pg_collection)
    ):
        return None
    if not _supports_absorbed_attention_layout(query, key) or not _all_query_rows_valid(
        query_valid_rows
    ):
        return None
    seq_len, batch, num_heads, _ = query.shape
    if up_v_weight.ndim != 3 or up_v_weight.size(0) != num_heads:
        return None
    if (
        up_v_weight.size(-1) != _KV_DIM
        or up_v_weight.device != query.device
        or up_v_weight.dtype != query.dtype
    ):
        return None

    starts, ends = varlen_starts, varlen_ends
    if starts is None or ends is None:
        if cp_size != 1 or starts is not None or ends is not None:
            return None
        starts = torch.zeros(seq_len, device=query.device, dtype=torch.int32)
        ends = torch.arange(1, seq_len + 1, device=query.device, dtype=torch.int32)
    if (
        q_indexer.shape[:2] != (seq_len, batch)
        or k_indexer.shape[:2] != key.shape[:2]
        or q_indexer.device != query.device
    ):
        return None

    topk_result = _select_topk(
        q_indexer, k_indexer, indexer_weights, indexer_topk, starts, ends, use_relu, cp_size
    )
    if topk_result is None:
        return None
    topk_indices, topk_length, spans = topk_result
    topk_indices = _prepare_sparse_indices(query, topk_indices, topk_length, key.size(0), ends)
    if topk_indices is None:
        return None

    attention = None
    if cp_size > 1:
        output_sbhd = _cp_sparse_attention(query, key, topk_indices, spans, softmax_scale)
    else:
        inputs = _sparse_attention_inputs(query, key, topk_indices)
        attention_output, softmax_max, softmax_sum = _NpuSparseAttention.apply(
            *inputs, softmax_scale
        )
        output_sbhd = _attention_output_sbhd(attention_output, query)
        attention = inputs, (softmax_max, softmax_sum)
    if loss_coeff > 0:
        indexer_loss = _indexer_loss(
            q_indexer,
            k_indexer,
            indexer_weights,
            query,
            key,
            topk_indices,
            spans,
            softmax_scale,
            loss_coeff,
            calculate_per_token_loss,
            attention,
        )
        if indexer_loss is None:
            return None
    else:
        indexer_loss = torch.zeros((), device=query.device, dtype=torch.float32)

    output = torch.einsum("sbhc,hdc->sbhd", output_sbhd, up_v_weight).contiguous()
    return output.view(seq_len, batch, -1), indexer_loss


def _has_sparse_indexer_loss():
    """Check both primitives required by the split KL path."""
    try:
        import cann_ops_transformer
    except (ImportError, OSError):
        return False

    return all(
        callable(getattr(cann_ops_transformer, name, None))
        for name in (
            "sparse_lightning_indexer_kl_loss_grad_metadata",
            "sparse_lightning_indexer_kl_loss_grad",
        )
    )


def _dsa_prepare_absorbed_inputs(
    query, key, kv_compressed, weight, qk_head_dim, v_head_dim, rope_dim, kv_lora_rank
):
    """Fold the K projection into Q and return the per-head V projection."""
    weights = weight.view(query.size(2), qk_head_dim + v_head_dim, kv_lora_rank)
    wk, wv = weights.split((qk_head_dim, v_head_dim), dim=1)
    q_content, q_rope = query.split((qk_head_dim, rope_dim), dim=-1)
    q_abs = torch.einsum("sbhd,hdc->sbhc", q_content, wk)
    k_rope = key[:, :, :1, qk_head_dim:]
    return torch.cat((q_abs, q_rope), -1), torch.cat((kv_compressed.unsqueeze(2), k_rope), -1), wv


def _supported(q, k, weights, starts, ends, topk, use_relu, cp_size):
    if q.device.type != "npu" or not use_relu or cp_size < 1:
        return False
    if q.ndim != 4 or k.ndim != 3 or weights.ndim != 3:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16) or k.dtype != q.dtype:
        return False
    if weights.dtype not in (q.dtype, torch.float32):
        return False
    if k.shape[:2] != (cp_size * q.size(0), q.size(1)) or weights.shape != q.shape[:3]:
        return False
    if k.size(-1) != q.size(-1) or min(q.shape[:3]) == 0:
        return False
    if any(t.device != q.device for t in (k, weights, starts, ends)):
        return False
    supported_topk = 1 <= topk <= _MAX_INDEXER_TOPK and (
        topk <= _MAX_ATTENTION_TOPK or topk % _INDEXER_TOPK_ALIGNMENT == 0
    )
    if q.size(2) > _MAX_INDEXER_HEADS or q.size(3) != _INDEXER_HEAD_DIM or not supported_topk:
        return False
    if starts.shape != ends.shape or starts.ndim != 1 or starts.numel() != q.size(0):
        return False
    if get_platform().is_current_stream_capturing():
        return False
    return starts.dtype in (torch.int32, torch.int64) and ends.dtype in (torch.int32, torch.int64)


def _causal_spans(starts, ends, key_rows, cp_size):
    """Map two zigzag query chunks to right-aligned causal KV prefixes."""
    rows = ends.numel()
    if not rows or (cp_size > 1 and rows % 2):
        return None
    chunks = 2 if cp_size > 1 else 1
    span_rows = rows // chunks
    prefix_sizes = [key_rows] if cp_size == 1 else ends[span_rows - 1 :: span_rows].tolist()
    expected = torch.arange(span_rows, device=ends.device, dtype=ends.dtype)
    spans = []
    previous_end = 0
    for chunk, prefix in enumerate(prefix_sizes):
        offset = prefix - span_rows
        if offset < previous_end or prefix > key_rows:
            return None
        segment = slice(chunk * span_rows, (chunk + 1) * span_rows)
        if not torch.equal(ends[segment], expected + offset + 1):
            return None
        spans.append((segment, prefix))
        previous_end = prefix
    return spans if torch.equal(starts, torch.zeros_like(starts)) else None


def _select_topk(q, k, weights, index_topk, starts, ends, use_relu, cp_size):
    """Return indices, valid lengths and the validated causal spans for attention and KL."""
    if not _supported(q, k, weights, starts, ends, index_topk, use_relu, cp_size):
        return None
    import torch_npu

    rows, batch, _, _ = q.shape
    key_rows = k.size(0)
    count = min(index_topk, key_rows)
    spans = _causal_spans(starts, ends, key_rows, cp_size)
    if spans is None:
        return None
    indices = torch.full((batch, rows, count), -1, dtype=torch.int32, device=q.device)
    for batch_index in range(batch):
        for segment, prefix in spans:
            width = min(count, prefix)
            selected, _ = torch_npu.npu_lightning_indexer(
                q[segment, batch_index].contiguous()[None],
                k[:prefix, batch_index].contiguous()[None, :, None],
                weights[segment, batch_index].contiguous()[None],
                sparse_count=width,
                sparse_mode=3,
            )
            indices[batch_index, segment, :width] = selected[0, :, 0, :width]
    lengths = (indices >= 0).sum(dim=-1, dtype=torch.int32)
    return indices, lengths, spans


def _all_query_rows_valid(query_valid_rows):
    if query_valid_rows is None:
        return True
    return query_valid_rows.numel() > 0 and bool(query_valid_rows.all().item())


def _supports_absorbed_attention_layout(query, key, v_channels=_KV_DIM):
    if query.device.type != "npu" or get_platform().is_current_stream_capturing():
        return False
    if query.ndim != 4 or key.ndim != 4 or key.size(2) != 1:
        return False
    if query.dtype not in (torch.bfloat16, torch.float16) or key.dtype != query.dtype:
        return False
    if key.device != query.device or query.size(1) != key.size(1) or query.size(0) > key.size(0):
        return False
    return (
        min(query.shape[:2]) > 0
        and query.size(2) in _SUPPORTED_DSA_HEAD_COUNTS
        and query.size(3) == key.size(3) == _KV_DIM + _ROPE_DIM
        and v_channels == _KV_DIM
    )


def _prepare_sparse_indices(query, indices, lengths, key_rows, causal_ends=None):
    seq_len, batch = query.shape[:2]
    if (
        indices.ndim != 3
        or indices.shape[:2] != (batch, seq_len)
        or indices.device != query.device
        or indices.dtype not in (torch.int32, torch.int64)
        or not 1 <= indices.size(-1) <= _MAX_ATTENTION_TOPK
    ):
        return None
    if lengths is not None:
        if lengths.shape != indices.shape[:2] or lengths.device != indices.device:
            return None
        slots = torch.arange(indices.size(-1), device=indices.device)
        indices = indices.masked_fill(slots >= lengths.unsqueeze(-1), -1)
    valid = indices >= 0
    # In split attention the already selected indices encode the per-query mask.
    # Sorted local positions cannot exceed the right-aligned CANN causal bound.
    if causal_ends is None:
        causal_ends = torch.arange(key_rows - seq_len + 1, key_rows + 1, device=query.device)
    row_limits = causal_ends[None, :, None] - 1
    bad_indices = (indices < -1) | (indices > row_limits)
    bad_rows = ~valid[..., 0] | (valid[..., 1:] & ~valid[..., :-1]).any(-1)
    if bool((bad_indices.any() | bad_rows.any()).item()):
        return None
    return indices.to(torch.int32).contiguous()


def _sparse_attention_inputs(query, key, indices):
    rows, batch, heads, dim = query.shape
    q = query.transpose(0, 1).reshape(-1, heads, dim)
    k = key.transpose(0, 1).reshape(-1, 1, dim)
    q_content, q_rope = (part.contiguous() for part in q.split((_KV_DIM, _ROPE_DIM), dim=-1))
    kv, k_rope = (part.contiguous() for part in k.split((_KV_DIM, _ROPE_DIM), dim=-1))
    ends = torch.arange(1, batch + 1, dtype=torch.int32, device=query.device) * rows
    kv_ends = torch.arange(1, batch + 1, dtype=torch.int32, device=query.device) * key.size(0)
    return q_content, kv, q_rope, k_rope, indices.reshape(batch * rows, 1, -1), ends, kv_ends


def _sparse_attention_forward(q, kv, q_rope, k_rope, indices, ends, kv_ends, scale):
    import torch_npu

    return torch_npu.npu_sparse_flash_attention(
        q,
        kv,
        kv,
        indices,
        scale,
        query_rope=q_rope,
        key_rope=k_rope,
        actual_seq_lengths_query=ends,
        actual_seq_lengths_kv=kv_ends,
        layout_query="TND",
        layout_kv="TND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=True,
    )


class _NpuSparseAttention(torch.autograd.Function):
    """Run Ascend Sparse Flash Attention and expose its detached softmax statistics."""

    @staticmethod
    def forward(ctx, q, kv, q_rope, k_rope, indices, ends, kv_ends, scale):
        out, softmax_max, softmax_sum = _sparse_attention_forward(
            q, kv, q_rope, k_rope, indices, ends, kv_ends, scale
        )
        ctx.save_for_backward(
            q, kv, q_rope, k_rope, indices, ends, kv_ends, out, softmax_max, softmax_sum
        )
        ctx.mark_non_differentiable(softmax_max, softmax_sum)
        ctx.set_materialize_grads(False)
        ctx.scale = scale
        return out, softmax_max, softmax_sum

    @staticmethod
    def backward(ctx, grad_output, _grad_max, _grad_sum):
        import torch_npu

        if grad_output is None:
            return (None,) * 8
        q, kv, q_rope, k_rope, indices, ends, kv_ends, out, softmax_max, softmax_sum = (
            ctx.saved_tensors
        )
        dq, dk, dv, dqr, dkr = torch_npu.npu_sparse_flash_attention_grad(
            q,
            kv,
            kv,
            indices,
            grad_output.contiguous(),
            out,
            softmax_max,
            softmax_sum,
            ctx.scale,
            1,
            query_rope=q_rope,
            key_rope=k_rope,
            actual_seq_qlen=ends,
            actual_seq_kvlen=kv_ends,
            layout="TND",
            sparse_mode=3,
            attention_mode=2,
        )
        return dq, (dk.float() + dv.float()).to(dk.dtype), dqr, dkr, None, None, None, None


def _attention_output_sbhd(output, query):
    rows, batch, heads, _ = query.shape
    return output.reshape(batch, rows, heads, _KV_DIM).transpose(0, 1).contiguous()


def _cp_sparse_attention(query, key, indices, spans, scale):
    # The backward kernel infers the number of valid slots from the Q/KV
    # lengths. Each contiguous query span must end at its own KV prefix.
    parts = []
    for segment, prefix in spans:
        q = query[segment]
        inputs = _sparse_attention_inputs(q, key[:prefix], indices[:, segment, :prefix])
        out, _, _ = _NpuSparseAttention.apply(*inputs, scale)
        parts.append(_attention_output_sbhd(out, q))
    return torch.cat(parts, dim=0)


def _supports_native_indexer_loss(query, q_indexer, weights, indices):
    # The 910C KL kernel requires 1024-aligned Top-K. Padding narrower lists changes
    # the result for some rows, so keep their original width and use the split path.
    if (
        indices.size(-1) not in (1024, 2048)
        or query.size(2) != 64
        or q_indexer.size(2) not in (8, 16, 32, 64)
        or query.dtype != q_indexer.dtype
        or weights.dtype != q_indexer.dtype
    ):
        return False

    import torch_npu

    return callable(getattr(torch_npu, "npu_sparse_lightning_indexer_grad_kl_loss", None))


class _NpuNativeIndexerKLLoss(torch.autograd.Function):
    """Compute the sparse KL sum and Indexer gradients from attention statistics."""

    @staticmethod
    def forward(ctx, q, k, weights, attention_inputs, stats, sequence_ends, scale, loss_scale):
        import torch_npu

        query, key, query_rope, key_rope, indices, _, _ = attention_inputs
        dq, dk, dw, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
            query,
            key,
            q,
            k,
            weights,
            indices,
            *stats,
            scale,
            query_rope=query_rope,
            key_rope=key_rope,
            actual_seq_qlen=sequence_ends,
            actual_seq_klen=sequence_ends,
            layout="TND",
            sparse_mode=3,
        )
        ctx.save_for_backward(dq, dk, dw)
        ctx.loss_scale = loss_scale
        return loss.reshape(()) * loss_scale

    @staticmethod
    def backward(ctx, grad_loss):
        dq, dk, dw = ctx.saved_tensors
        scale = grad_loss * ctx.loss_scale
        return dq * scale, dk * scale, dw * scale, None, None, None, None, None


def _run_native_indexer_loss(q, k, weights, inputs, stats, scale, coeff, per_token):
    rows, batch, heads, dim = q.shape
    q = q.transpose(0, 1).reshape(-1, heads, dim).contiguous()
    k = k.transpose(0, 1).reshape(-1, 1, dim).contiguous()
    weights = weights.transpose(0, 1).reshape(-1, heads).contiguous()
    sequence_ends = [i * rows for i in range(1, batch + 1)]
    loss_scale = coeff if per_token else coeff / (rows * batch)
    return _NpuNativeIndexerKLLoss.apply(
        q, k, weights, inputs, stats, sequence_ends, scale, loss_scale
    )


@torch.no_grad()
def _sparse_teacher_target(query, key, indices, scale):
    """Build detached teacher probabilities over selected keys in bounded row tiles."""
    batch, rows, topk = indices.shape
    heads, dim = query.shape[2:]
    target = torch.empty((batch, rows, topk), device=query.device, dtype=torch.float32)
    # Bound the gathered KV buffer independently of sequence length.
    tile_rows = max(1, (4 * 1024 * 1024) // (topk * dim))
    for b in range(batch):
        for start in range(0, rows, tile_rows):
            row_slice = slice(start, start + tile_rows)
            ids = indices[b, row_slice]
            selected = key[:, b, 0].index_select(0, ids.clamp_min(0).flatten().long())
            selected = selected.reshape(ids.size(0), topk, dim)
            q = query[row_slice, b].reshape(ids.size(0), heads, dim)
            scores = torch.bmm(q.float(), selected.float().transpose(1, 2)) * scale
            scores.masked_fill_(ids[:, None] < 0, -torch.inf)
            target[b, row_slice] = scores.softmax(dim=-1).mean(dim=1)
    return target


class _NpuSparseIndexerKLLoss(torch.autograd.Function):
    """Apply the CANN sparse Indexer KL gradient with Megatron's loss reduction."""

    @staticmethod
    def forward(ctx, query, key, weights, indices, target, metadata, cu_q, cu_k, grad_scale):
        import cann_ops_transformer

        dq, dk, dw, probability = cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad(
            query,
            key,
            weights,
            indices,
            target,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            metadata=metadata,
            layout_q="TND",
            layout_k="TND",
            mask_mode=3,
            cmp_ratio=1,
        )
        valid = indices >= 0
        active_rows = target.sum(dim=-1, keepdim=True) > 0
        tiny = torch.finfo(torch.float32).tiny
        probability = probability.float()
        unsafe = (valid & active_rows & ((probability < tiny) | ~probability.isfinite())).any()
        log_probability = probability.clamp_min(tiny).log()
        log_target = target.float().clamp_min(_INDEXER_LOSS_EPS).log()
        terms = target.float() * (log_target - log_probability)
        loss_sum = terms.masked_fill(~valid, 0.0).sum()
        loss = loss_sum * grad_scale

        ctx.grad_scale = grad_scale
        ctx.save_for_backward(dq, dk, dw)
        ctx.mark_non_differentiable(unsafe)
        return loss, unsafe

    @staticmethod
    def backward(ctx, grad_loss, _grad_unsafe):
        if grad_loss is None:
            return (None,) * 9
        dq, dk, dw = ctx.saved_tensors
        scale = grad_loss * ctx.grad_scale
        return dq * scale, dk * scale, dw * scale, None, None, None, None, None, None


def _run_sparse_indexer_loss(
    q, k, weights, topk_indices, teacher_target, loss_coeff, calculate_per_token_loss
):
    import cann_ops_transformer

    seq_len, batch, num_heads, head_dim = q.shape
    topk = topk_indices.size(-1)
    q_tnd = q.permute(1, 0, 2, 3).reshape(batch * seq_len, num_heads, head_dim).contiguous()
    k_tnd = k.transpose(0, 1).reshape(batch * k.size(0), 1, k.size(-1)).contiguous()
    weights_tnd = weights.transpose(0, 1).reshape(batch * seq_len, num_heads).float().contiguous()
    indices_tnd = topk_indices.reshape(batch * seq_len, 1, topk).to(torch.int32).contiguous()
    target = teacher_target.reshape(batch * seq_len, 1, topk).contiguous()

    batch_offsets = torch.arange(batch + 1, device=q.device, dtype=torch.int32)
    cu_q, cu_k = batch_offsets * seq_len, batch_offsets * k.size(0)
    metadata = cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata(
        num_heads,
        1,
        head_dim,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        batch_size=batch,
        max_seqlen_q=seq_len,
        max_seqlen_k=k.size(0),
        topk=topk,
        layout_q="TND",
        layout_k="TND",
        mask_mode=3,
        cmp_ratio=1,
    )
    reduction = 1.0 if calculate_per_token_loss else 1.0 / max(batch * seq_len, 1)
    loss, unsafe = _NpuSparseIndexerKLLoss.apply(
        q_tnd, k_tnd, weights_tnd, indices_tnd, target, metadata, cu_q, cu_k, loss_coeff * reduction
    )
    if bool(unsafe.item()):
        return None
    return loss


def _indexer_loss(
    q, k, weights, query, key, indices, spans, scale, coeff, per_token, attention=None
):
    """Reuse the attention statistics for native KL, or build the teacher per causal span."""
    # A single span covers the full causal sequence (CP=1).
    if len(spans) == 1 and _supports_native_indexer_loss(query, q, weights, indices):
        if attention is None:
            with torch.no_grad():
                inputs = _sparse_attention_inputs(query, key, indices)
                _, maximum, total = _sparse_attention_forward(*inputs, scale)
                stats = maximum, total
        else:
            inputs, stats = attention
        return _run_native_indexer_loss(q, k, weights, inputs, stats, scale, coeff, per_token)

    if not _has_sparse_indexer_loss():
        return None
    loss = 0.0
    for segment, prefix in spans:
        ids = indices[:, segment, :prefix]
        teacher = _sparse_teacher_target(query[segment], key[:prefix], ids, scale)
        part = _run_sparse_indexer_loss(
            q[segment], k[:prefix], weights[segment], ids, teacher, coeff, per_token
        )
        if part is None:
            return None
        loss = loss + (part if per_token else part * (ids.size(1) / q.size(0)))
    return loss


def _dsa_absorbed_sparse_attention(
    query,
    key,
    topk_indices,
    softmax_scale,
    v_channels,
    topk_length=None,
    *,
    starts=None,
    ends=None,
    cp_size=1,
):
    """Compute attention from existing global Top-K indices."""
    if not _supports_absorbed_attention_layout(query, key, v_channels):
        return None
    if cp_size > 1:
        if starts is None or ends is None:
            return None
        return _cp_absorbed_sparse_attention(
            query, key, topk_indices, softmax_scale, topk_length, starts, ends, cp_size
        )
    if query.size(0) != key.size(0):
        return None
    topk_indices = _prepare_sparse_indices(query, topk_indices, topk_length, key.size(0))
    if topk_indices is None:
        return None
    inputs = _sparse_attention_inputs(query, key, topk_indices)
    output, _, _ = _NpuSparseAttention.apply(*inputs, softmax_scale)
    return _attention_output_sbhd(output, query)


def _cp_absorbed_sparse_attention(
    query, key, topk_indices, softmax_scale, topk_length, starts, ends, cp_size
):
    rows = query.size(0)
    if (
        key.size(0) != rows * cp_size
        or starts.shape != (rows,)
        or ends.shape != (rows,)
        or starts.device != query.device
        or ends.device != query.device
    ):
        return None
    spans = _causal_spans(starts, ends, key.size(0), cp_size)
    if spans is None:
        return None
    indices = _prepare_sparse_indices(query, topk_indices, topk_length, key.size(0), ends)
    if indices is None:
        return None
    lengths = (indices >= 0).sum(-1)
    if not torch.equal(lengths, ends.clamp_max(indices.size(-1)).expand_as(lengths)):
        return None
    return _cp_sparse_attention(query, key, indices, spans, softmax_scale)
