# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Ascend operator bindings for DeepSeek V4 packed attention."""

import os
from functools import lru_cache, partial
from inspect import signature
from typing import Callable

import torch

from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    packed_layout,
)

uses_document_layout = True


def get_packed_csa_backend(device):
    if device is None or device.type != "npu":
        return cp_utils.get_packed_csa_backend.__wrapped__(device)
    from megatron.plugin.Ascend.transformer.experimental_attention_variant import csa

    return csa


def is_packed_dsa_kernel_backend(config) -> bool:
    """Recognize the explicit THD Indexer backend. SBHD retains its existing path."""
    if config.dsa_kernel_backend != "npu":
        return False
    if os.environ.get("MG_FL_PREFER", "npu").strip().lower() != "npu":
        return False
    if config.experimental_attention_variant != "dsv4_hybrid":
        raise ValueError("dsa_kernel_backend='npu' supports the packed DeepSeek V4 indexer only.")
    return True


def get_packed_dsa_indexer(config) -> Callable:
    """Bind the model's fusion choice to the Ascend DSA indexer only."""
    if config is None:
        return indexer_topk
    return partial(indexer_topk, use_native=_use_native_dsa_indexer(config))


def get_packed_dsa_loss(config) -> Callable:
    """Bind the model's fusion choice to the packed Indexer loss."""
    if config is None:
        return attention_with_loss
    return partial(attention_with_loss, use_indexer_kl=_use_native_dsa_indexer(config))


def _use_native_dsa_indexer(config) -> bool | None:
    if getattr(config, "dsa_kernel_backend", None) != "npu":
        return None
    return (
        config.apply_dsa_kernel_fusion
        and config.attention_backend not in (AttnBackend.unfused, "unfused")
    )


def _manager():
    from transformer_engine.plugin.core.manager import get_default_manager

    return get_default_manager()


@lru_cache(maxsize=16)
def _accepts_indexer_option(implementation, keyword):
    return keyword in signature(implementation).parameters


def _indexer_options(manager, op, layout, keyword, enabled):
    if enabled is None:
        return {"document_layout": layout}
    if _accepts_indexer_option(manager.resolve(op), keyword):
        return {"document_layout": layout, keyword: enabled}
    if enabled:
        raise RuntimeError(
            f"DSA Indexer fusion requires a TransformerEngine-FL implementation of "
            f"'{op}' with '{keyword}'. Update TransformerEngine-FL or disable DSA fusion."
        )
    # Old TE-FL uses the document layout only to opt in to the native provider.
    return {"document_layout": None}


def validate_backend(config, attention):
    # Standalone metadata validation has no module-specific dependencies.
    if attention is None:
        return
    use_indexer = getattr(attention, "indexer", None) is not None
    use_loss = (
        use_indexer
        and attention.training
        and torch.is_grad_enabled()
        and (config.dsa_indexer_loss_coeff or 0.0) > 0
    )
    ops = ["packed_csa_attention_with_loss" if use_loss else "packed_csa_attention"]
    if use_indexer:
        ops.extend(("packed_csa_indexer_topk", "hadamard_transform"))
    if config.apply_rope_fusion:
        ops.append("mla_interleaved_rope")
    manager = _manager()
    for op in ops:
        try:
            manager.resolve(op)
        except RuntimeError as error:
            raise RuntimeError(f"Packed DSv4 requires TE-FL operator '{op}' on Ascend.") from error
    if use_indexer and _use_native_dsa_indexer(config):
        _indexer_options(manager, "packed_csa_indexer_topk", None, "use_native", True)
        if use_loss and config.dsa_indexer_use_sparse_loss:
            _indexer_options(manager, "packed_csa_attention_with_loss", None, "use_indexer_kl", True)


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
    use_native=None,
):
    starts, lengths = _key_ranges(cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, q.size(0), ratio)
    manager = _manager()
    layout = (cu_seqlens_q, cu_seqlens_kv, q_causal_offsets, ratio)
    options = _indexer_options(manager, "packed_csa_indexer_topk", layout, "use_native", use_native)
    indices = manager.call(
        "packed_csa_indexer_topk",
        q,
        k,
        weights,
        starts,
        lengths,
        max_seqlen_kv,
        topk,
        indexer_softmax_scale,
        **options,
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
    *,
    use_indexer_kl=None,
):
    """Use gather autograd instead of the default backend's deferred RS inputs."""
    keys = indexer_topk_idxs
    if not sparse_loss:
        starts, lengths = _key_ranges(*indexer_layout, query.size(0), ratio)
        keys = (starts, lengths, max_seqlen_q // ratio)
    manager = _manager()
    options = _indexer_options(
        manager, "packed_csa_attention_with_loss", document_layout if sparse_loss else None,
        "use_indexer_kl", use_indexer_kl if sparse_loss else None,
    )
    output, loss = manager.call(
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
        **options,
    )
    return output, loss * loss_coeff / loss_divisor
