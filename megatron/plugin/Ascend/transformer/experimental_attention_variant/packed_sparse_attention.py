# Copyright (c) 2026, BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4 packed attention and indexer kernels adapted from TE-FL for Megatron Ascend."""

import math
import os
from dataclasses import dataclass, field
from functools import cache, cached_property
from importlib.util import find_spec

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from megatron.plugin.platform import get_platform


@dataclass(frozen=True)
class DocumentSpans:
    """Keep the host copy on the pack, never on the global kernel cache."""

    tensor: torch.Tensor
    extra: tuple = ()
    descriptors: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    @cached_property
    def _host(self):
        """Copy the optional compressor metadata with the first native attention call."""
        if not self.extra:
            return self.tensor.tolist(), None
        width = self.tensor.size(1)
        records = torch.cat((self.tensor, torch.stack(self.extra, dim=1)), dim=1).tolist()
        return [row[:width] for row in records], [row[width:] for row in records]

    @property
    def rows(self) -> list:
        """Return the original attention rows without any extra columns."""
        return self._host[0]

    @property
    def cached_extra(self) -> list | None:
        """Never trigger an additional device synchronization for optional paths."""
        return vars(self).get("_host", (None, None))[1]


def native_enabled() -> bool:
    """Read the packed CSA switch shared by the indexer, attention and KL kernels."""
    return os.getenv("NVTE_NPU_NATIVE_PACKED_CSA") == "1"


def is_stream_capturing() -> bool:
    """Query graph capture through the selected NPU platform."""
    platform = get_platform()
    return platform.platform_name() == "npu" and platform.is_current_stream_capturing()


@cache
def _require_cann_ops():
    if find_spec("cann_ops_transformer") is None:
        raise RuntimeError("NVTE_NPU_NATIVE_PACKED_CSA=1 requires cann_ops_transformer.")


@cache
def _needs_mla_grad_metadata(device):
    return "Ascend950" in get_platform().get_device_properties(device).name


@cache
def validate_native_ops(device, *, has_indexer, use_loss, sparse_loss, needs_grad):
    """Require only the kernels used by this layer's forward and backward."""
    _require_cann_ops()
    import cann_ops_transformer

    native_ops = []
    if has_indexer:
        native_ops.extend(("lightning_indexer_metadata", "lightning_indexer"))
    if not use_loss or sparse_loss:
        native_ops.extend(("sparse_flash_mla_metadata", "sparse_flash_mla"))
        if needs_grad:
            native_ops.append("sparse_flash_mla_grad")
            if _needs_mla_grad_metadata(device):
                native_ops.append("sparse_flash_mla_grad_metadata")
        if sparse_loss:
            native_ops.extend(
                (
                    "sparse_lightning_indexer_kl_loss_grad_metadata",
                    "sparse_lightning_indexer_kl_loss_grad",
                    "lightning_indexer_kl_loss",
                )
            )
    for name in native_ops:
        if not callable(getattr(cann_ops_transformer, name, None)):
            raise RuntimeError(
                f"NVTE_NPU_NATIVE_PACKED_CSA=1 requires cann_ops_transformer.{name}."
            )


def _use_native(device, layout):
    if device.type != "npu" or layout is None or not native_enabled():
        return False
    _require_cann_ops()
    return True


def _tiles(rows, width, channels):
    step = max(1, (32 << 20) // (4 * max(1, width) * max(1, channels)))
    for start in range(0, rows, step):
        yield slice(start, min(rows, start + step))


def _checkpoint(fn, *args):
    if torch.is_grad_enabled() and any(t.requires_grad for t in args if torch.is_tensor(t)):
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def _gather(keys, indices):
    return keys.index_select(0, indices.clamp_min(0).long().flatten()).reshape(
        *indices.shape, keys.shape[-1]
    )


def _index_scores(q, keys, weights, scale):
    dots = torch.bmm(q.float(), keys.transpose(1, 2)).relu()
    return (dots * weights.reshape(q.shape[0], -1, 1).float()).sum(1) * scale


def _doc_indices(starts, lengths, width, capacity):
    columns = torch.arange(width, device=starts.device)
    indices = starts[:, None] + columns
    return indices.masked_fill((columns >= lengths[:, None]) | (indices >= capacity), -1)


@torch.no_grad()
def indexer_topk(
    q, k, weights, document_layout, max_keys, topk, scale, *, return_scores=False, exchange=None
):
    """Return document-relative indices and optional scores for sparse KL clipping."""
    lengths = document_layout.lengths
    # An agreed exchange is binding. Local native/capture checks must not
    # divert one peer to the eager path after its partner committed to P2P.
    if exchange is not None or _use_native(q.device, document_layout):
        result = _native_packed_csa_indexer(
            q, k, weights, topk, scale, document_layout, return_scores, exchange
        )
        if result is not None:
            selected, scores = result
            return selected.masked_fill((selected < 0) | (selected >= lengths[:, None]), -1), scores
    width = min(max_keys, k.shape[0])
    result = torch.full((q.shape[0], topk), -1, device=q.device, dtype=torch.int32)
    selected_scores = q.new_empty(result.shape, dtype=torch.float32) if return_scores else None
    if width:
        starts = document_layout.starts
        keys = k.float()
        scaled_weights = (weights.float() * scale).to(weights.dtype)
        for rows in _tiles(q.shape[0], width, max(k.shape[-1], q.shape[1])):
            indices = _doc_indices(starts[rows], lengths[rows], width, k.shape[0])
            scores = _index_scores(q[rows], _gather(keys, indices), scaled_weights[rows], 1.0)
            values, selected = scores.masked_fill(indices < 0, -torch.inf).topk(min(topk, width))
            result[rows, : selected.shape[1]] = selected.masked_fill(~values.isfinite(), -1).int()
            if return_scores:
                selected_scores[rows, : values.shape[1]] = values
    return result, selected_scores


def _packed_attention_reference(q, kv, sink, indices, scale):
    selected = _gather(kv, indices)
    scores = torch.bmm(q.float(), selected.transpose(1, 2)) * scale
    scores = scores.masked_fill(indices[:, None, :] < 0, -torch.inf)
    logits = torch.cat((scores, sink.float().view(1, -1, 1).expand(*scores.shape[:2], 1)), dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    return torch.bmm(probs, selected).to(q.dtype).flatten(1), logits


def csa_sparse_attn(
    query, kv, attn_sink, topk_idxs, softmax_scale, *, document_layout=None, build_indices=None
):
    """Run packed attention using document spans or masked physical indices."""
    if _use_native(query.device, document_layout):
        result = _native_packed_csa_attention(query, kv, attn_sink, softmax_scale, document_layout)
        if result is not None:
            return result[0]
    if build_indices is not None:
        topk_idxs = build_indices()[0]
    kv = kv.float()

    def output(q_part, kv, attn_sink, ids):
        return _packed_attention_reference(q_part, kv, attn_sink, ids, softmax_scale)[0]

    chunks = _tiles(query.shape[0], topk_idxs.shape[1], max(kv.shape[-1], query.shape[1]))
    return torch.cat(
        [_checkpoint(output, query[rows], kv, attn_sink, topk_idxs[rows]) for rows in chunks]
    )


def zero_indexer_loss(iq, ik, weights):
    """Keep all three gradient edges without reading or copying the full tensors."""
    return sum(t[:0].sum(dtype=torch.float32) for t in (iq, ik, weights))


def sparse_attention_with_loss(
    q,
    kv,
    sink,
    indices,
    scale,
    iq,
    ik,
    weights,
    compressed_kv,
    loss_keys,
    window,
    index_scale,
    padding,
    *,
    topk_scores=None,
    backward_loss=None,
    document_layout=None,
    build_indices=None,
):
    """Return the eager KL sum or defer it to the native attention backward."""
    if _use_native(q.device, document_layout):
        result = _native_packed_csa_attention(
            q,
            kv,
            sink,
            scale,
            document_layout,
            (iq, ik, weights, index_scale, topk_scores, backward_loss),
        )
        if result is not None:
            return result
    if build_indices is not None:
        indices, _, loss_keys, padding = build_indices()
    sparse = torch.is_tensor(loss_keys)
    width = loss_keys.shape[-1] if sparse else min(loss_keys[2], ik.shape[0])
    kv, ik = kv.float(), ik.float()
    compressed_kv = None if sparse else compressed_kv.float()
    if sparse:
        weights = (weights.float() * index_scale).to(weights.dtype)
        index_scale = 1.0

    def forward_chunk(q, kv, sink, ids, iq, ik, weights, compressed_kv, locations, lengths, padded):
        keys = locations if sparse else _doc_indices(locations, lengths, width, ik.shape[0])
        if padded is not None:
            keys = keys.masked_fill(padded[:, None], -1)
        out, logits = _packed_attention_reference(q, kv, sink, ids, scale)
        valid = keys >= 0
        if not width:
            return out, zero_indexer_loss(iq, ik, weights)
        with torch.no_grad():
            if sparse:
                mass = logits.softmax(-1)[..., :width].sum(1)
            else:
                teacher = torch.bmm(q.float(), _gather(compressed_kv, keys).transpose(1, 2)) * scale
                teacher = teacher.masked_fill(~valid[:, None, :], -torch.inf)
                full = torch.cat((teacher, logits[..., -(window + 1) :]), dim=-1)
                mass = full.softmax(-1)[..., :width].sum(1)
            mass = mass.masked_fill(~valid, 0)
            total = mass.sum(-1, keepdim=True)
            row_valid = total > (1e-10 if sparse else torch.finfo(mass.dtype).tiny)
            target = mass / torch.where(row_valid, total, 1.0)
        score = _index_scores(iq, _gather(ik, keys), weights, index_scale)
        score = score.masked_fill(~valid, -torch.inf)
        row_valid = row_valid & score.amax(-1, keepdim=True).isfinite()
        score = torch.where(row_valid, score, 0.0)
        target = torch.where(row_valid, target, 0.0)
        log_probs = score.log_softmax(-1).masked_fill(~valid, 0.0)
        tiny = torch.finfo(target.dtype).tiny
        forward_log_probs = log_probs.clamp_min(math.log(tiny)) if sparse else log_probs
        loss = (target * (target.clamp_min(tiny).log() - forward_log_probs)).sum()

        grad_target = target if sparse else mass / (total + 1e-10)
        grad_target = torch.where(row_valid & valid, grad_target.clamp_min(math.exp(-100)), 0.0)
        surrogate = -(grad_target * log_probs.clamp_min(-100.0)).sum()
        return out, loss.detach() + (surrogate - surrogate.detach())

    outputs, losses = [], []
    for rows in _tiles(
        q.shape[0],
        max(width, indices.shape[1]),
        max(q.shape[1], kv.shape[-1], iq.shape[1], ik.shape[-1]),
    ):
        out, loss = _checkpoint(
            forward_chunk,
            q[rows],
            kv,
            sink,
            indices[rows],
            iq[rows],
            ik,
            weights[rows],
            compressed_kv,
            loss_keys[rows] if sparse else loss_keys[0][rows],
            None if sparse else loss_keys[1][rows],
            None if padding is None else padding[rows],
        )
        outputs.append(out)
        losses.append(loss)
    return torch.cat(outputs), torch.stack(losses).sum()


def _swap_query_tails(group, peer, *tensors):
    """Exchange only the second half. Applying the same exchange restores row ownership."""
    peer = dist.get_global_rank(group, peer)
    split = tensors[0].size(0) // 2
    outputs = [torch.empty_like(t, memory_format=torch.contiguous_format) for t in tensors]
    sends = [t[split:].contiguous() for t in tensors]
    ops = []
    for send, output in zip(sends, outputs):
        ops.append(dist.P2POp(dist.irecv, output[split:], peer, group))
        ops.append(dist.P2POp(dist.isend, send, peer, group))
    requests = dist.batch_isend_irecv(ops)
    for output, source in zip(outputs, tensors):
        output[:split].copy_(source[:split])
    for request in requests:
        if request.wait() is False:
            raise RuntimeError("CP query-tail transfer failed")
    return outputs


def _supports_indexer(q, k, weights, ratio, topk):
    return (
        not is_stream_capturing()
        and 1 <= ratio <= 128
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.ndim == 3
        and q.size(-1) == 128
        and 1 <= q.size(1) <= 64
        and weights.dtype in (q.dtype, torch.float32)
        and weights.device == q.device
        and k.dtype == q.dtype
        and k.device == q.device
        and (1 <= topk <= 2048 or topk in (3072, 4096, 5120, 6144, 7168, 8192))
    )


def _native_packed_csa_indexer(q, k, weights, topk, scale, layout, return_scores, exchange):
    ratio = layout.ratio
    if exchange is None and not _supports_indexer(q, k, weights, ratio, topk):
        return None
    scaled = (weights.float() * scale).to(weights.dtype)
    if exchange is not None:
        cp_group, peer, spans = exchange
        q, scaled = _swap_query_tails(cp_group, peer, q, scaled)
        ids, scores = _batched_packed_indexer(q, k, scaled, topk, layout, spans, return_scores)
        if return_scores:
            if scores is None:
                scores = q.new_zeros(ids.shape, dtype=torch.float32)
            return _swap_query_tails(cp_group, peer, ids, scores)
        return _swap_query_tails(cp_group, peer, ids)[0], None

    spans = layout.spans
    if any(
        (offset + qe - qs) // ratio > ke - ks
        for qs, qe, ks, ke, offset in spans
        if qe > qs and ke > ks
    ):
        return None
    return _batched_packed_indexer(q, k, scaled, topk, layout, spans, return_scores)


def _row_selection(spans, device):
    if all(left[1] == right[0] for left, right in zip(spans, spans[1:])):
        return slice(spans[0][0], spans[-1][1])
    indices = []
    for start, end in spans:
        indices.extend(range(start, end))
    return torch.tensor(indices, dtype=torch.long, device=device)


def _packed_int32(layout, device, spans, residuals=None):
    """Cache only on this pack, with distinct storage per native argument."""
    descriptors = getattr(layout, "descriptors", None)
    cacheable = (
        descriptors is not None
        and device.type == "npu"
        and get_platform().platform_name() == "npu"
        and not torch.compiler.is_compiling()
        and not torch.is_inference_mode_enabled()
        and not is_stream_capturing()
    )
    if cacheable:
        # Each pack has only the raw and compressed variants. Replace stale
        # entries instead of retaining tensors from other streams or batches.
        key = (len(spans), residuals is not None)
        signature = (
            device,
            get_platform().current_stream(device),
            tuple(tuple(parts) for parts in spans),
            tuple(residuals) if residuals is not None else None,
        )
        hit = descriptors.get(key)
        if hit is not None and hit[0] == signature:
            _, tensors, versions = hit
            if all(t._version == v for t, v in zip(tensors, versions)):
                return tensors

    tensors = tuple(_prefix(parts, device) for parts in spans)
    if residuals is not None:
        tensors += (torch.tensor(residuals, dtype=torch.int32, device=device),)
    if cacheable:
        descriptors[key] = signature, tensors, tuple(t._version for t in tensors)
    return tensors


def _batched_packed_indexer(q, k, weights, topk, layout, spans, return_scores):
    """Run right-aligned compressed causal top-k on all active documents in this CP shard."""
    ratio = layout.ratio
    q_spans, k_spans, residuals = [], [], []
    for qs, qe, ks, ke, offset in spans:
        count, residual = divmod(offset + qe - qs, ratio)
        if qe > qs and ke > ks and count:
            q_spans.append((qs, qe))
            k_spans.append((ks, ks + count))
            residuals.append(residual)
    if not q_spans:
        return q.new_full((q.size(0), topk), -1, dtype=torch.int32), None

    import cann_ops_transformer

    q_rows = _row_selection(q_spans, q.device)
    if len(k_spans) == 1:
        start, end = k_spans[0]
        keys = k[start:end]
    else:
        keys = torch.cat([k[start:end] for start, end in k_spans])
    qc, kc, *rem = _packed_int32(
        layout, q.device, (q_spans, k_spans), residuals if ratio > 1 else None
    )
    options = dict(
        cu_seqlens_q=qc,
        cu_seqlens_k=kc,
        layout_q="TND",
        layout_k="TND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    if ratio > 1:
        options["cmp_residual_k"] = rem[0]
    metadata = cann_ops_transformer.lightning_indexer_metadata(
        q.size(1),
        1,
        q.size(2),
        topk,
        batch_size=len(q_spans),
        max_seqlen_q=max(b - a for a, b in q_spans),
        max_seqlen_k=max(b - a for a, b in k_spans),
        **options,
    )
    selected, scores = cann_ops_transformer.lightning_indexer(
        q[q_rows].contiguous(),
        keys[:, None].contiguous(),
        weights[q_rows].reshape(-1, q.size(1)).float().contiguous(),
        topk,
        metadata=metadata,
        return_value=int(return_scores),
        **options,
    )
    selected = selected[:, 0]
    scores = scores[:, 0] if return_scores else None
    if selected.size(0) == q.size(0):
        return selected, scores
    out = q.new_full((q.size(0), topk), -1, dtype=torch.int32)
    out[q_rows] = selected
    if return_scores:
        full_scores = scores.new_zeros(out.shape)
        full_scores[q_rows] = scores
        scores = full_scores
    return out, scores


class _PackedCSAAttention(torch.autograd.Function):
    """Reuse the MLA backward's detached teacher mass for sparse indexer gradients."""

    @staticmethod
    def forward(
        ctx,
        q,
        raw,
        compressed,
        sink,
        ids,
        options,
        lengths,
        scale,
        iq,
        ik,
        scaled,
        clipped,
        backward_loss,
    ):
        """Run MLA once and save its inputs for the joint backward."""
        import cann_ops_transformer

        inputs = dict(
            ori_kv=raw,
            cmp_kv=compressed,
            cmp_sparse_indices=ids,
            sinks=sink,
            softmax_scale=scale,
            **options,
        )
        meta = cann_ops_transformer.sparse_flash_mla_metadata(
            q.size(1), 1, q.size(2), **lengths, **options
        )
        out, lse = cann_ops_transformer.sparse_flash_mla(
            q, metadata=meta, return_softmax_lse=True, **inputs
        )
        ctx.save_for_backward(q, raw, compressed, sink, ids, out, lse, iq, ik, scaled, clipped)
        ctx.lengths = lengths
        ctx.options = options
        ctx.scale = scale
        ctx.backward_loss = backward_loss
        return out

    @staticmethod
    def backward(ctx, dout):
        """Differentiate attention and the optional indexer objective independently."""
        import cann_ops_transformer

        q, raw, compressed, sink, ids, out, lse, iq, ik, scaled, clipped = ctx.saved_tensors
        grad_metadata = None
        if _needs_mla_grad_metadata(q.device):
            grad_metadata = cann_ops_transformer.sparse_flash_mla_grad_metadata(
                q.size(1), 1, q.size(2), **ctx.lengths, **ctx.options
            )
        dq, dk, dc, ds, *_, mass = cann_ops_transformer.sparse_flash_mla_grad(
            q,
            dout.contiguous(),
            out,
            lse,
            ori_kv=raw,
            cmp_kv=compressed,
            cmp_sparse_indices=ids,
            sinks=sink,
            softmax_scale=ctx.scale,
            metadata=grad_metadata,
            **ctx.options,
        )
        diq = dik = dw = None
        if iq is not None:
            diq, dik, dw = _indexer_backward(
                iq,
                ik,
                scaled,
                ids,
                mass,
                clipped,
                q.size(1),
                ctx.options,
                ctx.lengths,
                ctx.backward_loss,
            )
        return (
            dq,
            dk,
            dc if compressed is not None else None,
            ds,
            None,
            None,
            None,
            None,
            diq,
            dik,
            dw,
            None,
            None,
        )


def _indexer_backward(iq, ik, scaled, ids, mass, clipped, heads, attention, lengths, backward_loss):
    """Log the full KL and exclude only clipped log probabilities from its derivative."""
    import cann_ops_transformer

    options = dict(
        cu_seqlens_q=attention["cu_seqlens_q"],
        cu_seqlens_k=attention["cu_seqlens_cmp_kv"],
        cmp_residual_k=attention["cmp_residual_kv"],
        layout_q="TND",
        layout_k="TND",
        mask_mode=3,
        cmp_ratio=attention["cmp_ratio"],
    )
    meta = cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata(
        iq.size(1),
        1,
        iq.size(-1),
        **options,
        batch_size=lengths["batch_size"],
        max_seqlen_q=lengths["max_seqlen_q"],
        max_seqlen_k=lengths["max_seqlen_cmp_kv"],
        topk=ids.size(-1),
    )
    sums = mass.sum(-1, keepdim=True)
    active = sums * heads > 1e-10
    target = torch.where(active, mass / torch.where(active, sums, 1.0), 0.0)
    dq, dk, dw, prob = cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad(
        iq, ik, scaled, ids, target.masked_fill(clipped, 0.0), metadata=meta, **options
    )
    # CANN adds eps inside log. Offset the student probabilities to preserve log(max(p, tiny)).
    tiny = torch.finfo(target.dtype).tiny
    loss = cann_ops_transformer.lightning_indexer_kl_loss(
        target.squeeze(1), prob.squeeze(1).sub_(tiny).clamp_min_(0), eps=tiny, weight_type="probs"
    )
    grad_loss = backward_loss(loss)
    return dq * grad_loss, dk * grad_loss, dw * grad_loss


def _scatter_rows_(output, rows, values):
    """Write disjoint physical rows of a packed attention output in place."""
    import torch_npu

    scatter = getattr(torch_npu, "npu_scatter_nd_update_", None)
    if scatter is None:
        output[rows] = values
        return output
    return scatter(output, rows.unsqueeze(-1), values)


class _AssemblePackedRows(torch.autograd.Function):
    """Restore disjoint document groups to their physical rows and leave padding zero."""

    @staticmethod
    def forward(ctx, num_rows, selections, *parts):
        """Place each document group into its original query rows."""
        output = parts[0].new_zeros((num_rows, *parts[0].shape[1:]))
        ctx.slices = tuple(rows if isinstance(rows, slice) else None for rows in selections)
        ctx.save_for_backward(*(rows if torch.is_tensor(rows) else None for rows in selections))
        for rows, part in zip(selections, parts):
            if isinstance(rows, slice):
                output[rows].copy_(part)
            else:
                _scatter_rows_(output, rows, part)
        return output

    @staticmethod
    def backward(ctx, grad):
        """Read the same disjoint groups from the output gradient."""
        return (
            None,
            None,
            *(
                grad[span if span is not None else indices]
                for span, indices in zip(ctx.slices, ctx.saved_tensors)
            ),
        )


def _prefix(spans, device):
    sizes = [end - start for start, end in spans]
    return torch.tensor([0, *sizes], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)


class _PaddingOnlyAttention(torch.autograd.Function):
    """Zero local queries still need a dKV edge to the CP gather backward."""

    @staticmethod
    def forward(ctx, q, kv, sink):
        """Keep only the shapes and dtypes required to return zero gradients."""
        ctx.specs = tuple((t.shape, t.dtype) for t in (q, kv, sink))
        return q.new_zeros((q.size(0), q.size(1) * q.size(2)))

    @staticmethod
    def backward(ctx, grad_output):
        """Propagate zero gradients to the active producers."""
        return tuple(
            grad_output.new_zeros(shape, dtype=dtype) if needed else None
            for (shape, dtype), needed in zip(ctx.specs, ctx.needs_input_grad)
        )


def _native_packed_csa_attention(q, kv, sink, scale, layout, indexer_inputs=None):
    segments, compressed_base, window, ratio, mapping, topk = layout
    if (
        is_stream_capturing()
        or q.dtype not in (torch.bfloat16, torch.float16)
        or kv.dtype != q.dtype
        or sink.dtype != torch.float32
        or q.size(-1) != 512
        or q.size(1) not in (1, 2, 4, 8, 16, 32, 64, 128)
        or window != 128
        or ratio not in (0, 1, 4, 128)
        or (ratio == 4 and (topk is None or topk.size(-1) not in (512, 1024)))
        or (ratio == 128 and topk is not None)
    ):
        return None
    if indexer_inputs is not None:
        iq, ik = indexer_inputs[:2]
        if (
            ratio != 4
            or iq.dtype not in (torch.bfloat16, torch.float16)
            or ik.dtype != iq.dtype
            or iq.size(1) not in (8, 16, 32, 64)
            or iq.size(-1) != 128
        ):
            return None
    groups = {False: [], True: []}
    for qs, qe, ks, ke, cs, ce, residual in segments.rows:
        if qs == qe:
            continue
        if ks < 0 or (indexer_inputs is not None and ce > cs and qe - qs > 8192):
            return None
        groups[ce > cs].append(((qs, qe), (ks, ke), (cs, ce), residual))
    if any(len(group) > 256 for group in groups.values()):
        return None

    device = q.device
    selections, parts = [], []
    loss = None
    if indexer_inputs is not None and not groups[True]:
        # No compressed document on this rank. Its K gather still participates in backward.
        loss = zero_indexer_loss(*indexer_inputs[:3])
    if not any(groups.values()):
        return _PaddingOnlyAttention.apply(q, kv, sink), loss

    for has_cmp, docs in groups.items():
        if not docs:
            continue
        qr, kr, cr, residual = zip(*docs)
        rows = _row_selection(qr, device)
        qc, raw_cu, *extra = _packed_int32(
            segments, device, (qr, kr, cr) if has_cmp else (qr, kr), residual if has_cmp else None
        )
        query = q[rows].contiguous()
        raw = kv[_row_selection(kr, device)][:, None].contiguous()
        opts = dict(
            cu_seqlens_q=qc,
            cu_seqlens_ori_kv=raw_cu,
            cmp_ratio=ratio if has_cmp else 1,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=window - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
        )
        lengths = dict(
            batch_size=len(docs),
            max_seqlen_q=max(b - a for a, b in qr),
            max_seqlen_ori_kv=max(b - a for a, b in kr),
            has_ori_kv=True,
            has_cmp_kv=has_cmp,
            cmp_topk=topk.size(-1) if has_cmp and topk is not None else 0,
        )
        compressed = ids = None
        if has_cmp:
            idx = mapping[_row_selection(cr, device)].long()
            compressed = kv.index_select(0, idx + compressed_base)[:, None]
            cmp_cu, rem = extra
            opts.update(cu_seqlens_cmp_kv=cmp_cu, cmp_residual_kv=rem)
            lengths["max_seqlen_cmp_kv"] = max(b - a for a, b in cr)
            if topk is not None:
                ids = topk[rows][:, None].int().contiguous()
        iq = ik = scaled = clipped = backward_loss = None
        if has_cmp and indexer_inputs is not None:
            iq, ik, weights, index_scale, scores, backward_loss = indexer_inputs
            if scores is None or backward_loss is None:
                return None
            iq = iq[rows].contiguous()
            ik = ik.index_select(0, idx)[:, None]
            scaled = (weights[rows].float() * index_scale).to(weights.dtype).float()
            # Probabilities can underflow before the reference log-gradient cutoff of -100.
            logits = scores[rows, None].masked_fill(ids < 0, -torch.inf)
            clipped = logits.log_softmax(-1) < -100.0
        out = _PackedCSAAttention.apply(
            query,
            raw,
            compressed,
            sink,
            ids,
            opts,
            lengths,
            scale,
            iq,
            ik,
            scaled,
            clipped,
            backward_loss,
        )
        selections.append(rows)
        parts.append(out)
    if len(parts) == 1 and isinstance(selections[0], slice) and parts[0].size(0) == q.size(0):
        output = parts[0]
    else:
        output = _AssemblePackedRows.apply(q.size(0), selections, *parts)
    return output.flatten(1), loss
