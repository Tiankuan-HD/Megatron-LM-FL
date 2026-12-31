# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack-local Ascend metadata. Never retain activations, loss edges or per-layer Top-K."""

import hashlib
import struct
from dataclasses import dataclass, field
from functools import cached_property, partial

import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    packed_layout,
)

from . import packed_sparse_attention as kernels


@dataclass(frozen=True)
class IndexerLayout:
    """Causal ranges shared by all indexers with the same CP shard and compression ratio."""

    cu_q: torch.Tensor
    cu_k: torch.Tensor
    offsets: torch.Tensor | None
    rows: int
    ratio: int
    descriptors: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    @cached_property
    def lengths(self):
        return packed_layout.build_seq_lens(
            self.cu_q, self.cu_k, self.rows, self.ratio, self.offsets
        )

    @cached_property
    def starts(self):
        row = torch.arange(self.rows, device=self.cu_q.device, dtype=self.cu_q.dtype)
        docs = torch.bucketize(row, self.cu_q, right=True) - 1
        return self.cu_k[docs]

    @cached_property
    def spans(self):
        """Materialize host descriptors only after the native eligibility checks."""
        offsets = self.offsets
        if offsets is None:
            offsets = torch.zeros_like(self.cu_q[:-1])
        return torch.stack(
            (self.cu_q[:-1], self.cu_q[1:], self.cu_k[:-1], self.cu_k[1:], offsets), dim=1
        ).tolist()


@dataclass(frozen=True)
class _GatherPlan:
    """A static gather map derived from the actual Core compactor, including the CP halo."""

    local_ids: torch.Tensor
    halo_ids: torch.Tensor | None
    use_halo: torch.Tensor | None
    valid: torch.Tensor
    metadata: tuple

    @classmethod
    def build(cls, cu, start, cp_size, ratio, rows, halo):
        # Compact signed row IDs instead of activations once. Negative IDs identify
        # boundary rows. Core zero-fills invalid groups, so use its group IDs to
        # distinguish padding from a real read of local row zero.
        ids = torch.arange(-halo, rows, device=cu.device, dtype=torch.long)
        source, *metadata = cp_utils.prepare_cp_compressor_input(
            ids[halo:], ids[:halo], cu, start, cp_size, ratio
        )
        return cls(
            source.clamp(0, rows - 1),
            (source + halo).clamp(0, halo - 1) if halo else None,
            source < 0 if halo else None,
            (metadata[0] >= 0).repeat_interleave(ratio),
            tuple(metadata),
        )

    def gather(self, hidden, boundary):
        shape = (-1,) + (1,) * (hidden.ndim - 1)
        values = hidden.index_select(0, self.local_ids)
        if self.halo_ids is not None:
            left = boundary.index_select(0, self.halo_ids)
            values = torch.where(self.use_halo.view(shape), left, values)
        return values * self.valid.view(shape), *self.metadata


def get_packed_layout(params: PackedSeqParams, global_start, rows, cp_size, halo, window, ratio):
    """Keep host-side spans and versioned caches out of compilation and capture."""
    cu, padded = params.cu_seqlens_q, params.cu_seqlens_q_padded
    if (
        not kernels.native_enabled()
        or cu.device.type != "npu"
        or torch.compiler.is_compiling()
        or kernels.is_stream_capturing()
    ):
        return None

    geometry = (global_start, rows, cp_size, halo, window, ratio)
    if (
        torch.is_inference_mode_enabled()
        or cu.is_inference()
        or (padded is not None and padded.is_inference())
    ):
        return _PackedLayout(cu, padded, None, *geometry)

    layouts = vars(params).setdefault("_ascend_csa_layouts", {})
    layout = layouts.get(geometry)
    versions = (cu._version, padded._version if padded is not None else None)
    if (
        layout is None
        or layout.cu is not cu
        or layout.padded is not padded
        or layout.versions != versions
    ):
        layout = _PackedLayout(cu, padded, versions, *geometry)
        layouts[geometry] = layout
    return layout


def _covered_prefix(starts, limits, mapping, capacity):
    """Verify every physical row reachable by a nonnegative, causally valid ID."""
    # Widen INT32 arithmetic. Bound each operand as well as the result so
    # even malformed INT64 metadata cannot wrap and validate an invalid range.
    end = (starts.long() + limits.long().clamp_min(0)).amax()
    logical = torch.arange(mapping.numel(), device=mapping.device, dtype=torch.int32)
    valid = (mapping >= 0) & (mapping < capacity)
    bounds = (starts >= 0) & (starts <= mapping.numel()) & (limits <= mapping.numel())
    return bounds.all() & (end <= mapping.numel()) & (valid | (logical >= end)).all()


def _pack_valid(layout, topk, mapping, capacity):
    stamp = layout._coverage
    extra = layout.segments.cached_extra
    if (
        stamp is None
        or not extra
        or not extra[0][-1]
        or type(capacity) is not int
        or capacity != stamp[0]
        or topk.ndim != 2
        or topk.size(0) != layout.rows
        or topk.dtype not in (torch.int32, torch.int64)
        or topk.device != mapping.device
        or any(
            t is not old or t._version != version
            for t, (old, version) in zip((mapping, layout.starts, layout.limits), stamp[1])
        )
    ):
        return False
    return True


def _compressor_slices(docs, start, rows, ratio, halo, capacity, coeff):
    """Lower Core's visible physical groups into contiguous halo and local slices."""
    # The compressor pools coeff groups per token. The exchange may carry a
    # wider attention window, so it is not the compression halo.
    prefix = [docs[0][0], *(row[1] for row in docs)]
    if prefix[0] != 0 or any(begin != doc[0] or begin > doc[1] for begin, doc in zip(prefix, docs)):
        return None
    cu = torch.tensor(prefix, dtype=torch.long, device="cpu")
    first, counts = packed_layout._visible_groups(cu, start, start + rows, ratio, coeff * ratio)
    used = 0
    ranges = []
    for begin, offset, count in zip(prefix, first.tolist(), counts.tolist()):
        if not count:
            continue
        lo = begin + offset * ratio - start
        hi = lo + count * ratio
        if lo < -halo or hi > rows or (ranges and lo < ranges[-1][1]):
            return None
        used += hi - lo
        if ranges and lo == ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], hi)
        else:
            ranges.append((lo, hi))
    if not 0 < used <= capacity:
        return None
    # Keep a zero-length autograd edge to the exchange on ranks without a halo read.
    lo, hi = ranges[0]
    left = slice(halo + lo, halo + min(hi, 0)) if lo < 0 else slice(0, 0)
    local = tuple(slice(max(lo, 0), hi) for lo, hi in ranges if hi > 0)
    return left, local, capacity - used


def _gather_slices(hidden, boundary, slices):
    left, local, padding = slices
    # Core omits the boundary edge entirely for CP1 with a zero-length halo.
    parts = [boundary[left]] if boundary.size(0) else []
    for span in local:
        parts.append(hidden if span.start == 0 and span.stop == hidden.size(0) else hidden[span])
    if padding:
        # The old plan maps invalid source IDs to local row zero, then multiplies by False.
        parts.append(hidden[:1].expand(padding, *hidden.shape[1:]) * False)
    elif not local:
        parts.append(hidden[:0])
    return torch.cat(parts, dim=0)


class _PackedLayout:
    """Static geometry and row ownership of one packed microbatch on this rank."""

    def __init__(self, cu, padded, versions, start, rows, cp_size, halo, window, ratio):
        self.cu, self.padded, self.versions = cu, padded, versions
        self.start, self.rows, self.cp_size, self.halo = start, rows, cp_size, halo
        self.window, self.ratio = window, ratio
        self.segments = None
        self._slices = None
        self.starts = self.limits = None
        self.indexer = None
        self._exchange = None

    @cached_property
    def compressor(self):
        cu = self.cu if self.padded is None else self.padded
        return _GatherPlan.build(cu, self.start, self.cp_size, self.ratio, self.rows, self.halo)

    def gather_compressor(
        self, hidden: torch.Tensor, boundary: torch.Tensor, compressor
    ) -> tuple:
        """Use the native plan until physical spans are available on the host."""
        plan = self.compressor
        docs = self.segments.cached_extra if self.segments is not None else None
        coeff = getattr(compressor, "coff", None)
        if (
            not docs
            or type(coeff) is not int
            # prepare_cp_compressor_input uses an 8-row halo for ratio 4,
            # and exactly one group otherwise. A custom compressor may differ.
            or coeff != (2 if self.ratio == 4 else 1)
            or getattr(compressor, "compress_ratio", None) != self.ratio
            or hidden.size(0) != self.rows
            or boundary.shape != (self.halo, *hidden.shape[1:])
            or boundary.dtype != hidden.dtype
            or boundary.device != hidden.device
        ):
            return plan.gather(hidden, boundary)
        if self._slices is None or self._slices[0] != coeff:
            self._slices = coeff, _compressor_slices(
                docs, self.start, self.rows, self.ratio, self.halo, plan.local_ids.numel(), coeff
            )
        if self._slices[1] is None:
            return plan.gather(hidden, boundary)
        result = _gather_slices(hidden, boundary, self._slices[1])
        return result, *plan.metadata

    def indexer_exchange(self, cu, compressed, topk):
        """Pair complementary query halves using the pack's global document boundaries."""
        if not self.rows or self.rows % 2:
            return None
        rank = self.start // self.rows
        peer = self.cp_size - 1 - rank
        if peer == rank:
            return None
        # Cache the geometry only. A peer may decline the exchange on any call,
        # and another layer sharing this pack can have a different Top-K.
        if self.versions is None:
            geometry = self._plan_exchange(cu, compressed, rank, peer)
        else:
            key = (cu._version, compressed._version)
            hit = self._exchange
            if hit is None or hit[0] != key or hit[1] is not cu or hit[2] is not compressed:
                self._exchange = (
                    key,
                    cu,
                    compressed,
                    self._plan_exchange(cu, compressed, rank, peer),
                )
            geometry = self._exchange[3]
        if geometry is None or geometry[0] <= 2 * topk:
            return None
        return peer, geometry[1], geometry[2]

    def _plan_exchange(self, cu, compressed, rank, peer):
        boundaries = torch.stack((cu, compressed), dim=1).tolist()
        documents = list(zip(boundaries, boundaries[1:]))
        if any((end - start) // self.ratio > ke - ks for (start, ks), (end, ke) in documents):
            return None
        half = self.rows // 2

        def spans(owner, offset):
            start = owner * self.rows + offset
            parts = []
            for (begin, ks), (end, ke) in documents:
                lo, hi = max(start, begin), min(start + half, end)
                if lo < hi:
                    parts.append((lo - start + offset, hi - start + offset, ks, ke, lo - begin))
            return parts

        def work(parts):
            # Integrate the compressed causal prefix over each query span.
            return sum((end - start) * (2 * pos + end - start) for start, end, _, _, pos in parts)

        front, back = spans(rank, 0), spans(rank, half)
        other_front, other_back = spans(peer, 0), spans(peer, half)
        local_front, local_back = work(front), work(back)
        peer_front, peer_back = work(other_front), work(other_back)
        before = max(local_front + local_back, peer_front + peer_back)
        after = max(local_front + peer_back, peer_front + local_back)
        # Two transfers pay off only for sufficiently skewed prefixes. Both peers
        # estimate the same saving in compressed keys per query from the global pack.
        saved_per_query = (before - after) / (2 * self.ratio * self.rows)
        # Compare global boundaries, not the different local halves. They are
        # already on the host, and this signature is cached with the spans.
        signature = hashlib.blake2b(repr(boundaries).encode(), digest_size=8).digest()
        return saved_per_query, front + other_back, struct.unpack("<ii", signature)

    def _prepare_spans(self, cu, real, compressed, has_topk, mapping=None, capacity=None):
        lengths = (cu if real is None else real).diff()
        row = torch.arange(self.start, self.start + self.rows, device=cu.device, dtype=torch.int32)
        doc = (torch.bucketize(row, cu, right=True) - 1).clamp_max(cu.numel() - 2)
        begin = cu[doc]
        valid = (row >= begin) & (row < cu[doc + 1]) & (row - begin < lengths[doc])
        first_key = torch.maximum(row - self.window + 1, begin) - self.start + self.halo
        q_start = (cu[:-1] - self.start).clamp(0, self.rows)
        q_end = (cu[:-1] + lengths - self.start).clamp(0, self.rows)
        raw_start = torch.where(valid, first_key, -1)[q_start.clamp_max(self.rows - 1).long()]
        raw_end = q_end + self.halo
        if compressed is None:
            cmp_start = cmp_end = residual = torch.zeros_like(q_start)
        else:
            cmp_start = compressed[:-1]
            prefix = (self.start + q_end - cu[:-1]).clamp_min(0)
            cmp_end = cmp_start + prefix // self.ratio
            residual = prefix % self.ratio
        columns = (q_start, q_end, raw_start, raw_end, cmp_start, cmp_end, residual)
        if has_topk:
            visible = (row - begin + 1) // self.ratio
            count = compressed.diff()[doc]
            self.starts = compressed[doc, None]
            self.limits = torch.where(valid, torch.minimum(visible, count), 0)[:, None]

        self._coverage = self._slices = None
        # Only reusable compressor layouts need physical bounds. Transfer them
        # and the optional coverage proof together with the first attention rows.
        reusable = self.versions is not None and compressed is not None and self.ratio > 1
        extra = (cu[:-1], cu[1:]) if reusable else ()
        if (
            reusable
            and has_topk
            and type(capacity) is int
            and 0 < capacity <= torch.iinfo(torch.int32).max
            and isinstance(mapping, torch.Tensor)
            and mapping.ndim == 1
            and 0 < mapping.numel() <= torch.iinfo(torch.int32).max
            and mapping.device == cu.device
            and all(
                t.dtype in (torch.int32, torch.int64) and not t.is_inference()
                for t in (mapping, self.starts, self.limits)
            )
            and self.rows > 0
        ):
            ok = _covered_prefix(self.starts, self.limits, mapping, capacity)
            extra += (ok.to(cu.dtype).expand_as(q_start),)
            versions = tuple((t, t._version) for t in (mapping, self.starts, self.limits))
            self._coverage = capacity, versions
        self.segments = kernels.DocumentSpans(torch.stack(columns, dim=1), extra)

    def document_layout(
        self,
        cu_seqlens,
        cu_seqlens_unpadded,
        cu_seqlens_compressed,
        seq_to_rank_row,
        compressed_topk,
        compressed_rows,
    ):
        """Mask this layer's Top-K against the pack's causal and physical row limits."""
        topk, mapping = compressed_topk, seq_to_rank_row
        if self.segments is None or (topk is not None and self.limits is None):
            self._prepare_spans(
                cu_seqlens,
                cu_seqlens_unpadded,
                cu_seqlens_compressed,
                topk is not None,
                mapping,
                compressed_rows,
            )
        if topk is not None:
            if _pack_valid(self, topk, mapping, compressed_rows):
                topk = topk.masked_fill((topk < 0) | (topk >= self.limits), -1)
            elif mapping.numel():
                logical = topk + self.starts
                physical = mapping[logical.clamp(0, mapping.numel() - 1).long()]
                valid = (topk >= 0) & (topk < self.limits)
                valid = valid & (physical >= 0) & (physical < compressed_rows)
                topk = topk.masked_fill(~valid, -1)
            else:
                topk = torch.full_like(topk, -1)
        return self.segments, self.halo + self.rows, self.window, self.ratio, mapping, topk


def select_indexer_topk(
    indexer,
    q,
    k,
    weights,
    layout,
    cu,
    compressed,
    start,
    ratio,
    max_len,
    *,
    return_scores,
    exchange=None,
):
    """Select keys with the causal ranges for this pack and CP shard."""
    topk = int(indexer.index_topk)
    if not topk or k.size(0) == 0:
        return None, None, None
    if weights.size(0) != q.size(0):
        raise RuntimeError("Packed CSA indexer needs one row of weights per query.")
    ranges = layout.indexer if layout is not None else None
    if ranges is None:
        args = cp_utils.build_cp_indexer_layout(cu, compressed, start, q.size(0), k.size(0))
        ranges = IndexerLayout(*args, q.size(0), ratio)
        if layout is not None:
            layout.indexer = ranges
    if max_len < ratio:
        return q.new_full((q.size(0), topk), -1, dtype=torch.int32), ranges, None
    indices, scores = kernels.indexer_topk(
        q,
        k,
        weights,
        ranges,
        max_len // ratio,
        topk,
        indexer.softmax_scale,
        return_scores=return_scores,
        exchange=exchange,
    )
    return indices, ranges, scores


def prepare_attention_indices(
    layout, cu_seqlens, *geometry, for_indexer_loss, sparse_indexer_loss, **row_mapping
):
    """Defer physical indices until fallback, keeping per-layer Top-K out of the layout cache."""
    build_indices = partial(
        packed_layout.build_attention_indices,
        cu_seqlens,
        *geometry,
        for_indexer_loss=for_indexer_loss,
        **row_mapping,
    )
    if layout is None or (for_indexer_loss and not sparse_indexer_loss):
        return build_indices(), {}
    spans = layout.document_layout(cu_seqlens, **row_mapping)
    return (None, None, None, None), {"document_layout": spans, "build_indices": build_indices}
