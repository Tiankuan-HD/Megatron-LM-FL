# Copyright (c) 2025, BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed CSA numerical regressions adapted from TE-FL for the Ascend backend."""

import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    packed_layout,
)
from megatron.plugin.Ascend.transformer.experimental_attention_variant import csa
from megatron.plugin.Ascend.transformer.experimental_attention_variant import layout as layouts
from megatron.plugin.Ascend.transformer.experimental_attention_variant import (
    packed_sparse_attention as packed,
)

requires_npu = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="NPU not available"
)


@requires_npu
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("sink_level", [0.0, 32.0, 110.0])
def test_packed_csa_teacher_mass_and_masked_gradients(sparse, sink_level):
    device = "npu"
    iq = torch.ones(3, 1, 4, device=device, requires_grad=True)
    ik = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], device=device, requires_grad=True
    )
    w = torch.ones(3, 1, device=device, requires_grad=True)
    kv = torch.zeros(3, 4, device=device)
    q = torch.zeros(3, 1, 4, device=device)
    sink = torch.tensor([sink_level], device=device)
    ids = torch.tensor([[0, 1, 2], [-1, -1, 2], [0, 1, 2]], device=device)
    padding = torch.tensor([False, False, True], device=device)
    keys = (
        ids[:, :2]
        if sparse
        else (
            torch.zeros(3, dtype=torch.int32, device=device),
            torch.tensor([2, 0, 2], device=device),
            2,
        )
    )
    _, loss = packed.sparse_attention_with_loss(
        q, kv, sink, ids, 1.0, iq, ik, w, kv[:2], keys, 1, 1.0, padding
    )
    expected = iq.sum() * 0 + ik.sum() * 0 + w.sum() * 0
    if sink_level == 0 or (not sparse and sink_level == 32):
        logits = (iq[0] @ ik.T) * w[0]
        expected = expected - logits.log_softmax(-1).mean() - torch.log(iq.new_tensor(2.0))
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-6)
    grad_scale = 1.0
    if not sparse:
        mass = 2.0 / (3.0 + math.exp(sink_level))
        grad_scale = mass / (mass + 1e-10)
    for actual, wanted in zip(
        torch.autograd.grad(loss, (iq, ik, w)),
        torch.autograd.grad(expected * grad_scale, (iq, ik, w)),
    ):
        torch.testing.assert_close(actual, wanted, rtol=1e-5, atol=1e-6)


@requires_npu
def test_packed_csa_bf16_topk_near_tie(monkeypatch):
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
    device = "npu"
    q = torch.zeros(1, 2, 128, dtype=torch.bfloat16, device=device)
    q[0, 0, 0] = q[0, 1, 1] = 1
    k = torch.zeros(2, 128, dtype=q.dtype, device=device)
    k[0, 0], k[1, 1] = 130 / 128, 129 / 128
    w = q.new_tensor([[1.0, 129 / 128]])
    scale = 128**-0.5
    dots = (q[0].float() @ k.float().T).relu()
    upstream = (dots * (w.float() * scale).to(w.dtype).float().T).sum(0)
    late_scale = (dots * w.float().T).sum(0) * scale
    assert upstream.argmax().item() == 0 and late_scale.argmax().item() == 1
    topk, _ = packed.indexer_topk(
        q,
        k,
        w,
        layouts.IndexerLayout(
            w.new_tensor([0, 1], dtype=torch.int32),
            w.new_tensor([0, 2], dtype=torch.int32),
            w.new_tensor([7], dtype=torch.int32),
            1,
            4,
        ),
        2,
        1,
        scale,
    )
    torch.testing.assert_close(topk.long().flatten(), upstream.argmax().reshape(1))
    values = torch.tensor([[2.0], [8.0]], device=device, requires_grad=True)
    query = torch.zeros(1, 1, 1, device=device)
    sink = torch.zeros(1, device=device)
    out = packed.csa_sparse_attn(query, values, sink, topk, 1.0)
    old = packed.csa_sparse_attn(query, values, sink, late_scale.argmax().reshape(1, 1), 1.0)
    torch.testing.assert_close(out, query.new_tensor([[1.0]]))
    torch.testing.assert_close(old, query.new_tensor([[4.0]]))
    torch.testing.assert_close(
        torch.autograd.grad(out.sum(), values)[0], values.new_tensor([[0.5], [0.0]])
    )
    torch.testing.assert_close(
        torch.autograd.grad(old.sum(), values)[0], values.new_tensor([[0.0], [0.5]])
    )


@requires_npu
@pytest.mark.parametrize("sparse", [True, False])
def test_packed_csa_student_log_probability_clipping(sparse):
    device = "npu"
    iq = torch.ones(1, 1, 4, device=device, requires_grad=True)
    ik = torch.tensor([[0.25, 0.0, 0.0, 0.0], [110.25, 0.0, 0.0, 0.0]], device=device)
    ids = torch.tensor([[0, 1]], device=device)
    q = torch.zeros_like(iq)
    kv = torch.zeros(2, 4, device=device)
    weights = torch.ones(1, 1, device=device)
    keys = ids if sparse else (ids[:, 0], ids[:, 1] + 1, 2)
    _, loss = packed.sparse_attention_with_loss(
        q, kv, q.new_zeros(1), ids, 1.0, iq, ik, weights, kv, keys, 0, 1.0, None
    )
    floor = -math.log(torch.finfo(torch.float32).tiny) if sparse else 110.0
    torch.testing.assert_close(loss, loss.new_tensor(floor / 2 - math.log(2)))
    (grad,) = torch.autograd.grad(loss, iq)
    torch.testing.assert_close(grad, torch.zeros_like(iq), atol=1e-6, rtol=0)


@pytest.mark.parametrize("ratio,with_loss", [(0, False), (128, False), (4, False), (4, True)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("npu", marks=requires_npu)])
def test_packed_csa_padding_only_shard(monkeypatch, ratio, with_loss, device):
    """A CP shard can have physical rows but no logical queries in any document."""
    if device == "cpu":
        if not hasattr(torch, "npu"):
            monkeypatch.setattr(torch, "npu", SimpleNamespace(), raising=False)
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    rows, heads = 4, 8

    def activation(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device=device, dtype=dtype, requires_grad=True)

    q, kv = activation(rows, heads, 512), activation(8, 512)
    sink = activation(heads, dtype=torch.float32)
    inputs = (q, kv, sink)
    # Earlier documents may have compressed keys even on a padding-only rank.
    segments = torch.tensor(
        [[0, 0, -1, 128, 0, 2, 0], [0, 0, -1, 128, 2, 4, 0]], device=device, dtype=torch.int32
    )
    width = 512 if ratio == 4 else 0
    ids = torch.full((rows, 128 + width), -1, device=device, dtype=torch.int32)
    topk = ids[:, :width] if width else None
    layout = (packed.DocumentSpans(segments), rows, 128, ratio, None, topk)
    if with_loss:
        iq, ik, weights = activation(rows, heads, 128), activation(4, 128), activation(rows, heads)
        inputs += (iq, ik, weights)

    def run():
        if with_loss:
            values = packed.sparse_attention_with_loss(
                q,
                kv,
                sink,
                ids,
                512**-0.5,
                iq,
                ik,
                weights,
                kv[rows:].detach(),
                topk,
                128,
                128**-0.5,
                None,
                document_layout=layout,
            )
        else:
            values = (packed.csa_sparse_attn(q, kv, sink, ids, 512**-0.5, document_layout=layout),)
        gradients = torch.autograd.grad(values, inputs, tuple(torch.ones_like(v) for v in values))
        return (*values, *gradients)

    # Use eager reference math as the numerical oracle, without checkpoint recomputation.
    with (
        patch.object(packed, "_use_native", return_value=False),
        patch.object(packed, "_checkpoint", lambda fn, *args: fn(*args)),
    ):
        expected = run()
    with (
        patch.object(packed, "_use_native", return_value=True),
        patch.object(packed, "_tiles", side_effect=AssertionError("padding fell back")),
    ):
        actual = run()
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        assert torch.count_nonzero(result).item() == 0


@requires_npu
def test_packed_csa_missing_native_package(monkeypatch):
    packed._require_cann_ops.cache_clear()
    packed.validate_native_ops.cache_clear()
    monkeypatch.setattr(packed, "find_spec", lambda name: None)
    q = torch.ones((1, 1, 4), device="npu")
    kv = q[:, 0]
    sink = q.new_zeros(1)
    ids = torch.zeros((1, 1), dtype=torch.int32, device=q.device)
    spans = packed.DocumentSpans(ids.new_tensor([[0, 1, 0, 1, 0, 0, 0]]))
    layout = (spans, 1, 128, 0, None, None)

    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
    attention = SimpleNamespace(indexer=None, training=False, config=SimpleNamespace())
    csa.validate_packed_backend(attention.config, q.device, attention)
    expected = packed.csa_sparse_attn(q, kv, sink, ids, 1.0, document_layout=layout)
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    with pytest.raises(RuntimeError, match="requires cann_ops_transformer"):
        packed.csa_sparse_attn(q, kv, sink, ids, 1.0, document_layout=layout)
    torch.testing.assert_close(packed.csa_sparse_attn(q, kv, sink, ids, 1.0), expected)
    with pytest.raises(RuntimeError, match="requires cann_ops_transformer"):
        csa.validate_packed_backend(attention.config, q.device, attention)


@requires_npu
def test_native_packed_csa_sparse_loss_forward_backward(monkeypatch):
    cann_ops = pytest.importorskip("cann_ops_transformer")
    rows, split, ratio, topk, window = 64, 31, 4, 512, 128
    device = torch.device("npu")
    pos = torch.arange(rows, device=device, dtype=torch.int32)
    doc_start = torch.where(pos < split, 0, split)
    cu = pos.new_tensor([0, split, rows])
    first_keys, last_keys = split // ratio, (rows - split) // ratio
    key_count = first_keys + last_keys
    cu_k = pos.new_tensor([0, first_keys, key_count])
    mapping = pos[:key_count].long()
    segments = pos.new_tensor(
        [
            [0, split, 0, split, 0, first_keys, split % ratio],
            [split, rows, split, rows, first_keys, key_count, (rows - split) % ratio],
        ]
    )
    raw = pos[:, None] - torch.arange(window, device=device, dtype=pos.dtype)
    raw = raw.masked_fill(raw < doc_start[:, None], -1)
    torch.manual_seed(734)

    def activation(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=device, requires_grad=True)

    q, kv = activation(rows, 64, 512), activation(rows + key_count, 512)
    sink = torch.randn(64, device=device, requires_grad=True)
    iq = activation(rows, 64, 128)
    ik = activation(key_count, 128)
    weights = activation(rows, 64)
    upstream = torch.randn_like(q).flatten(1)

    def run():
        visible = (pos - doc_start + 1) // ratio
        ranges = layouts.IndexerLayout(cu, cu_k, None, rows, ratio)
        indices, scores = packed.indexer_topk(
            iq, ik, weights, ranges, max(first_keys, last_keys), topk, 128**-0.5, return_scores=True
        )
        tracked = []

        def backward_loss(loss):
            tracked.append(loss)
            return 0.25

        counts = (indices >= 0).sum(-1, dtype=torch.int32)
        torch.testing.assert_close(counts, visible.int())
        assert ((indices == -1) | ((indices >= 0) & (indices < visible[:, None]))).all()
        valid = indices >= 0
        keys = (indices + doc_start[:, None] // ratio).masked_fill(~valid, -1)
        ids = torch.cat(((keys + rows).masked_fill(~valid, -1), raw), dim=1)
        output, loss = packed.sparse_attention_with_loss(
            q,
            kv,
            sink,
            ids,
            512**-0.5,
            iq,
            ik,
            weights,
            kv[rows:].detach(),
            keys,
            window,
            128**-0.5,
            None,
            document_layout=(packed.DocumentSpans(segments), rows, window, ratio, mapping, indices),
            topk_scores=scores,
            backward_loss=backward_loss,
        )
        inputs = (q, kv, sink, iq, ik, weights)
        if packed.native_enabled():
            assert loss is None and not tracked
            cann_ops.sparse_flash_mla_grad.assert_not_called()
            grads = torch.autograd.grad(output, inputs, upstream)
            (loss,) = tracked
        else:
            grads = torch.autograd.grad((output, loss), inputs, (upstream, loss.new_tensor(0.25)))
        return (output, loss, *grads)

    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
    reference = run()
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    packed.validate_native_ops(
        device, has_indexer=True, use_loss=True, sparse_loss=True, needs_grad=True
    )
    kernels = (
        "lightning_indexer",
        "sparse_flash_mla",
        "sparse_flash_mla_grad",
        "sparse_lightning_indexer_kl_loss_grad",
        "lightning_indexer_kl_loss",
    )
    for name in kernels:
        monkeypatch.setattr(cann_ops, name, Mock(name=name, wraps=getattr(cann_ops, name)))
    with patch.object(
        packed, "_packed_attention_reference", side_effect=AssertionError("CSA fell back")
    ):
        actual = run()
    for name in kernels:
        getattr(cann_ops, name).assert_called_once()
    names = ("output", "KL", "dQ", "dKV", "dSink", "dIQ", "dIK", "dW")
    for name, value, expected in zip(names, actual, reference):
        error = (value.float() - expected.float()).norm()
        assert error <= 0.02 * expected.float().norm() + 1e-6, name


@requires_npu
def test_packed_csa_scatter_rows_without_native_symbol(monkeypatch):
    import torch_npu

    monkeypatch.delattr(torch_npu, "npu_scatter_nd_update_", raising=False)
    rows = torch.tensor([2, 0], device="npu")
    values = torch.tensor([[1, 2], [3, 4]], device=rows.device, dtype=torch.bfloat16)
    output = packed._AssemblePackedRows.apply(3, (rows,), values)
    torch.testing.assert_close(output, output.new_tensor([[3, 4], [0, 0], [1, 2]]))


@requires_npu
def test_native_packed_csa_interleaved_group_gradients(monkeypatch):
    pytest.importorskip("cann_ops_transformer")
    torch.manual_seed(891)
    rows, heads, width, window, ratio = 32, 8, 512, 128, 4
    q = torch.randn(rows, heads, width, device="npu", dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(rows + 5, width, device=q.device, dtype=q.dtype, requires_grad=True)
    sink = torch.randn(heads, device=q.device, requires_grad=True)
    segments = [[1, 9, 1, 9, 0, 2, 0], [12, 14, 12, 14, 2, 2, 2], [16, 28, 16, 28, 2, 5, 0]]
    topk = torch.full((rows, 512), -1, dtype=torch.int32, device=q.device)
    ids = topk.new_full((rows, 512 + window), -1)
    for start, end, _, _, key_start, _, _ in segments:
        for position in range(start, end):
            length = position - start + 1
            count = length // ratio
            topk[position, :count] = torch.arange(count, device=q.device)
            ids[position, :count] = topk[position, :count] + rows + key_start
            ids[position, 512 : 512 + length] = torch.arange(
                position, start - 1, -1, device=q.device
            )
    layout = (
        packed.DocumentSpans(topk.new_tensor(segments)),
        rows,
        window,
        ratio,
        torch.arange(5, device=q.device),
        topk,
    )
    upstream = torch.randn_like(q).flatten(1)

    def run():
        out = packed.csa_sparse_attn(q, kv, sink, ids, width**-0.5, document_layout=layout)
        return (out, *torch.autograd.grad(out, (q, kv, sink), upstream))

    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
    expected = run()
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    with patch.object(
        packed, "_packed_attention_reference", side_effect=AssertionError("CSA fell back")
    ):
        actual = run()
    padding = ids.eq(-1).all(dim=1)
    for value, ref in zip(actual, expected):
        assert (value.float() - ref.float()).norm() <= 0.02 * ref.float().norm() + 1e-6
    assert actual[0][padding].count_nonzero() == 0
    assert actual[1][padding].count_nonzero() == 0


@requires_npu
@pytest.mark.parametrize(("ratio", "native_calls"), [(4, 1), (128, 1), (129, 0)])
def test_batched_indexer_clips_cp_key_prefix(monkeypatch, ratio, native_calls):
    cann_ops = pytest.importorskip("cann_ops_transformer")
    device = torch.device("npu")
    cu_q = torch.tensor([0, 0, 6, 8, 17, 17], dtype=torch.int32, device=device)
    cu_k = cu_q.new_tensor([0, 2, 5, 5, 11, 14])
    offset = 2 * ratio - 3
    offsets = cu_q.new_tensor([0, offset, 0, 0, 0])
    lengths = cu_q.new_tensor(
        [(offset + i) // ratio for i in range(1, 7)] + [0, 0] + [i // ratio for i in range(1, 10)]
    )
    torch.manual_seed(531)
    q = torch.randn(17, 8, 128, device=device, dtype=torch.bfloat16)
    k = torch.randn(14, 128, device=device, dtype=q.dtype)
    w = torch.randn(17, 8, device=device, dtype=q.dtype)

    def run():
        ranges = layouts.IndexerLayout(cu_q, cu_k, offsets, q.size(0), ratio)
        indices, _ = packed.indexer_topk(q, k, w, ranges, 6, 1, 128**-0.5)
        counts = (indices >= 0).sum(-1, dtype=torch.int32)
        torch.testing.assert_close(counts, lengths.clamp_max(1))
        return indices

    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
    expected = run()
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    with (
        patch.object(
            cann_ops, "lightning_indexer_metadata", wraps=cann_ops.lightning_indexer_metadata
        ) as metadata,
        patch.object(cann_ops, "lightning_indexer", wraps=cann_ops.lightning_indexer) as indexer,
    ):
        actual = run()
    assert metadata.call_count == indexer.call_count == native_calls
    torch.testing.assert_close(actual, expected)


@requires_npu
@pytest.mark.parametrize("ratio", [4, 128])
def test_packed_layout_reuses_only_static_compressor_rows(monkeypatch, ratio):
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    cu = torch.tensor([0, 37, 37, 215, 512], device="npu", dtype=torch.int32)
    params = PackedSeqParams(cu_seqlens_q=cu)

    def get_layout():
        return layouts.get_packed_layout(params, 256, 256, 2, 128, 128, ratio)

    layout = get_layout()
    with torch.no_grad():
        h = torch.randn(256, 1, 32, device="npu", dtype=torch.bfloat16)
        first = layout.compressor.gather(h, h[:128])
    hidden = torch.randn_like(h, requires_grad=True)
    boundary = torch.randn_like(h[:128], requires_grad=True)
    args = hidden, boundary, cu, 256, 2, ratio
    expected = cp_utils.prepare_cp_compressor_input(*args)
    actual = get_layout().compressor.gather(hidden, boundary)
    assert all(a is b for a, b in zip(first[1:], actual[1:]))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual[0])
    torch.testing.assert_close(
        torch.autograd.grad(actual[0], (hidden, boundary), grad),
        torch.autograd.grad(expected[0], (hidden, boundary), grad),
        rtol=0,
        atol=0,
    )
    cu[3] = 219
    changed = get_layout()
    assert changed is not layout
    torch.testing.assert_close(
        changed.compressor.gather(hidden, boundary),
        cp_utils.prepare_cp_compressor_input(*args),
        rtol=0,
        atol=0,
    )
    params.cu_seqlens_q = cu.clone()
    assert get_layout() is not changed
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
    assert get_layout() is None


@requires_npu
@pytest.mark.parametrize("inference", [False, True])
def test_packed_document_spans_and_per_layer_topk(monkeypatch, inference):
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    with torch.inference_mode(inference):
        cu = torch.tensor([0, 12, 12, 24], device="npu", dtype=torch.int32)
        real = cu.new_tensor([0, 10, 10, 21])
        params = PackedSeqParams(cu_seqlens_q=real, cu_seqlens_q_padded=cu)
        layout = layouts.get_packed_layout(params, 8, 8, 3, 4, 4, 4)
        mapping = cu.new_tensor([0, -1, 2, 4, 7, 6])
        topk = cu.new_tensor([0, 1, 2, -1]).expand(8, -1)
        host_rows = None
        for with_loss, ids in ((False, topk), (True, topk.flip(1))):
            rows = dict(
                compressed_topk=ids,
                cu_seqlens_compressed=cu.new_tensor([0, 3, 3, 6]),
                seq_to_rank_row=mapping,
                for_indexer_loss=with_loss,
                compressed_rows=7,
                cu_seqlens_unpadded=real,
            )
            args = cu, 8, 8, 4, 4, 4, 4
            physical, *_ = packed_layout.build_attention_indices(*args, **rows)
            _, options = layouts.prepare_attention_indices(
                layout, *args, sparse_indexer_loss=True, **rows
            )
            segments, base, _, _, _, local_ids = options["document_layout"]
            if host_rows is None:
                host_rows = segments.rows
            else:
                assert segments.rows is host_rows
            segments = segments.tensor
            assert base == 12
            expected = cu.new_tensor([[0, 2, 1, 6, 0, 2, 2], [4, 8, 8, 12, 3, 4, 0]])
            torch.testing.assert_close(segments[segments[:, 0] < segments[:, 1]], expected)
            compressed_ids = physical[:, :4] if with_loss else physical[:, 4:]
            torch.testing.assert_close(local_ids, ids.masked_fill(compressed_ids < 0, -1))
        if not inference:
            real[1] = 9
        assert layouts.get_packed_layout(params, 8, 8, 3, 4, 4, 4) is not layout


@requires_npu
@pytest.mark.parametrize("with_loss", [False, True])
def test_packed_fallback_materializes_indices_once(monkeypatch, with_loss):
    pytest.importorskip("cann_ops_transformer")
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    cu = torch.tensor([0, 12], device="npu", dtype=torch.int32)
    real, compressed = cu.new_tensor([0, 10]), cu.new_tensor([0, 3])
    mapping, topk = cu.new_tensor([0, 1, 2]), cu.new_tensor([0, 1, 2]).expand(12, -1)
    params = PackedSeqParams(cu_seqlens_q=real, cu_seqlens_q_padded=cu)
    layout = layouts.get_packed_layout(params, 0, 12, 1, 0, 4, 4)
    args = cu, 0, 12, 0, 4, 4, 3
    rows = dict(
        compressed_topk=topk,
        cu_seqlens_compressed=compressed,
        seq_to_rank_row=mapping,
        for_indexer_loss=with_loss,
        compressed_rows=3,
        cu_seqlens_unpadded=real,
    )
    full = packed_layout.build_attention_indices(*args, **rows)
    q = torch.randn(12, 1, 4, device="npu")
    kv = torch.randn(15, 4, device="npu")
    sink = torch.zeros(1, device="npu")
    weights = torch.ones(12, 1, device="npu")

    def run(indices, **options):
        ids, _, keys, padding = indices
        if not with_loss:
            return packed.csa_sparse_attn(q, kv, sink, ids, 0.5, **options)
        return packed.sparse_attention_with_loss(
            q, kv, sink, ids, 0.5, q, kv[-3:], weights, kv[-3:], keys, 4, 0.5, padding, **options
        )

    expected = run(full)
    with patch.object(
        packed_layout, "build_attention_indices", wraps=packed_layout.build_attention_indices
    ) as build:
        indices, options = layouts.prepare_attention_indices(
            layout, *args, sparse_indexer_loss=True, **rows
        )
        build.assert_not_called()
        actual = run(indices, **options)
        build.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    if with_loss:
        dense, options = layouts.prepare_attention_indices(
            layout, *args, sparse_indexer_loss=False, **rows
        )
        assert not options
        torch.testing.assert_close(dense, full)
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
    default = layouts.get_packed_layout(params, 0, 12, 1, 0, 4, 4)
    eager, options = layouts.prepare_attention_indices(
        default, *args, sparse_indexer_loss=True, **rows
    )
    assert not options
    torch.testing.assert_close(eager, full)


@pytest.mark.parametrize("vendor", ["cuda", "musa", "metax", "kunlunxin", "", "npu"])
def test_packed_csa_non_npu_keeps_original_checks(monkeypatch, vendor):
    """Even an ambiguous vendor or explicit NPU preference must respect CPU tensors."""
    from megatron.core.transformer.experimental_attention_variant import csa as core_csa
    from megatron.plugin import decorators

    monkeypatch.setenv("MG_FL_PREFER", vendor)
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    # Resolve the actual lazy registrations afresh, without leaking a vendor into later tests.
    monkeypatch.setattr(decorators, "_plugin_registry", {})
    monkeypatch.setattr(decorators, "_original_impl_cache", set())
    monkeypatch.setattr(decorators, "_plugin_impl_cache", {})
    cu = torch.tensor([0, 4], dtype=torch.int32, device="cpu")
    packed = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=4, max_seqlen_kv=4
    )
    cp = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    cfg = SimpleNamespace(dsa_kernel_backend="none", deterministic_mode=False)
    with pytest.raises(ValueError, match="requires dsa_kernel_backend='cudnn'"):
        cp_utils.validate_packed_inputs(packed, cfg, cp, device=cu.device)
    cfg.dsa_kernel_backend = "cudnn"
    assert cp_utils.validate_packed_inputs(packed, cfg, cp, device=cu.device) is None

    # This error is specific to the original Core implementation.
    layer = SimpleNamespace(pg_collection=SimpleNamespace(cp=cp))
    query = torch.zeros(4, 1, 8, device="cpu")
    with pytest.raises(RuntimeError, match="requires boundary_hidden and boundary_kv"):
        core_csa.CompressedSparseAttention._forward_packed(
            layer, query, query, None, None, None, None, packed
        )


@requires_npu
@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize(
    "ratio,sparse,coeff", [(0, False, 0), (4, True, 0.2), (4, False, 0.2), (128, False, 0)]
)
def test_ascend_packed_cp_matches_reference(monkeypatch, cp_size, ratio, sparse, coeff):
    """Compare full-module native CP to eager CP1, including input and parameter gradients."""
    from copy import copy
    from dataclasses import replace

    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
        DSAIndexerLossLoggingHelper,
    )
    from tests.unit_tests.test_utilities import Utils
    from tests.unit_tests.transformer.experimental_attention_variant import (
        test_dsv4_hybrid_attention as hybrid,
    )
    from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_packed_cp import (
        _CP1,
        _run_attention,
    )

    if not hybrid.HAVE_TE:
        pytest.skip("requires Transformer Engine")
    if Utils.world_size % cp_size:
        pytest.skip(f"requires a multiple of {cp_size} ranks")
    cann_ops = pytest.importorskip("cann_ops_transformer")
    monkeypatch.setenv("MG_FL_PREFER", "npu")
    monkeypatch.setattr(DSAIndexerLossLoggingHelper, "tracker", {})
    monkeypatch.setattr(DSAIndexerLossAutoScaler, "main_loss_backward_scale", None)
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=cp_size
    )
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg = copy(pg)
        ref_pg.cp = _CP1()
        torch.manual_seed(198)
        model_parallel_cuda_manual_seed(198)
        cfg = hybrid._make_config(
            num_layers=1,
            num_attention_heads=8,
            v_head_dim=512,
            qk_pos_emb_head_dim=64,
            q_lora_rank=128,
            csa_compress_ratios=[ratio],
            csa_window_size=128,
            dsa_indexer_n_heads=8,
            dsa_indexer_head_dim=128,
            dsa_indexer_topk=512,
            dsa_indexer_loss_coeff=coeff,
            dsa_indexer_use_sparse_loss=sparse,
            dsa_kernel_backend="none",
            context_parallel_size=cp_size,
            attention_cp_layout="contiguous",
            qk_layernorm=True,
            apply_rope_fusion=False,
            gradient_accumulation_fusion=False,
        )
        model = hybrid._build_attention(cfg, 1, pg).to("npu")
        ref_cfg = replace(cfg, context_parallel_size=1)
        reference = hybrid._build_attention(ref_cfg, 1, ref_pg).to("npu")
        reference.load_state_dict(model.state_dict())
        # Empty document, interior padding and a document crossing the CP cut.
        physical = torch.tensor([0, 133, 133, 512], dtype=torch.int32, device="npu")
        real = physical.new_tensor([0, 129, 129, 499])
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=real,
            cu_seqlens_kv=real,
            cu_seqlens_q_padded=physical,
            cu_seqlens_kv_padded=physical,
            max_seqlen_q=379,
            max_seqlen_kv=379,
        )
        whole = torch.randn(512, 1, cfg.hidden_size, dtype=torch.bfloat16, device="npu")
        grad = torch.randn_like(whole)
        count = whole.size(0) // cp_size
        rows = slice(pg.cp.rank() * count, (pg.cp.rank() + 1) * count)
        monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "0")
        expected = _run_attention(reference, whole, grad, packed)
        required = ["lightning_indexer"] if ratio == 4 else []
        if not coeff or sparse:
            required.extend(("sparse_flash_mla", "sparse_flash_mla_grad"))
        if sparse:
            required.extend(("sparse_lightning_indexer_kl_loss_grad", "lightning_indexer_kl_loss"))
        for name in required:
            monkeypatch.setattr(cann_ops, name, Mock(wraps=getattr(cann_ops, name)))
        monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
        actual = _run_attention(model, whole[rows], grad[rows], packed, cp_group=pg.cp)
        for name in required:
            getattr(cann_ops, name).assert_called()
        assert actual.keys() == expected.keys()
        for name, value in actual.items():
            target = expected[name] if name.startswith("param:") else expected[name][rows]
            assert value.shape == target.shape and value.dtype == target.dtype, name
            delta = (value.float() - target.float()).norm()
            assert delta <= 0.02 * target.float().norm() + 1e-6, name
    finally:
        Utils.destroy_model_parallel()


def test_indexer_exchange_cache_tracks_topk_and_metadata():
    cu = torch.tensor([0, 8192], dtype=torch.int32, device="cpu")
    compressed = cu // 4
    layout = layouts._PackedLayout(cu, None, (0, None), 0, 4096, 2, 128, 128, 4)
    with patch.object(layout, "_plan_exchange", wraps=layout._plan_exchange) as plan:
        assert layout.indexer_exchange(cu, compressed, 512) is None
        assert layout.indexer_exchange(cu, compressed, 512) is None
        assert plan.call_count == 1
        assert layout.indexer_exchange(cu, compressed, 128)[0] == 1
        assert layout.indexer_exchange(cu, compressed, 128)[0] == 1
        assert layout.indexer_exchange(cu, compressed, 512) is None
        assert plan.call_count == 1  # A different Top-K needs no additional device read.
        compressed[-1] -= 1
        assert layout.indexer_exchange(cu, compressed, 128) is None
        assert layout.indexer_exchange(cu, cu // 4, 128)[0] == 1
        assert plan.call_count == 3


def test_indexer_ranges_do_not_reuse_a_previous_exchange():
    q = torch.empty(8, 1, 128, dtype=torch.bfloat16, device="cpu")
    cu = torch.tensor([0, 16], dtype=torch.int32, device="cpu")
    layout = layouts._PackedLayout(cu, None, (0, None), 0, 8, 2, 128, 128, 4)
    indexer = SimpleNamespace(index_topk=1, softmax_scale=1.0)
    args = indexer, q, q[:4, 0], q[..., 0], layout, cu, cu // 4, 0, 4, 16
    exchange = (object(), 1, [])
    with patch.object(packed, "indexer_topk", return_value=(None, None)) as topk:
        _, first, _ = layouts.select_indexer_topk(*args, return_scores=False, exchange=exchange)
        _, second, _ = layouts.select_indexer_topk(*args, return_scores=True, exchange=None)
    assert first is second is layout.indexer
    assert [call.kwargs["exchange"] for call in topk.call_args_list] == [exchange, None]


@pytest.mark.parametrize(
    "case",
    [
        "both",
        "one",
        "capture",
        "dtype",
        "topk",
        "scores",
        "missing",
        "separate",
        "boundaries",
        "grad_mode",
    ],
)
def test_cp_indexer_vote_matches_only_compatible_peers(monkeypatch, case):
    """Simulate five ranks including an unpaired center and an independent second pair."""
    size = 5
    votes = []
    k = torch.zeros(2, 128, dtype=torch.bfloat16, device="cpu")
    q = k.view(2, 1, 128)
    weights = q[..., 0]
    monkeypatch.setattr(packed, "_use_native", lambda *args: True)

    def run(rank, reduce):
        group = SimpleNamespace(size=lambda: size, rank=lambda: rank)
        peer = size - 1 - rank
        layout = SimpleNamespace(rows=2, ratio=4)
        exchange = (peer, [], (12, 34)) if rank != peer else None
        kv, w, topk, defer = k, weights, 128, True
        if rank == 0:
            if case == "one":
                exchange = None
            elif case == "missing":
                layout = exchange = None
            elif case == "separate":
                kv = k.float()
            elif case == "boundaries":
                exchange = (peer, [], (12, 35))
            elif case == "dtype":
                w = weights.float()
            elif case == "topk":
                topk = 64
            elif case in ("scores", "grad_mode"):
                defer = False
        with (
            torch.set_grad_enabled(not (rank == 0 and case == "grad_mode")),
            patch.object(csa.dist, "all_reduce", side_effect=reduce) as vote,
            patch.object(
                packed, "is_stream_capturing", return_value=rank == 0 and case == "capture"
            ),
        ):
            result = csa._agree_gather(group, layout, k, kv, defer, exchange, (q, w), topk)
            assert vote.call_count == 1
            assert vote.call_args.kwargs == {"op": csa.dist.ReduceOp.MIN, "group": group}
        return result

    for rank in range(size):
        run(rank, lambda vote, **kw: votes.append(vote))
    minimum = torch.stack(votes).amin(dim=0)
    for rank in range(size):
        if case == "grad_mode":
            with pytest.raises(RuntimeError, match="gradient mode"):
                run(rank, lambda vote, **kw: vote.copy_(minimum))
            continue
        layout, pair, overlap, exchange = run(rank, lambda vote, **kw: vote.copy_(minimum))
        assert (layout is None) == (case == "missing")
        assert pair == (case not in ("missing", "separate", "scores"))
        assert overlap == (case not in ("missing", "scores"))
        accepted = rank in (1, 3) and case != "missing"
        accepted |= rank in (0, 4) and case in ("both", "separate")
        assert (exchange is not None) == accepted
        if accepted:
            assert exchange[0].rank() == rank and exchange[1] == size - 1 - rank


def test_cp_indexer_committed_exchange_does_not_recheck_or_retry():
    q = torch.ones(2, 1, 128, device="cpu", dtype=torch.bfloat16)
    cu = torch.tensor([0, 2], dtype=torch.int32, device="cpu")
    ranges = layouts.IndexerLayout(cu, cu, None, 2, 1)
    with (
        patch.object(packed, "_use_native", side_effect=AssertionError),
        patch.object(packed, "is_stream_capturing", side_effect=AssertionError),
        patch.object(
            packed, "_swap_query_tails", side_effect=RuntimeError("transport failed")
        ) as swap,
        patch.object(packed, "_tiles", side_effect=AssertionError),
        pytest.raises(RuntimeError, match="transport failed"),
    ):
        packed.indexer_topk(q, q[:, 0], q[..., 0], ranges, 2, 1, 1.0, exchange=(object(), 1, []))
    assert swap.call_count == 1


@requires_npu
def test_ascend_packed_cp_indexer_exchange(monkeypatch):
    """Exchange queries across a CP cut and restore local Top-K IDs and scores."""
    import torch.distributed as dist

    from megatron.core.process_groups_config import ProcessGroupCollection
    from tests.unit_tests.test_utilities import Utils

    if Utils.world_size % 2:
        pytest.skip("requires an even number of ranks")
    pytest.importorskip("cann_ops_transformer")
    monkeypatch.setenv("NVTE_NPU_NATIVE_PACKED_CSA", "1")
    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        group = ProcessGroupCollection.use_mpu_process_groups().cp
        rows, ratio, topk = 4096, 4, 128
        start = group.rank() * rows
        cu = torch.tensor([0, 13, 13, 8192], device="npu", dtype=torch.int32)
        compressed = cu.new_tensor([0, 3, 3, 2047])
        layout = layouts._PackedLayout(cu, None, None, start, rows, 2, 128, 128, ratio)
        assert layout.indexer_exchange(cu, compressed, 512) is None
        exchange = layout.indexer_exchange(cu, compressed, topk)
        assert exchange[0] == 1 - group.rank()
        q = torch.zeros(rows, 8, 128, dtype=torch.bfloat16, device="npu")
        q[:, 0, 0] = 128
        q[:, 0, 1] = 1
        weights = q.new_full((rows, 8), group.rank() + 1)
        k = q.new_zeros((2048, 128))
        ids = torch.arange(k.size(0), device=q.device)
        k[:, 0], k[:, 1] = ids // 128, ids % 128
        dist.broadcast(k, src=dist.get_global_rank(group, 0), group=group)
        args = cp_utils.build_cp_indexer_layout(cu, compressed, start, rows, k.size(0))
        local = layouts.IndexerLayout(*args, rows, ratio)
        for save in (False, True):
            options = dict(max_keys=k.size(0), topk=topk, scale=1.0, return_scores=save)
            expected, ref = packed.indexer_topk(q, k, weights, local, **options)
            with (
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce,
                patch.object(packed, "_swap_query_tails", wraps=packed._swap_query_tails) as swap,
            ):
                _, pair, overlap, agreed = csa._agree_gather(
                    group, layout, k, k, save, exchange, (q, weights), topk
                )
                assert pair and overlap == save and agreed is not None
                actual, scores = packed.indexer_topk(
                    q, k, weights, local, exchange=agreed, **options
                )
                assert reduce.call_count == 1 and reduce.call_args.kwargs["group"] is group
                assert swap.call_count == 2
                assert all(call.args[0] is group for call in swap.call_args_list)
            assert torch.equal(expected, actual)
            if save:
                assert torch.equal(ref[expected >= 0], scores[actual >= 0])
    finally:
        Utils.destroy_model_parallel()
