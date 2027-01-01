# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Adapted from FLA triton_ascend/chunk_delta_h.py and the Megatron-FL
# packed_h.py override. MIT, see THIRD_PARTY_LICENSES.txt.
"""Combine independent K output rows in the state update only."""

import torch
import triton
import triton.language as tl
from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
    _launch_fwd_h_kernel,
    chunk_gated_delta_rule_fwd_h_npu,
)
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
from fla.ops.utils import prepare_chunk_offsets
from fla.ops.utils.op import exp2


@triton.jit(do_not_specialize=["T"])
def _state_rows_fwd(
    k,
    w,
    u,
    g,
    h,
    v_new,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    V_OFFSET: tl.constexpr,
    NH_OFFSET: tl.constexpr,
):
    iv = tl.program_id(0) + V_OFFSET
    nh = tl.program_id(1) + NH_OFFSET
    doc, head = nh // H, nh % H
    bos = tl.load(cu_seqlens + doc).to(tl.int32)
    length = tl.load(cu_seqlens + doc + 1).to(tl.int32) - bos
    blocks = tl.cdiv(length, BT)
    first = tl.load(chunk_offsets + doc).to(tl.int32)
    h += (first * H + head).to(tl.int64) * K * V
    g += (head * T + bos).to(tl.int64)
    k += (bos * H + head).to(tl.int64) * K
    w += (bos * H + head).to(tl.int64) * K
    u += (bos * H + head).to(tl.int64) * V
    v_new += (bos * H + head).to(tl.int64) * V
    h0 = tl.zeros([64, BV], dtype=tl.float32)
    h1 = tl.zeros([64, BV], dtype=tl.float32)

    # Every block in this loop is full. Reuse the BF16 value that is
    # already required by both the state writer and the matching W dot.
    for block in range(blocks - 1):
        hs = h + block.to(tl.int64) * H * K * V
        offset = block * BT * H
        bf0 = h0.to(k.dtype.element_ty)
        tl.store(tl.make_block_ptr(hs, (K, V), (V, 1), (0, iv * BV), (64, BV), (1, 0)), bf0)
        pw0 = tl.make_block_ptr(w + offset * K, (BT, K), (H * K, 1), (0, 0), (BT, 64), (1, 0))
        correction = tl.dot(tl.load(pw0), bf0, allow_tf32=False)
        bf1 = h1.to(k.dtype.element_ty)
        tl.store(tl.make_block_ptr(hs, (K, V), (V, 1), (64, iv * BV), (64, BV), (1, 0)), bf1)
        pw1 = tl.make_block_ptr(w + offset * K, (BT, K), (H * K, 1), (0, 64), (BT, 64), (1, 0))
        correction += tl.dot(tl.load(pw1), bf1, allow_tf32=False)
        pu = tl.make_block_ptr(u + offset * V, (BT, V), (H * V, 1), (0, iv * BV), (BT, BV), (1, 0))
        value = tl.load(pu) - correction
        pv = tl.make_block_ptr(
            v_new + offset * V, (BT, V), (H * V, 1), (0, iv * BV), (BT, BV), (1, 0)
        )
        tl.store(pv, value.to(v_new.dtype.element_ty))
        last = tl.load(g + (block + 1) * BT - 1).to(tl.float32)
        pg = tl.make_block_ptr(g + block * BT, (BT,), (1,), (0,), (BT,), (0,))
        gates = tl.load(pg).to(tl.float32)
        scaled = (value * exp2(last - gates)[:, None]).to(k.dtype.element_ty)
        decay = exp2(last)
        h0 *= decay
        h1 *= decay
        # K is the *output* dimension. BT stays 64 on the reduction axis.
        pk = tl.make_block_ptr(k + offset * K, (K, BT), (1, H * K), (0, 0), (K, BT), (0, 1))
        rows = tl.dot(tl.load(pk), scaled, allow_tf32=False)
        flat = tl.reshape(rows, (K * BV,))
        h0 += tl.reshape(tl.extract_slice(flat, (0,), (64 * BV,), (1,)), (64, BV))
        h1 += tl.reshape(tl.extract_slice(flat, (64 * BV,), (64 * BV,), (1,)), (64, BV))

    # Only this last block may contain padding. No final state is requested.
    if blocks > 0:
        row = (blocks - 1) * BT
        tail = length - row
        final = h + (blocks - 1).to(tl.int64) * H * K * V
        last0 = h0.to(k.dtype.element_ty)
        tl.store(tl.make_block_ptr(final, (K, V), (V, 1), (0, iv * BV), (64, BV), (1, 0)), last0)
        tw0 = tl.make_block_ptr(w + row * H * K, (tail, K), (H * K, 1), (0, 0), (BT, 64), (1, 0))
        corr = tl.dot(
            tl.load(tw0, boundary_check=(0,), padding_option="zero"), last0, allow_tf32=False
        )
        last1 = h1.to(k.dtype.element_ty)
        tl.store(tl.make_block_ptr(final, (K, V), (V, 1), (64, iv * BV), (64, BV), (1, 0)), last1)
        tw1 = tl.make_block_ptr(w + row * H * K, (tail, K), (H * K, 1), (0, 64), (BT, 64), (1, 0))
        corr += tl.dot(
            tl.load(tw1, boundary_check=(0,), padding_option="zero"), last1, allow_tf32=False
        )
        tu = tl.make_block_ptr(
            u + row * H * V, (tail, V), (H * V, 1), (0, iv * BV), (BT, BV), (1, 0)
        )
        new = tl.load(tu, boundary_check=(0,), padding_option="zero") - corr
        tv = tl.make_block_ptr(
            v_new + row * H * V, (tail, V), (H * V, 1), (0, iv * BV), (BT, BV), (1, 0)
        )
        tl.store(tv, new.to(v_new.dtype.element_ty), boundary_check=(0,))


@triton.jit(do_not_specialize=["T"])
def _state_rows_bwd(
    q,
    k,
    w,
    g,
    do,
    dh,
    dv,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    V_OFFSET: tl.constexpr,
    NH_OFFSET: tl.constexpr,
):
    iv = tl.program_id(0) + V_OFFSET
    nh = tl.program_id(1) + NH_OFFSET
    doc, head = nh // H, nh % H
    bos = tl.load(cu_seqlens + doc).to(tl.int32)
    length = tl.load(cu_seqlens + doc + 1).to(tl.int32) - bos
    blocks = tl.cdiv(length, BT)
    first = tl.load(chunk_offsets + doc).to(tl.int32)
    dh += (first * H + head).to(tl.int64) * K * V
    g += (head * T + bos).to(tl.int64)
    q += (bos * H + head).to(tl.int64) * K
    k += (bos * H + head).to(tl.int64) * K
    w += (bos * H + head).to(tl.int64) * K
    do += (bos * H + head).to(tl.int64) * V
    dv += (bos * H + head).to(tl.int64) * V
    dh0 = tl.zeros([64, BV], dtype=tl.float32)
    dh1 = tl.zeros([64, BV], dtype=tl.float32)

    for block in range(blocks - 1, -1, -1):
        hs = dh + block.to(tl.int64) * H * K * V
        row = block * BT
        left = length - row
        bf0 = dh0.to(k.dtype.element_ty)
        tl.store(tl.make_block_ptr(hs, (K, V), (V, 1), (0, iv * BV), (64, BV), (1, 0)), bf0)
        pk0 = tl.make_block_ptr(k + row * H * K, (left, K), (H * K, 1), (0, 0), (BT, 64), (1, 0))
        update = tl.dot(
            tl.load(pk0, boundary_check=(0,), padding_option="zero"), bf0, allow_tf32=False
        )
        bf1 = dh1.to(k.dtype.element_ty)
        tl.store(tl.make_block_ptr(hs, (K, V), (V, 1), (64, iv * BV), (64, BV), (1, 0)), bf1)
        pk1 = tl.make_block_ptr(k + row * H * K, (left, K), (H * K, 1), (0, 64), (BT, 64), (1, 0))
        update += tl.dot(
            tl.load(pk1, boundary_check=(0,), padding_option="zero"), bf1, allow_tf32=False
        )
        last = tl.load(g + min(row + BT, length) - 1).to(tl.float32)
        pg = tl.make_block_ptr(g + row, (left,), (1,), (0,), (BT,), (0,))
        gates = tl.load(pg, boundary_check=(0,), padding_option="zero").to(tl.float32)
        ratio = tl.where(tl.arange(0, BT) < left, exp2(last - gates), 0)
        update *= ratio[:, None]
        pv = tl.make_block_ptr(
            dv + row * H * V, (left, V), (H * V, 1), (0, iv * BV), (BT, BV), (1, 0)
        )
        update += tl.load(pv, boundary_check=(0,), padding_option="zero")
        v16 = update.to(dv.dtype.element_ty)
        tl.store(pv, v16, boundary_check=(0,))

        # No h0 input exists, so the initial-state gradient has no reader.
        # Defer the dO load until the K @ dH correction is finished.
        if block > 0:
            decay = exp2(last)
            dh0 *= decay
            dh1 *= decay
            po = tl.make_block_ptr(
                do + row * H * V, (left, V), (H * V, 1), (0, iv * BV), (BT, BV), (1, 0)
            )
            dy = tl.load(po, boundary_check=(0,), padding_option="zero")
            d16 = (dy * (exp2(gates) * scale)[:, None]).to(q.dtype.element_ty)
            # Two independent sets of output rows. Keep the subtraction before
            # the addition into the scaled FP32 state, as in both original tiles.
            pq = tl.make_block_ptr(q + row * H * K, (K, left), (1, H * K), (0, 0), (K, BT), (0, 1))
            qw = tl.load(pq, boundary_check=(1,), padding_option="zero")
            qdot = tl.dot(qw, d16, allow_tf32=False)
            pw = tl.make_block_ptr(w + row * H * K, (K, left), (1, H * K), (0, 0), (K, BT), (0, 1))
            ww = tl.load(pw, boundary_check=(1,), padding_option="zero")
            rows = qdot - tl.dot(ww, v16, allow_tf32=False)
            flat = tl.reshape(rows, (K * BV,))
            dh0 += tl.reshape(tl.extract_slice(flat, (0,), (64 * BV,), (1,)), (64, BV))
            dh1 += tl.reshape(tl.extract_slice(flat, (64 * BV,), (64 * BV,), (1,)), (64, BV))


def _supports_rows(k, g, cu_seqlens, chunk_indices, chunk_size, *tensors):
    return (
        k.device.type == "npu"
        and k.ndim == 4
        and k.shape[0] == 1
        and 0 < k.numel() <= torch.iinfo(torch.int32).max
        and k.shape[3] == 128
        and chunk_size == 64
        and g.shape == k.shape[:3]
        and g.dtype == torch.float32
        and g.device == k.device
        and cu_seqlens.is_contiguous()
        and cu_seqlens.device == k.device
        and cu_seqlens.ndim == 1
        and cu_seqlens.numel() > 1
        and cu_seqlens.dtype in (torch.int32, torch.int64)
        and 0 < len(chunk_indices) * k.shape[2] * k.shape[3] ** 2 <= torch.iinfo(torch.int32).max
        and all(
            t.shape == k.shape and t.dtype == torch.bfloat16
            and t.device == k.device and t.is_contiguous()
            for t in (k, *tensors)
        )
    )


def _launch_rows(kernel, k, w, g, cu_seqlens, **kwargs):
    # The two independent V tiles share the same packed document offsets.
    head_dim = k.shape[-1]
    value_tile = 64
    _launch_fwd_h_kernel(
        kernel,
        nv_chunks=head_dim // value_tile,
        nh_total=(len(cu_seqlens) - 1) * k.shape[2],
        kernel_kwargs=dict(
            k=k,
            w=w,
            g=g.transpose(1, 2).contiguous(),
            cu_seqlens=cu_seqlens,
            chunk_offsets=prepare_chunk_offsets(cu_seqlens, 64),
            T=k.shape[1],
            H=k.shape[2],
            K=head_dim,
            V=head_dim,
            BT=64,
            BV=value_tile,
            V_OFFSET=0,
            NH_OFFSET=0,
            **kwargs,
        ),
    )


def packed_state_forward(*, k, w, u, g, cu_seqlens, chunk_indices, chunk_size):
    """Compute chunk states and residual values without a recurrent input state."""
    if not _supports_rows(k, g, cu_seqlens, chunk_indices, chunk_size, w, u):
        return chunk_gated_delta_rule_fwd_h_npu(
            k=k, w=w, u=u, g=g, cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices, chunk_size=chunk_size,
        )
    h = k.new_empty((1, len(chunk_indices), k.shape[2], k.shape[3], k.shape[3]))
    values = torch.empty_like(u)
    _launch_rows(_state_rows_fwd, k, w, g, cu_seqlens, h=h, u=u, v_new=values)
    return h, values, None


def packed_state_backward(*, q, k, w, g, do, dv, scale, cu_seqlens, chunk_indices, chunk_size):
    """Consume the private dV scratch in place while computing dH."""
    if not _supports_rows(k, g, cu_seqlens, chunk_indices, chunk_size, q, w, do, dv):
        return chunk_gated_delta_rule_bwd_dhu(
            q=q, k=k, w=w, g=g, do=do, dv=dv, h0=None, dht=None, scale=scale,
            cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, chunk_size=chunk_size,
        )
    dh = k.new_empty((1, len(chunk_indices), k.shape[2], k.shape[3], k.shape[3]))
    _launch_rows(_state_rows_bwd, k, w, g, cu_seqlens, dh=dh, q=q, do=do, dv=dv, scale=scale)
    return dh, None, dv
