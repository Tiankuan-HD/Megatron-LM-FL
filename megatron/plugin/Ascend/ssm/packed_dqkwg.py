# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# THIRD_PARTY_LICENSES.txt file in this directory.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Packed GDN backward adapted from FLA's Ascend chunk_o backend."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from fla.ops.common.backends.triton_ascend.chunk_o import _get_bc, _get_bk, _get_bv
from fla.ops.common.backends.triton_ascend.chunk_o import chunk_bwd_dqkwg_npu as _fla_bwd_dqkwg
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.op import exp2
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM


@triton.jit(do_not_specialize=["T"])
def _dqkw_backward(
    q,
    k,
    v,
    g,
    h,
    do,
    dq,
    dg,
    dk_f32,
    dw,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    ds,
    READ_DS: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    K_OFFSET: tl.constexpr,
):
    """BC-tiled dq/dk/dw with fused ds: each (r,c) block computes do@v.T once for both grads."""
    i_k = tl.program_id(0) + K_OFFSET
    i_t = tl.program_id(1)
    i_bh = tl.program_id(2)
    i_h = i_bh
    T_seq = T
    i_tg = i_t
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
    )
    bos, eos = (tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32))
    T = eos - bos
    v += (bos * HV + i_h) * V
    do += (bos * HV + i_h) * V
    h += (i_tg * HV + i_h).to(tl.int64) * K * V
    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    dq += (bos * HV + i_h) * K
    dg += (i_k * HV + i_h) * T_seq + bos
    dk_f32 += (bos * HV + i_h) * K
    dw += (bos * HV + i_h) * K
    dv += (bos * HV + i_h) * V
    g_base = g + bos + i_h * T_seq
    # Slot is the global chunk index. r+c enumerates (0,0),(1,0),(1,1).
    # The matrix always contains the masked rows as positive zeros.
    ds += (i_tg * HV + i_h).to(tl.int64) * 3 * BC * BC
    o_i = tl.arange(0, BC)
    # The packed path has two row tiles and three causal (r, c) pairs.
    n_sub: tl.constexpr = BT // BC
    b_dw = tl.zeros([BT, BK], dtype=tl.float32)
    for i_v in range(tl.cdiv(V, BV)):
        p_h = tl.make_block_ptr(h, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        p_dv = tl.make_block_ptr(dv, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_h = tl.load(p_h, boundary_check=(0, 1))
        b_dv = tl.load(p_dv, boundary_check=(0, 1))
        b_dw += tl.dot(b_dv.to(b_h.dtype), b_h.to(b_h.dtype), allow_tf32=False)
    p_dw = tl.make_block_ptr(dw, (T, K), (HV * K, 1), (i_t * BT, i_k * BK), (BT, BK), (1, 0))
    tl.store(p_dw, -b_dw.to(p_dw.dtype.element_ty), boundary_check=(0, 1))
    tl.debug_barrier()

    # Accumulate only the intra-chunk dK term here. The dG kernel already
    # computes the inter-chunk product and can finish dK without a second dot.
    for r in tl.static_range(n_sub):
        i_tc_r = i_t * BT + r * BC
        m_r = i_tc_r + o_i < T
        b_dq_r = tl.zeros([BC, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            p_do_r = tl.make_block_ptr(
                do, (T, V), (HV * V, 1), (i_tc_r, i_v * BV), (BC, BV), (1, 0)
            )
            p_h = tl.make_block_ptr(h, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
            b_do_r = tl.load(p_do_r, boundary_check=(0, 1))
            b_h = tl.load(p_h, boundary_check=(0, 1))
            b_dq_r += tl.dot(b_do_r, b_h.to(b_do_r.dtype), allow_tf32=False)
        p_gr = tl.make_block_ptr(g_base, (T,), (1,), (i_tc_r,), (BC,), (0,))
        b_gr = tl.load(p_gr, boundary_check=(0,)).to(tl.float32)
        b_dq_r = b_dq_r * exp2(b_gr)[:, None] * scale
        p_q_r = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0))
        b_q_r = tl.load(p_q_r, boundary_check=(0, 1))
        for c in tl.static_range(r + 1):
            i_tc_c = i_t * BT + c * BC
            m_c = i_tc_c + o_i < T
            if not READ_DS:
                b_ds = tl.zeros([BC, BC], dtype=tl.float32)
                for i_v in range(tl.cdiv(V, BV)):
                    p_do_r2 = tl.make_block_ptr(
                        do, (T, V), (HV * V, 1), (i_tc_r, i_v * BV), (BC, BV), (1, 0)
                    )
                    p_v_c = tl.make_block_ptr(
                        v, (T, V), (HV * V, 1), (i_tc_c, i_v * BV), (BC, BV), (1, 0)
                    )
                    b_do_r2 = tl.load(p_do_r2, boundary_check=(0, 1))
                    b_v_c = tl.load(p_v_c, boundary_check=(0, 1))
                    b_ds += tl.dot(b_do_r2, tl.trans(b_v_c), allow_tf32=False)
                p_gc = tl.make_block_ptr(g_base, (T,), (1,), (i_tc_c,), (BC,), (0,))
                b_gc = tl.load(p_gc, boundary_check=(0,)).to(tl.float32)
                b_ds = b_ds * exp2(b_gr[:, None] - b_gc[None, :]) * scale
                if r == c:
                    m_blk = (o_i[:, None] >= o_i[None, :]) & (m_r[:, None] & m_c)
                else:
                    m_blk = m_r[:, None] & m_c
            p_k_c = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_tc_c, i_k * BK), (BC, BK), (1, 0))
            b_k_c = tl.load(p_k_c, boundary_check=(0, 1))
            if READ_DS:
                p_ds = tl.make_block_ptr(
                    ds + (r + c) * BC * BC, (BC, BC), (BC, 1), (0, 0), (BC, BC), (1, 0)
                )
                b_ds = tl.load(p_ds)
            else:
                b_ds = tl.where(m_blk, b_ds, 0).to(b_k_c.dtype)
            b_dq_r += tl.dot(b_ds, b_k_c, allow_tf32=False)
            p_dk_acc = tl.make_block_ptr(
                dk_f32, (T, K), (HV * K, 1), (i_tc_c, i_k * BK), (BC, BK), (1, 0)
            )
            # The diagonal is the first write for each column of the causal tile.
            if r == c:
                b_dk_acc = tl.zeros([BC, BK], dtype=tl.float32)
            else:
                b_dk_acc = tl.load(p_dk_acc, boundary_check=(0, 1), padding_option="zero")
            b_ds_dk = tl.dot(tl.trans(b_ds), b_q_r, allow_tf32=False)
            b_dk_acc += b_ds_dk
            tl.store(p_dk_acc, b_dk_acc, boundary_check=(0, 1))
            if not READ_DS:
                p_ds = tl.make_block_ptr(
                    ds + (r + c) * BC * BC, (BC, BC), (BC, 1), (0, 0), (BC, BC), (1, 0)
                )
                tl.store(p_ds, b_ds)
        p_dq_r = tl.make_block_ptr(dq, (T, K), (HV * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0))
        p_partial = tl.make_block_ptr(dg, (T,), (1,), (i_tc_r,), (BC,), (0,))
        tl.store(p_dq_r, b_dq_r.to(p_dq_r.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_partial, tl.sum(b_dq_r * b_q_r.to(tl.float32), axis=1), boundary_check=(0,))


@triton.jit(do_not_specialize=["T"])
def _gate_backward(
    k,
    v,
    g,
    h,
    dh,
    dk_f32,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    dk_out,
):
    slot = tl.program_id(1)
    head = tl.program_id(2)
    doc = tl.load(chunk_indices + 2 * slot).to(tl.int32)
    block = tl.load(chunk_indices + 2 * slot + 1).to(tl.int32)
    start = tl.load(cu_seqlens + doc).to(tl.int32) + block * BT
    left = tl.load(cu_seqlens + doc + 1).to(tl.int32) - start
    last = min(left, BT) - 1
    g += head * T + start
    dg += head * T + start
    g_last = tl.load(g + last).to(tl.float32)
    state = (slot * HV + head).to(tl.int64) * K * V
    h += state
    dh += state
    v += (start * HV + head) * V
    k += (start * H + head) * K
    dk_f32 += (start * HV + head) * K
    dk_out += (start * HV + head) * K

    # Stack the two independent 32-row products. Keep the summation axis at BV=64.
    corr0 = 0.0
    corr1 = 0.0
    product = tl.zeros([BT, K], dtype=tl.float32)
    for iv in tl.static_range(2):
        pdh = tl.make_block_ptr(dh, (V, K), (1, V), (iv * BV, 0), (BV, K), (0, 1))
        slab = tl.load(pdh).to(tl.float32)
        for j in tl.static_range(2):
            # H*dH is still reduced separately on two 64x64 slabs.
            ph = tl.make_block_ptr(h, (V, K), (1, V), (iv * BV, j * BK), (BV, BK), (0, 1))
            slab_h = tl.load(ph).to(tl.float32)
            half = tl.extract_slice(slab, (0, j * BK), (BV, BK), (1, 1))
            if j == 0:
                corr0 += tl.sum(slab_h * half)
            else:
                corr1 += tl.sum(slab_h * half)
        pv = tl.make_block_ptr(v, (left, V), (HV * V, 1), (0, iv * BV), (BT, BV), (1, 0))
        vec = tl.load(pv, boundary_check=(0,), padding_option="zero").to(tl.float32)
        product += tl.dot(vec, slab, allow_tf32=False)
    rowmajor = tl.reshape(product, (BT * K,))
    first = tl.reshape(tl.extract_slice(rowmajor, (0,), (BC * K,), (1,)), (BC, K))
    second = tl.reshape(tl.extract_slice(rowmajor, (BC * K,), (BC * K,), (1,)), (BC, K))
    # The two dG partials stay independent until the original torch.sum.
    for ik in tl.static_range(2):
        if ik == 0:
            corr = corr0 * exp2(g_last)
        else:
            corr = corr1 * exp2(g_last)
        # Reduce both 32x64 tiles in the original order before adding corr,
        # even when the second tile is all padding.
        dg0 = tl.zeros([BC], dtype=tl.float32)
        dg1 = tl.zeros([BC], dtype=tl.float32)
        for c in tl.static_range(2):
            base = c * BC
            rows = base + tl.arange(0, BC)
            if c == 0:
                inter = tl.extract_slice(first, (0, ik * BK), (BC, BK), (1, 1))
            else:
                inter = tl.extract_slice(second, (0, ik * BK), (BC, BK), (1, 1))
            pg = tl.make_block_ptr(g, (left,), (1,), (base,), (BC,), (0,))
            gate = tl.load(pg, boundary_check=(0,), padding_option="zero").to(tl.float32)
            inter = inter * tl.where(rows < left, exp2(-gate + g_last), 0)[:, None]
            pk = tl.make_block_ptr(k, (left, K), (H * K, 1), (base, ik * BK), (BC, BK), (1, 0))
            key = tl.load(pk, boundary_check=(0,), padding_option="zero").to(tl.float32)
            corr += tl.sum(inter * key)
            pacc = tl.make_block_ptr(
                dk_f32, (left, K), (HV * K, 1), (base, ik * BK), (BC, BK), (1, 0)
            )
            dk = inter + tl.load(pacc, boundary_check=(0,), padding_option="zero")
            pout = tl.make_block_ptr(
                dk_out, (left, K), (HV * K, 1), (base, ik * BK), (BC, BK), (1, 0)
            )
            tl.store(pout, dk.to(pout.dtype.element_ty), boundary_check=(0,))
            p_partial = tl.make_block_ptr(dg + ik * HV * T, (left,), (1,), (base,), (BC,), (0,))
            partial = tl.load(p_partial, boundary_check=(0,), padding_option="zero")
            dgate = partial - tl.sum(dk * key, axis=1)
            if c == 0:
                dg0 = dgate
            else:
                dg1 = dgate
        for c in tl.static_range(2):
            base = c * BC
            rows = base + tl.arange(0, BC)
            if c == 0:
                dgate = dg0
            else:
                dgate = dg1
            dgate = tl.where(rows < last, dgate, dgate + corr)
            pdg = tl.make_block_ptr(dg + ik * HV * T, (left,), (1,), (base,), (BC,), (0,))
            tl.store(pdg, dgate.to(pdg.dtype.element_ty), boundary_check=(0,))


@input_guard
def chunk_bwd_dqkwg_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Reuse the FP32 inter-chunk product for the key and gate gradients."""
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    if not (
        q.device.type == "npu"
        and cu_seqlens is not None
        and chunk_indices is not None
        and chunk_size == 64
        and not state_v_first
        and q.shape[0] == 1
        and q.shape[2:] == (12, 128)
        and 0 < q.shape[1] <= 65536
        and 0 < len(chunk_indices) * q.shape[2] <= ASCEND_MAX_GRID_DIM
        and g is not None
        and g.dtype == torch.float32
        and g.shape == q.shape[:3]
        and g_gamma is None
        and w is not None
        and dv is not None
        and q.shape == k.shape == v.shape == do.shape == w.shape == dv.shape
        and h.shape == dh.shape == (1, len(chunk_indices), 12, 128, 128)
        and all(t.dtype == torch.bfloat16 for t in (q, k, v, do, h, dh, w, dv))
        and _get_bc(64, 128, 128) == 32
        and _get_bk(128, 32) == _get_bv(128, 32) == 64
    ):
        return _fla_bwd_dqkwg(
            q=q,
            k=k,
            v=v,
            do=do,
            h=h,
            dh=dh,
            w=w,
            g=g,
            g_gamma=g_gamma,
            dv=dv,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )

    batch, tokens, heads, width = q.shape
    dq, dk, dw = torch.empty_like(q), torch.empty_like(k), torch.empty_like(w)
    dk_f32 = torch.empty_like(k, dtype=torch.float32)
    # Each K tile stages sum(dQ * Q) in its own dG slice. The gate kernel
    # consumes both row blocks before overwriting them with the final partials.
    key_tiles = width // 64
    dg = g.new_empty(key_tiles, batch, heads, tokens)
    grid = (1, len(chunk_indices), heads)
    common = dict(
        k=k,
        v=v,
        g=g.transpose(1, 2).contiguous(),
        h=h,
        dg=dg,
        dk_f32=dk_f32,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=tokens,
        H=heads,
        HV=heads,
        K=width,
        V=width,
        BT=chunk_size,
        BC=32,
        BK=64,
        BV=64,
        num_warps=4,
    )
    # The two K tiles share three causal 32x32 dS blocks per chunk and head.
    ds = q.new_empty((len(chunk_indices), heads, 3, 32, 32))
    for tile in range(key_tiles):
        _dqkw_backward[grid](
            q=q,
            ds=ds,
            READ_DS=tile == 1,
            do=do,
            dw=dw,
            dq=dq,
            dv=dv,
            scale=width**-0.5 if scale is None else scale,
            K_OFFSET=tile,
            **common,
        )
    # Bound each two-tile gate launch. Only state and index slots are local
    # to the stripe. Document offsets still address the full token tensors.
    stripe_chunks = 224
    for start in range(0, len(chunk_indices), stripe_chunks):
        count = min(stripe_chunks, len(chunk_indices) - start)
        common["h"] = h.narrow(1, start, count)
        common["chunk_indices"] = chunk_indices.narrow(0, start, count)
        _gate_backward[(1, count, heads)](dh=dh.narrow(1, start, count), dk_out=dk, **common)

    # Restore the original layout before the reduction across key tiles.
    return dq, dk, dw, dg.transpose(2, 3).contiguous().sum(0)
