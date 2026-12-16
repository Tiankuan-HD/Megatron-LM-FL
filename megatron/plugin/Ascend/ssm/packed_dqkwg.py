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
def _chunk_bwd_kernel_dqkwg_npu(
    q,
    k,
    v,
    g,
    h,
    do,
    dq,
    dq_f32,
    dk_f32,
    dw,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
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
    dq_f32 += (bos * HV + i_h) * K
    dk_f32 += (bos * HV + i_h) * K
    dw += (bos * HV + i_h) * K
    dv += (bos * HV + i_h) * V
    g_base = g + bos + i_h * T_seq
    o_i = tl.arange(0, BC)
    n_sub = BT // BC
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
    for c0 in range(n_sub):
        i_tc = i_t * BT + c0 * BC
        p_zk = tl.make_block_ptr(dk_f32, (T, K), (HV * K, 1), (i_tc, i_k * BK), (BC, BK), (1, 0))
        tl.store(p_zk, tl.zeros([BC, BK], dtype=tl.float32), boundary_check=(0, 1))
    for r in range(n_sub):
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
        for c in range(r + 1):
            i_tc_c = i_t * BT + c * BC
            m_c = i_tc_c + o_i < T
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
            b_ds = tl.where(m_blk, b_ds, 0).to(b_k_c.dtype)
            b_dq_r += tl.dot(b_ds, b_k_c, allow_tf32=False)
            p_dk_acc = tl.make_block_ptr(
                dk_f32, (T, K), (HV * K, 1), (i_tc_c, i_k * BK), (BC, BK), (1, 0)
            )
            b_dk_acc = tl.load(p_dk_acc, boundary_check=(0, 1))
            b_ds_dk = tl.dot(tl.trans(b_ds), b_q_r, allow_tf32=False)
            b_dk_acc += b_ds_dk
            tl.store(p_dk_acc, b_dk_acc, boundary_check=(0, 1))
        p_dq_r = tl.make_block_ptr(dq, (T, K), (HV * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0))
        p_dq_f32_r = tl.make_block_ptr(
            dq_f32, (T, K), (HV * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0)
        )
        tl.store(p_dq_r, b_dq_r.to(p_dq_r.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_dq_f32_r, b_dq_r, boundary_check=(0, 1))


@triton.jit(do_not_specialize=["T"])
def _chunk_bwd_kernel_dg_npu(
    q,
    k,
    v,
    g,
    h,
    dh,
    dq_f32,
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
    K_OFFSET: tl.constexpr,
    dk_out,
):
    """dg kernel: b_dg_last + sum(dq*q) - sum(dk*k) from fp32 scratch."""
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
    h += (i_tg * HV + i_h).to(tl.int64) * K * V
    dh += (i_tg * HV + i_h).to(tl.int64) * K * V
    q += (bos * H + i_h // (HV // H)) * K
    k += (bos * H + i_h // (HV // H)) * K
    dq_f32 += (bos * HV + i_h) * K
    dk_f32 += (bos * HV + i_h) * K
    dg += i_k * T_seq * HV
    dg += i_h * T_seq + bos
    dk_out += (bos * HV + i_h) * K
    g_base = g + bos + i_h * T_seq
    o_i = tl.arange(0, BC)
    n_sub = BT // BC
    last_idx = min(i_t * BT + BT, T) - 1
    b_g_last = tl.load(g_base + last_idx).to(tl.float32)

    b_dg_last = 0.0
    for i_v in range(tl.cdiv(V, BV)):
        p_h = tl.make_block_ptr(h, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        p_dh = tl.make_block_ptr(dh, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
        b_h = tl.load(p_h, boundary_check=(0, 1))
        b_dh = tl.load(p_dh, boundary_check=(0, 1))
        b_dg_last += tl.sum(b_h.to(tl.float32) * b_dh.to(tl.float32))
    b_dg_last *= exp2(b_g_last)
    for c in range(n_sub):
        i_tc_c = i_t * BT + c * BC
        m_c = i_tc_c + o_i < T
        b_dk_pre = tl.zeros([BC, BK], dtype=tl.float32)
        for i_v in range(tl.cdiv(V, BV)):
            p_v = tl.make_block_ptr(v, (T, V), (HV * V, 1), (i_tc_c, i_v * BV), (BC, BV), (1, 0))
            p_dh = tl.make_block_ptr(dh, (V, K), (1, V), (i_v * BV, i_k * BK), (BV, BK), (0, 1))
            b_v = tl.load(p_v, boundary_check=(0, 1))
            b_dh = tl.load(p_dh, boundary_check=(0, 1))
            b_dk_pre += tl.dot(b_v.to(tl.float32), b_dh.to(tl.float32), allow_tf32=False)
        p_k_c = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_tc_c, i_k * BK), (BC, BK), (1, 0))
        b_k_c = tl.load(p_k_c, boundary_check=(0, 1))
        p_gc = tl.make_block_ptr(g_base, (T,), (1,), (i_tc_c,), (BC,), (0,))
        b_gc = tl.load(p_gc, boundary_check=(0,)).to(tl.float32)
        b_dk_pre = b_dk_pre * tl.where(m_c, exp2(-b_gc + b_g_last), 0)[:, None]
        b_dg_last += tl.sum(b_dk_pre * b_k_c.to(tl.float32))

        # Preserve full precision for dG. Cast only the dK tensor returned to FLA.
        p_acc = tl.make_block_ptr(dk_f32, (T, K), (HV * K, 1), (i_tc_c, i_k * BK), (BC, BK), (1, 0))
        p_out = tl.make_block_ptr(dk_out, (T, K), (HV * K, 1), (i_tc_c, i_k * BK), (BC, BK), (1, 0))
        b_final = b_dk_pre + tl.load(p_acc, boundary_check=(0, 1))
        tl.store(p_out, b_final.to(p_out.dtype.element_ty), boundary_check=(0, 1))
        tl.store(p_acc, b_final, boundary_check=(0, 1))
    tl.debug_barrier()

    for r in range(n_sub):
        i_tc_r = i_t * BT + r * BC
        p_dq_r = tl.make_block_ptr(
            dq_f32, (T, K), (HV * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0)
        )
        p_dk_r = tl.make_block_ptr(
            dk_f32, (T, K), (HV * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0)
        )
        p_q_r = tl.make_block_ptr(q, (T, K), (H * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0))
        p_k_r = tl.make_block_ptr(k, (T, K), (H * K, 1), (i_tc_r, i_k * BK), (BC, BK), (1, 0))
        b_dq_r = tl.load(p_dq_r, boundary_check=(0, 1))
        b_dk_r = tl.load(p_dk_r, boundary_check=(0, 1))
        b_q_r = tl.load(p_q_r, boundary_check=(0, 1)).to(tl.float32)
        b_k_r = tl.load(p_k_r, boundary_check=(0, 1)).to(tl.float32)
        b_dg_r = tl.sum(b_dq_r * b_q_r, axis=1) - tl.sum(b_dk_r * b_k_r, axis=1)
        o_row = i_tc_r + o_i
        b_dg_r = tl.where(o_row < last_idx, b_dg_r, b_dg_r + b_dg_last)
        p_dg_r = tl.make_block_ptr(dg, (T,), (1,), (i_tc_r,), (BC,), (0,))
        tl.store(p_dg_r, b_dg_r.to(p_dg_r.dtype.element_ty), boundary_check=(0,))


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
        and q.dtype == k.dtype == v.dtype == h.dtype == dh.dtype == torch.bfloat16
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
    dq_f32 = torch.empty_like(q, dtype=torch.float32)
    dk_f32 = torch.empty_like(k, dtype=torch.float32)
    # A separate [head, token] partial for each 64-column key tile.
    key_tiles = width // 64
    dg = g.new_empty(key_tiles, batch, heads, tokens)
    grid = (1, len(chunk_indices), heads)
    common = dict(
        q=q,
        k=k,
        v=v,
        g=g.transpose(1, 2).contiguous(),
        h=h,
        dq_f32=dq_f32,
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
    for tile in range(key_tiles):
        _chunk_bwd_kernel_dqkwg_npu[grid](
            do=do,
            dw=dw,
            dq=dq,
            dv=dv,
            scale=width**-0.5 if scale is None else scale,
            K_OFFSET=tile,
            **common,
        )
    for tile in range(key_tiles):
        _chunk_bwd_kernel_dg_npu[grid](dh=dh, dg=dg, dk_out=dk, K_OFFSET=tile, **common)

    # Restore the original layout before the reduction across key tiles.
    return dq, dk, dw, dg.transpose(2, 3).contiguous().sum(0)
