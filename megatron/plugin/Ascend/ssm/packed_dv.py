# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Adapted from FLA triton_ascend/chunk_o.py. MIT, see THIRD_PARTY_LICENSES.txt.
"""Reuse the BF16 causal blocks for both V tiles of packed THD dV."""

import torch
import triton
import triton.language as tl
from fla.ops.common.chunk_o import chunk_bwd_dv_local
from fla.ops.utils.op import exp2
from fla.utils import input_guard
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM


@triton.jit(do_not_specialize=["T"])
def _dv_reuse(
    q,
    k,
    g,
    do,
    dv,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    slot = tl.program_id(0)
    head = tl.program_id(1)
    doc = tl.load(chunk_indices + slot * 2).to(tl.int32)
    chunk = tl.load(chunk_indices + slot * 2 + 1).to(tl.int32)
    start = tl.load(cu_seqlens + doc).to(tl.int32) + chunk * BT
    left = tl.load(cu_seqlens + doc + 1).to(tl.int32) - start
    q += (start * H + head) * K
    k += (start * H + head) * K
    do += (start * H + head) * V
    dv += (start * H + head) * V
    g += head * T + start
    oi = tl.arange(0, BC)
    g0 = tl.load(
        tl.make_block_ptr(g, (left,), (1,), (0,), (BC,), (0,)),
        boundary_check=(0,),
        padding_option="zero",
    )
    g1 = tl.load(
        tl.make_block_ptr(g, (left,), (1,), (BC,), (BC,), (0,)),
        boundary_check=(0,),
        padding_option="zero",
    )
    a00 = tl.zeros([BC, BC], dtype=tl.float32)
    a01 = tl.zeros([BC, BC], dtype=tl.float32)
    a11 = tl.zeros([BC, BC], dtype=tl.float32)
    for ik in range(tl.cdiv(K, BK)):
        pk0 = tl.make_block_ptr(k, (left, K), (H * K, 1), (0, ik * BK), (BC, BK), (1, 0))
        pk1 = tl.make_block_ptr(k, (left, K), (H * K, 1), (BC, ik * BK), (BC, BK), (1, 0))
        pq0 = tl.make_block_ptr(q, (K, left), (1, H * K), (ik * BK, 0), (BK, BC), (0, 1))
        pq1 = tl.make_block_ptr(q, (K, left), (1, H * K), (ik * BK, BC), (BK, BC), (0, 1))
        k0 = tl.load(pk0, boundary_check=(0, 1), padding_option="zero")
        k1 = tl.load(pk1, boundary_check=(0, 1), padding_option="zero")
        q0 = tl.load(pq0, boundary_check=(0, 1), padding_option="zero")
        q1 = tl.load(pq1, boundary_check=(0, 1), padding_option="zero")
        # The backward path scales each dot before accumulation.
        a00 += tl.dot(k0, q0, allow_tf32=False) * scale
        a01 += tl.dot(k0, q1, allow_tf32=False) * scale
        a11 += tl.dot(k1, q1, allow_tf32=False) * scale
    m0 = oi < left
    m1 = oi + BC < left
    upper = oi[:, None] <= oi[None, :]
    a00 = tl.where(upper & (m0[:, None] & m0), a00 * exp2(g0[None, :] - g0[:, None]), 0)
    a01 = tl.where(m0[:, None] & m1, a01 * exp2(g1[None, :] - g0[:, None]), 0)
    a11 = tl.where(upper & (m1[:, None] & m1), a11 * exp2(g1[None, :] - g1[:, None]), 0)
    c00 = a00.to(do.dtype.element_ty)
    c01 = a01.to(do.dtype.element_ty)
    c11 = a11.to(do.dtype.element_ty)
    for iv in range(tl.cdiv(V, BV)):
        pdo0 = tl.make_block_ptr(do, (left, V), (H * V, 1), (0, iv * BV), (BC, BV), (1, 0))
        pdo1 = tl.make_block_ptr(do, (left, V), (H * V, 1), (BC, iv * BV), (BC, BV), (1, 0))
        do0 = tl.load(pdo0, boundary_check=(0, 1), padding_option="zero")
        do1 = tl.load(pdo1, boundary_check=(0, 1), padding_option="zero")
        dv0 = tl.zeros([BC, BV], dtype=tl.float32)
        dv1 = tl.zeros([BC, BV], dtype=tl.float32)
        dv0 += tl.dot(c00, do0, allow_tf32=False)
        dv0 += tl.dot(c01, do1, allow_tf32=False)
        dv1 += tl.dot(c11, do1, allow_tf32=False)
        pdv0 = tl.make_block_ptr(dv, (left, V), (H * V, 1), (0, iv * BV), (BC, BV), (1, 0))
        pdv1 = tl.make_block_ptr(dv, (left, V), (H * V, 1), (BC, iv * BV), (BC, BV), (1, 0))
        tl.store(pdv0, dv0.to(pdv0.dtype.element_ty), boundary_check=(0, 1))
        tl.store(pdv1, dv1.to(pdv1.dtype.element_ty), boundary_check=(0, 1))


@input_guard
def packed_dv(
    q,
    k,
    do,
    g=None,
    g_gamma=None,
    A=None,
    scale=None,
    cu_seqlens=None,
    chunk_size=64,
    chunk_indices=None,
):
    if not (
        q.device.type == "npu"
        and q.ndim == 4
        and q.shape == k.shape == do.shape
        and q.shape[0] == 1
        and q.shape[2:] == (12, 128)
        and 0 < q.shape[1] <= 65536
        and q.dtype == k.dtype == do.dtype == torch.bfloat16
        and g is not None
        and g.dtype == torch.float32
        and g.shape == q.shape[:3]
        and g_gamma is None
        and A is None
        and chunk_size == 64
        and cu_seqlens is not None
        and chunk_indices is not None
        and 0 < len(chunk_indices) * 12 <= ASCEND_MAX_GRID_DIM
    ):
        return chunk_bwd_dv_local(
            q=q,
            k=k,
            do=do,
            g=g,
            g_gamma=g_gamma,
            A=A,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=chunk_size,
            chunk_indices=chunk_indices,
        )
    out = torch.empty_like(do)
    _dv_reuse[(len(chunk_indices), 12)](
        q,
        k,
        g.transpose(1, 2).contiguous(),
        do,
        out,
        cu_seqlens,
        chunk_indices,
        128**-0.5 if scale is None else scale,
        q.shape[1],
        H=12,
        K=128,
        V=128,
        BT=64,
        BC=32,
        BK=64,
        BV=64,
        num_warps=4,
    )
    return out
