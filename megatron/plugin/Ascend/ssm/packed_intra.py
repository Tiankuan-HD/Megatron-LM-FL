# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Adapted from flash-linear-attention. See THIRD_PARTY_LICENSES.txt for the MIT license.

"""Packed 64-row KKT and triangular inverse for Ascend Gated DeltaNet."""

import torch
import triton
import triton.language as tl
from fla.ops.utils.op import exp2
from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM

# Keep the number of outstanding programs bounded for the split diagonal solve.
# The four diagonal programs serve one (chunk, head) pair together.
_SPLIT_GRID = min(8192, ASCEND_MAX_GRID_DIM)
_GATE_TILE = 16


@triton.jit(do_not_specialize=["T"])
def _kkt_rows64(
    k,
    g_h,
    beta_h,
    cu,
    pairs,
    A,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    BT: tl.constexpr,
    BR: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
):
    # A program produces complete output rows, including the upper triangle.
    pid = tl.program_id(0)
    slot = tl.program_id(1)
    h = slot // (BT // BR)
    row = slot % (BT // BR) * BR
    doc = tl.load(pairs + pid * 2).to(tl.int32)
    chunk = tl.load(pairs + pid * 2 + 1).to(tl.int32)
    start = tl.load(cu + doc).to(tl.int32) + chunk * BT
    left = tl.load(cu + doc + 1).to(tl.int32) - start
    if left <= row:
        return

    base = k + (start * H + h // (HV // H)) * K
    gram = tl.zeros((BR, BT), dtype=tl.float32)
    for slab in tl.static_range(2):
        p_i = tl.make_block_ptr(base, (left, K), (H * K, 1), (row, slab * BK), (BR, BK), (1, 0))
        a = tl.load(p_i, boundary_check=(0,), padding_option="zero")
        if BR == BT:
            b_k = a
        else:
            p_j = tl.make_block_ptr(base, (left, K), (H * K, 1), (0, slab * BK), (BT, BK), (1, 0))
            b_k = tl.load(p_j, boundary_check=(0,), padding_option="zero")
        gram += tl.dot(a, tl.trans(b_k), allow_tf32=False)

    # The small [H,T] transposes make all three vector reads contiguous.
    offset = h * T + start
    p_gi = tl.make_block_ptr(g_h + offset, (left,), (1,), (row,), (BR,), (0,))
    p_gj = tl.make_block_ptr(g_h + offset, (left,), (1,), (0,), (BT,), (0,))
    p_b = tl.make_block_ptr(beta_h + offset, (left,), (1,), (row,), (BR,), (0,))
    gi = tl.load(p_gi, boundary_check=(0,), padding_option="zero")
    gj = tl.load(p_gj, boundary_check=(0,), padding_option="zero")
    b = tl.load(p_b, boundary_check=(0,), padding_option="zero")
    ii = (row + tl.arange(0, BR)).to(tl.float32)
    jj = tl.arange(0, BT).to(tl.float32)
    lower = ii[:, None] > jj[None, :]
    # A valid row with j < i always has a valid column in the same document.
    diff = tl.where(lower, gi[:, None] - gj[None, :], 0.0)
    result = tl.where(lower, gram * exp2(diff) * b[:, None], 0.0)
    p_A = tl.make_block_ptr(
        A + (start * HV + h) * BT, (left, BT), (HV * BT, 1), (row, 0), (BR, BT), (1, 0)
    )
    tl.store(p_A, result, boundary_check=(0,))


def _launch_packed(k, g, beta, cu, pairs, A, *, grid, full_tile):
    _, T, H, K = k.shape
    _, _, HV, BT = A.shape
    # A full tile reuses each K slab for the transpose.
    programs = 1 if full_tile else 2
    step = grid // (HV * programs)
    g_h = g.transpose(1, 2).contiguous()
    beta_h = beta.transpose(1, 2).contiguous()
    for begin in range(0, len(pairs), step):
        group = pairs[begin : begin + step]
        _kkt_rows64[(len(group), HV * programs)](
            k, g_h, beta_h, cu, group, A, T, H, HV, BT, BT // programs, K, 64,
            num_warps=4, num_stages=1,
        )


@triton.jit
def _solve_diag(A, cu, pairs, H: tl.constexpr, BT: tl.constexpr):
    # The four independent 16x16 tiles overwrite disjoint regions of the private
    # FP32 Gram matrix. Preserve the row reduction and delay BF16 rounding.
    pid = tl.program_id(0)
    ix = tl.program_id(1)
    h = ix // 4
    col = (ix % 4) * 16
    doc = tl.load(pairs + pid * 2).to(tl.int32)
    chunk = tl.load(pairs + pid * 2 + 1).to(tl.int32)
    row = tl.load(cu + doc).to(tl.int32) + chunk * BT + col
    left = tl.load(cu + doc + 1).to(tl.int32) - row
    if left <= 0:
        return
    p = tl.make_block_ptr(
        A + (row * H + h) * BT, (left, BT), (H * BT, 1), (0, col), (16, 16), (1, 0)
    )
    x = tl.load(p, boundary_check=(0,), padding_option="zero").to(tl.float32)
    o_i = tl.arange(0, 16)
    raw = tl.reshape(x, (256,))
    inv = -tl.where(o_i[:, None] > o_i[None, :], x, 0)
    for i in range(2, min(16, left)):
        a = -tl.extract_slice(raw, (i * 16,), (16,), (1,))
        a = tl.where(o_i < i, a, 0.0)
        a += tl.sum(a[:, None] * inv, 0)
        inv = tl.where((o_i == i)[:, None], a, inv)
    inv += o_i[:, None] == o_i[None, :]
    tl.store(p, inv, boundary_check=(0,))


@triton.jit
def _inverse_rows64(
    A, Ai, cu_seqlens, chunk_indices, H: tl.constexpr, BT: tl.constexpr, DIAG_SOLVED: tl.constexpr
):
    i_t = tl.program_id(0)
    i_h = tl.program_id(1)
    i_n = tl.load(chunk_indices + i_t * 2).to(tl.int32)
    i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32)
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    T = tl.load(cu_seqlens + i_n + 1).to(tl.int32) - bos

    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    A += (bos * H + i_h) * BT
    Ai += (bos * H + i_h) * BT

    p_A_11 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0))
    p_A_22 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0))
    p_A_33 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 32, 32), (16, 16), (1, 0))
    p_A_44 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 48, 48), (16, 16), (1, 0))
    b_Ai_11 = tl.load(p_A_11, boundary_check=(0, 1)).to(tl.float32)
    b_Ai_22 = tl.load(p_A_22, boundary_check=(0, 1)).to(tl.float32)
    b_Ai_33 = tl.load(p_A_33, boundary_check=(0, 1)).to(tl.float32)
    b_Ai_44 = tl.load(p_A_44, boundary_check=(0, 1)).to(tl.float32)

    # Only skip work already done by _solve_diag on the same stream.
    if not DIAG_SOLVED:
        # Keep immutable row sources separate from the evolving inverses.
        # A flat offset avoids dynamic two-dimensional slice strides.
        raw_11 = tl.reshape(b_Ai_11, (256,))
        raw_22 = tl.reshape(b_Ai_22, (256,))
        raw_33 = tl.reshape(b_Ai_33, (256,))
        raw_44 = tl.reshape(b_Ai_44, (256,))

        b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
        b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)
        b_Ai_33 = -tl.where(m_A, b_Ai_33, 0)
        b_Ai_44 = -tl.where(m_A, b_Ai_44, 0)

        for i in range(2, min(16, T - i_t * BT)):
            b_a_11 = -tl.extract_slice(raw_11, (i * 16,), (16,), (1,))
            b_a_11 = tl.where(o_i < i, b_a_11, 0.0)
            b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
            b_Ai_11 = tl.where((o_i == i)[:, None], b_a_11, b_Ai_11)
        for i in range(16 + 2, min(32, T - i_t * BT)):
            b_a_22 = -tl.extract_slice(raw_22, ((i - 16) * 16,), (16,), (1,))
            b_a_22 = tl.where(o_i < i - 16, b_a_22, 0.0)
            b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
            b_Ai_22 = tl.where((o_i == i - 16)[:, None], b_a_22, b_Ai_22)
        for i in range(32 + 2, min(48, T - i_t * BT)):
            b_a_33 = -tl.extract_slice(raw_33, ((i - 32) * 16,), (16,), (1,))
            b_a_33 = tl.where(o_i < i - 32, b_a_33, 0.0)
            b_a_33 += tl.sum(b_a_33[:, None] * b_Ai_33, 0)
            b_Ai_33 = tl.where((o_i == i - 32)[:, None], b_a_33, b_Ai_33)
        for i in range(48 + 2, min(64, T - i_t * BT)):
            b_a_44 = -tl.extract_slice(raw_44, ((i - 48) * 16,), (16,), (1,))
            b_a_44 = tl.where(o_i < i - 48, b_a_44, 0.0)
            b_a_44 += tl.sum(b_a_44[:, None] * b_Ai_44, 0)
            b_Ai_44 = tl.where((o_i == i - 48)[:, None], b_a_44, b_Ai_44)
        b_Ai_11 += m_I
        b_Ai_22 += m_I
        b_Ai_33 += m_I
        b_Ai_44 += m_I

    p_A_21 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0))
    p_A_31 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 32, 0), (16, 16), (1, 0))
    p_A_32 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 32, 16), (16, 16), (1, 0))
    p_A_41 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 48, 0), (16, 16), (1, 0))
    p_A_42 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 48, 16), (16, 16), (1, 0))
    p_A_43 = tl.make_block_ptr(A, (T, BT), (H * BT, 1), (i_t * BT + 48, 32), (16, 16), (1, 0))
    b_A_21 = tl.load(p_A_21, boundary_check=(0, 1)).to(tl.float32)
    b_A_31 = tl.load(p_A_31, boundary_check=(0, 1)).to(tl.float32)
    b_A_32 = tl.load(p_A_32, boundary_check=(0, 1)).to(tl.float32)
    b_A_41 = tl.load(p_A_41, boundary_check=(0, 1)).to(tl.float32)
    b_A_42 = tl.load(p_A_42, boundary_check=(0, 1)).to(tl.float32)
    b_A_43 = tl.load(p_A_43, boundary_check=(0, 1)).to(tl.float32)

    b_Ai_21 = -tl.dot(
        tl.dot(b_Ai_22, b_A_21, input_precision="ieee"), b_Ai_11, input_precision="ieee"
    )
    b_Ai_32 = -tl.dot(
        tl.dot(b_Ai_33, b_A_32, input_precision="ieee"), b_Ai_22, input_precision="ieee"
    )
    b_Ai_43 = -tl.dot(
        tl.dot(b_Ai_44, b_A_43, input_precision="ieee"), b_Ai_33, input_precision="ieee"
    )
    b_Ai_31 = -tl.dot(
        b_Ai_33,
        tl.dot(b_A_31, b_Ai_11, input_precision="ieee")
        + tl.dot(b_A_32, b_Ai_21, input_precision="ieee"),
        input_precision="ieee",
    )
    b_Ai_42 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_42, b_Ai_22, input_precision="ieee")
        + tl.dot(b_A_43, b_Ai_32, input_precision="ieee"),
        input_precision="ieee",
    )
    b_Ai_41 = -tl.dot(
        b_Ai_44,
        tl.dot(b_A_41, b_Ai_11, input_precision="ieee")
        + tl.dot(b_A_42, b_Ai_21, input_precision="ieee")
        + tl.dot(b_A_43, b_Ai_31, input_precision="ieee"),
        input_precision="ieee",
    )

    p_Ai_11 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT, 0), (16, 16), (1, 0))
    p_Ai_22 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 16), (16, 16), (1, 0))
    p_Ai_33 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 32), (16, 16), (1, 0))
    p_Ai_44 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 48), (16, 16), (1, 0))
    p_Ai_21 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 16, 0), (16, 16), (1, 0))
    p_Ai_31 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 0), (16, 16), (1, 0))
    p_Ai_32 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 32, 16), (16, 16), (1, 0))
    p_Ai_41 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 0), (16, 16), (1, 0))
    p_Ai_42 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 16), (16, 16), (1, 0))
    p_Ai_43 = tl.make_block_ptr(Ai, (T, BT), (H * BT, 1), (i_t * BT + 48, 32), (16, 16), (1, 0))
    tl.store(
        p_Ai_11,
        b_Ai_11.to(p_Ai_11.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_22,
        b_Ai_22.to(p_Ai_22.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_33,
        b_Ai_33.to(p_Ai_33.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_44,
        b_Ai_44.to(p_Ai_44.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_21,
        b_Ai_21.to(p_Ai_21.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_31,
        b_Ai_31.to(p_Ai_31.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_32,
        b_Ai_32.to(p_Ai_32.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_41,
        b_Ai_41.to(p_Ai_41.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_42,
        b_Ai_42.to(p_Ai_42.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )
    tl.store(
        p_Ai_43,
        b_Ai_43.to(p_Ai_43.dtype.element_ty, fp_downcast_rounding="rtne"),
        boundary_check=(0, 1),
    )


def packed_inverse(
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu: torch.Tensor,
    pairs: torch.Tensor,
    *,
    split_diagonal: bool = False,
) -> torch.Tensor:
    """Compute the inverse WY factors for all packed chunks without a dense sequence mask."""
    batch, tokens, heads, head_dim = k.shape
    # KKT uses two 64-column slabs. The split solve schedules four diagonal
    # programs per head, the regular KKT schedules two half-chunk programs.
    if (
        batch != 1
        or head_dim != 128
        or not 0 < heads * (4 if split_diagonal else 2) <= ASCEND_MAX_GRID_DIM
    ):
        raise ValueError("Packed GDN requires one pack, 128-wide heads and a valid grid")
    gram = torch.empty((batch, tokens, heads, 64), device=k.device, dtype=torch.float32)
    inverse = torch.zeros_like(gram, dtype=k.dtype)
    if not len(pairs):
        return inverse
    grid = max(_SPLIT_GRID, 4 * heads) if split_diagonal else ASCEND_MAX_GRID_DIM
    _launch_packed(k, g, beta, cu, pairs, gram, grid=grid, full_tile=split_diagonal)
    if split_diagonal:
        step = grid // (heads * 4)
        for start in range(0, len(pairs), step):
            part = pairs[start : start + step]
            _solve_diag[(len(part), heads * 4)](gram, cu, part, heads, 64, num_warps=4)
    step = grid // heads
    for start in range(0, len(pairs), step):
        part = pairs[start : start + step]
        _inverse_rows64[(len(part), heads)](
            gram, inverse, cu, part, heads, 64, split_diagonal, num_warps=4
        )
    return inverse


@triton.jit
def _gate_scan(g, out, cu, pairs, scale, REVERSE: tl.constexpr, H: tl.constexpr, BH: tl.constexpr):
    # Start a fresh scan for each document chunk, including its partial head tile.
    slot = tl.program_id(0)
    head = tl.program_id(1) * BH
    doc = tl.load(pairs + slot * 2).to(tl.int32)
    block = tl.load(pairs + slot * 2 + 1).to(tl.int32)
    start = tl.load(cu + doc).to(tl.int32) + block * 64
    left = tl.load(cu + doc + 1).to(tl.int32) - start
    p = tl.make_block_ptr(g + start * H, (left, H), (H, 1), (0, head), (64, BH), (1, 0))
    values = tl.load(p, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
    scan = tl.cumsum(values, axis=0)
    if REVERSE:
        scan = -scan + tl.sum(values, axis=0)[None, :] + values
    else:
        scan = scan * scale
    y = tl.make_block_ptr(out + start * H, (left, H), (H, 1), (0, head), (64, BH), (1, 0))
    tl.store(y, scan, boundary_check=(0, 1))


def packed_gate_scan(g, cu, pairs, *, scale=1.0, reverse=False):
    """Compute the FP32 gate prefix or its adjoint for packed BTH gates."""
    heads = g.shape[2]
    tiles = triton.cdiv(heads, _GATE_TILE)
    if not 0 < tiles <= ASCEND_MAX_GRID_DIM:
        raise ValueError("Packed gate scan requires a nonempty head grid within device limits")
    out = torch.empty_like(g)
    step = ASCEND_MAX_GRID_DIM // tiles
    for start in range(0, len(pairs), step):
        part = pairs[start : start + step]
        _gate_scan[(len(part), tiles)](
            g, out, cu, part, scale, reverse, heads, _GATE_TILE, num_warps=4, num_stages=1
        )
    return out
