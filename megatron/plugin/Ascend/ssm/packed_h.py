# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# THIRD_PARTY_LICENSES.txt file in this directory.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

"""Packed GDN recurrence adapted from FLA's Ascend chunk_delta_h backend."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from fla.ops.common.backends.triton_ascend.chunk_delta_h import _get_bv, _launch_fwd_h_kernel
from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h_npu as _fla_fwd_h,
)
from fla.ops.utils import prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.op import exp2
from fla.utils import input_guard


@triton.jit(do_not_specialize=["T"])
def _chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu(
    k,
    v,
    w,
    v_new,
    g,
    h,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    V_OFFSET: tl.constexpr,
    NH_OFFSET: tl.constexpr,
):
    i_v = tl.program_id(0) + V_OFFSET
    i_nh = tl.program_id(1) + NH_OFFSET
    i_n, i_h = (i_nh // HV, i_nh % HV)
    bos, eos = (tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32))
    # Use the full packed length as the head stride before switching to document length.
    g += (i_h * T + bos).to(tl.int64)
    T = eos - bos
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    h += (boh * HV + i_h).to(tl.int64) * K * V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    v_new += (bos * HV + i_h).to(tl.int64) * V

    # Accumulate the two 64-row key tiles independently, in FLA reduction order.
    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        p_h1 = tl.make_block_ptr(
            h + i_t_int64 * HV * K * V, (K, V), (V, 1), (0, i_v * BV), (64, BV), (1, 0)
        )
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), boundary_check=(0, 1))
        p_h2 = tl.make_block_ptr(
            h + i_t_int64 * HV * K * V, (K, V), (V, 1), (64, i_v * BV), (64, BV), (1, 0)
        )
        tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), boundary_check=(0, 1))
        p_w = tl.make_block_ptr(w, (T, K), (HV * K, 1), (i_t * BT, 0), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v = tl.dot(b_w, b_h1.to(b_w.dtype), allow_tf32=False)
        p_w = tl.make_block_ptr(w, (T, K), (HV * K, 1), (i_t * BT, 64), (BT, 64), (1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1))
        b_v += tl.dot(b_w, b_h2.to(b_w.dtype), allow_tf32=False)
        p_v = tl.make_block_ptr(v, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        b_v = tl.load(p_v, boundary_check=(0, 1)) - b_v
        p_vn = tl.make_block_ptr(v_new, (T, V), (HV * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0))
        tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), boundary_check=(0, 1))

        # The gate and the last valid token must belong to the same document.
        last_idx = min((i_t + 1) * BT, T) - 1
        m_t = i_t * BT + tl.arange(0, BT) < T
        b_g_last = tl.load(g + last_idx).to(tl.float32)
        p_g = tl.make_block_ptr(g, (T,), (1,), (i_t * BT,), (BT,), (0,))
        b_g = tl.load(p_g, boundary_check=(0,)).to(tl.float32)
        b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
        b_g_last = exp2(b_g_last)
        b_h1 *= b_g_last
        b_h2 *= b_g_last
        b_v = b_v.to(k.dtype.element_ty)
        p_k = tl.make_block_ptr(k, (K, T), (1, H * K), (0, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h1 += tl.dot(b_k, b_v, allow_tf32=False)
        p_k = tl.make_block_ptr(k, (K, T), (1, H * K), (64, i_t * BT), (64, BT), (0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1))
        b_h2 += tl.dot(b_k, b_v, allow_tf32=False)


@input_guard
def chunk_gated_delta_rule_fwd_h_npu(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    cu_seqlens_cpu: torch.LongTensor | None = None,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Read each head's gate contiguously during the packed 128-wide recurrence."""
    if not (
        k.device.type == "npu"
        and cu_seqlens is not None
        and len(cu_seqlens) > 1
        and chunk_size == 64
        and gk is None
        and g is not None
        and initial_state is None
        and not output_final_state
        and save_new_value
        and not state_v_first
        and k.shape == w.shape == u.shape
        and k.shape[0] == 1
        and k.shape[2:] == (12, 128)
        and 0 < k.shape[1] <= 65536
        and k.dtype == w.dtype == u.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and g.shape == k.shape[:3]
    ):
        return _fla_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            gk=gk,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            save_new_value=save_new_value,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            chunk_indices=chunk_indices,
        )

    batch, tokens, heads, width = k.shape
    if chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    h = k.new_empty(batch, len(chunk_indices), heads, width, width)
    v_new = torch.empty_like(u)
    bv = _get_bv(width, width)
    _launch_fwd_h_kernel(
        _chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu,
        nv_chunks=triton.cdiv(width, bv),
        nh_total=(len(cu_seqlens) - 1) * heads,
        kernel_kwargs=dict(
            k=k,
            v=u,
            w=w,
            v_new=v_new,
            g=g.transpose(1, 2).contiguous(),
            h=h,
            cu_seqlens=cu_seqlens,
            chunk_offsets=prepare_chunk_offsets(cu_seqlens, chunk_size),
            T=tokens,
            H=heads,
            HV=heads,
            K=width,
            V=width,
            BT=chunk_size,
            BV=bv,
        ),
    )
    return h, v_new, None
