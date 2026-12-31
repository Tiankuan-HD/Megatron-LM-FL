# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
"""Per-head, non-affine query normalization on 910C. Only full 16-row tiles."""

import triton
import triton.language as tl


@triton.jit
def _bf16(x):
    # Preserve the rounding points of the unfused PyTorch BF16 expression.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit(do_not_specialize=["tiles"])
def query_rms_forward(q, out, inv, eps, tiles):
    for t in range(tl.program_id(0), tiles, tl.num_programs(0)):
        rows = t * 16 + tl.arange(0, 16)
        offsets = rows[:, None] * 512 + tl.arange(0, 512)[None, :]
        x = tl.load(q + offsets).to(tl.float32)
        mean = _bf16(tl.sum(_bf16(x * x), 1) * (1.0 / 512))
        r = _bf16(1.0 / tl.sqrt(_bf16(mean + eps)))
        tl.store(inv + rows, r)
        tl.store(out + offsets, x * r[:, None])


@triton.jit(do_not_specialize=["tiles"])
def query_rms_backward(q, grad, inv, dq, tiles):
    for t in range(tl.program_id(0), tiles, tl.num_programs(0)):
        rows = t * 16 + tl.arange(0, 16)
        offsets = rows[:, None] * 512 + tl.arange(0, 512)[None, :]
        x = tl.load(q + offsets).to(tl.float32)
        dy = tl.load(grad + offsets).to(tl.float32)
        r = tl.load(inv + rows).to(tl.float32)
        dr = _bf16(tl.sum(_bf16(dy * x), 1))
        # rsqrt backward uses pow(3), rounded once, then mean and square backward.
        dm = _bf16(-0.5 * dr * _bf16(r * r * r))
        ds = _bf16(dm * (1.0 / 512))
        dx = _bf16(dy * r[:, None]) + _bf16((2.0 * x) * ds[:, None])
        tl.store(dq + offsets, dx)
