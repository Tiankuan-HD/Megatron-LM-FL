# Copyright (c) 2026, FlagOS Contributors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Four-stream, 512- or 4096-wide mHC with Megatron's outside-root RMS epsilon on 910C."""

import torch
import triton
import triton.language as tl

from megatron.plugin.platform import get_platform


@triton.jit
def _transpose(x):
    # Each entry of the 4x4 matrix is a vector of independent tokens.
    return (
        x[0],
        x[4],
        x[8],
        x[12],
        x[1],
        x[5],
        x[9],
        x[13],
        x[2],
        x[6],
        x[10],
        x[14],
        x[3],
        x[7],
        x[11],
        x[15],
    )


@triton.jit
def _normalize(x, divisors, rows, offset, r, mask, eps: tl.constexpr, save: tl.constexpr):
    out = ()
    for j in tl.static_range(4):
        a, b, c, d = x[j * 4], x[j * 4 + 1], x[j * 4 + 2], x[j * 4 + 3]
        divisor = (a + b) + (c + d) + eps
        if save:
            tl.store(divisors + (offset + j) * rows + r, divisor, mask)
        inv = 1.0 / divisor
        out = out + (a * inv, b * inv, c * inv, d * inv)
    return _transpose(out)


@triton.jit
def _normalize_backward(x, g, divisors, rows, offset, r, mask):
    # y = x / s, s = sum(x) + eps. Recover x from y and s while computing
    # dx = (dy - dot(y, dy)) / s. This avoids saving 39 full mixing matrices.
    out = ()
    dg = ()
    for j in tl.static_range(4):
        a, b, c, d = x[j * 4], x[j * 4 + 1], x[j * 4 + 2], x[j * 4 + 3]
        u, v, w, z = g[j * 4], g[j * 4 + 1], g[j * 4 + 2], g[j * 4 + 3]
        scale = tl.load(divisors + (offset + j) * rows + r, mask, 1.0)
        inv = 1.0 / scale
        dot = (a * u + b * v) + (c * w + d * z)
        dg = dg + ((u - dot) * inv, (v - dot) * inv, (w - dot) * inv, (z - dot) * inv)
        out = out + (a * scale, b * scale, c * scale, d * scale)
    return _transpose(out), _transpose(dg)


@triton.jit(do_not_specialize=['rows'])
def _sinkhorn(
    logits, result, divisors, rows, eps: tl.constexpr, save: tl.constexpr, block: tl.constexpr
):
    r = tl.program_id(0) * block + tl.arange(0, block)
    mask = r < rows
    values = ()
    for j in tl.static_range(4):
        a = tl.load(logits + (4 * j) * rows + r, mask, 0.0)
        b = tl.load(logits + (4 * j + 1) * rows + r, mask, 0.0)
        c = tl.load(logits + (4 * j + 2) * rows + r, mask, 0.0)
        d = tl.load(logits + (4 * j + 3) * rows + r, mask, 0.0)
        h = tl.maximum(tl.maximum(a, b), tl.maximum(c, d))
        a, b, c, d = tl.exp(a - h), tl.exp(b - h), tl.exp(c - h), tl.exp(d - h)
        inv = 1.0 / ((a + b) + (c + d))
        values = values + (a * inv + eps, b * inv + eps, c * inv + eps, d * inv + eps)
    # The first row step is a softmax. Alternate axes for the remaining 39 steps.
    x = _normalize(_transpose(values), divisors, rows, 0, r, mask, eps, save)
    for p in range(1, 20):
        x = _normalize(x, divisors, rows, p * 8 - 4, r, mask, eps, save)
        x = _normalize(x, divisors, rows, p * 8, r, mask, eps, save)
    for i in tl.static_range(16):
        tl.store(result + i * rows + r, x[i], mask)


@triton.jit(do_not_specialize=['rows'])
def _sinkhorn_backward(
    grad, dlogits, result, divisors, rows, eps: tl.constexpr, block: tl.constexpr
):
    r = tl.program_id(0) * block + tl.arange(0, block)
    mask = r < rows
    values = ()
    grads = ()
    for i in tl.static_range(16):
        values = values + (tl.load(result + i * rows + r, mask, 0.0),)
        grads = grads + (tl.load(grad + i * rows + r, mask, 0.0),)
    x = _transpose(values)
    g = _transpose(grads)
    for p in range(19, 0, -1):
        x, g = _normalize_backward(x, g, divisors, rows, p * 8, r, mask)
        x, g = _normalize_backward(x, g, divisors, rows, p * 8 - 4, r, mask)
    x, g = _normalize_backward(x, g, divisors, rows, 0, r, mask)
    for j in tl.static_range(4):
        a, b, c, d = x[j * 4] - eps, x[j * 4 + 1] - eps, x[j * 4 + 2] - eps, x[j * 4 + 3] - eps
        u, v, w, z = g[j * 4], g[j * 4 + 1], g[j * 4 + 2], g[j * 4 + 3]
        dot = (a * u + b * v) + (c * w + d * z)
        tl.store(dlogits + (4 * j) * rows + r, (u - dot) * a, mask)
        tl.store(dlogits + (4 * j + 1) * rows + r, (v - dot) * b, mask)
        tl.store(dlogits + (4 * j + 2) * rows + r, (w - dot) * c, mask)
        tl.store(dlogits + (4 * j + 3) * rows + r, (z - dot) * d, mask)


@triton.jit
def _row_range(rows):
    # Assign contiguous tokens to each core for the wide FP32 memory transfers.
    count = tl.cdiv(rows, tl.num_programs(0))
    start = tl.program_id(0) * count
    return start, tl.minimum(start + count, rows)


@triton.jit(do_not_specialize=['rows'])
def _cast_and_rms(X, F, R, rows, width: tl.constexpr):
    cols = tl.arange(0, width)
    start, end = _row_range(rows)
    for i in range(start, end):
        total = tl.full((width,), 0.0, tl.float32)
        for j in tl.static_range(4):
            ofs = (i * 4 + j) * width + cols
            x = tl.load(X + ofs).to(tl.float32)
            tl.store(F + ofs, x)
            total += x * x
        tl.store(R + i, tl.sqrt(tl.sum(total, 0) / (4 * width)))


@triton.jit(do_not_specialize=['rows'])
def _aggregate(X, H, Y, rows, width: tl.constexpr):
    cols = tl.arange(0, width)
    for i in range(tl.program_id(0), rows, tl.num_programs(0)):
        total = tl.full((width,), 0.0, tl.float32)
        for j in tl.static_range(4):
            x = tl.load(X + (i * 4 + j) * width + cols).to(tl.float32)
            hp = tl.load(H + i * 4 + j)
            # Match native_h_aggregate's product rounding before the reduction.
            total += (x * hp).to(X.dtype.element_ty).to(tl.float32)
        tl.store(Y + i * width + cols, total)


@triton.jit(do_not_specialize=['rows'])
def _cast_and_grad_pre(X, G, DP, F, rows, width: tl.constexpr):
    cols = tl.arange(0, width)
    # Each stream owns a complete reduction. Keep the product and sum rounding intact.
    for j in range(tl.program_id(0), rows * 4, tl.num_programs(0)):
        g = tl.load(G + (j // 4) * width + cols).to(tl.float32)
        ofs = j * width + cols
        x = tl.load(X + ofs).to(tl.float32)
        tl.store(F + ofs, x)
        product = (g * x).to(X.dtype.element_ty).to(tl.float32)
        tl.store(DP + j, tl.sum(product, 0).to(X.dtype.element_ty).to(tl.float32))


@triton.jit(do_not_specialize=['rows'])
def _grad_input(X, G, H, GX, DR, R, DX, rows, width: tl.constexpr):
    cols = tl.arange(0, width)
    start, end = _row_range(rows)
    for i in range(start, end):
        g = tl.load(G + i * width + cols).to(tl.float32)
        r = tl.load(R + i)
        # vector_norm has a zero derivative on an all-zero row.
        dr = tl.where(r > 0, tl.load(DR + i) / (r * (4 * width)), 0.0)
        for j in range(4):
            ofs = (i * 4 + j) * width + cols
            x = tl.load(X + ofs).to(tl.float32)
            dp = tl.load(GX + ofs)
            h = tl.load(H + i * 4 + j)
            proj = (dp + x * dr).to(X.dtype.element_ty).to(tl.float32)
            agg = (h * g).to(X.dtype.element_ty).to(tl.float32)
            tl.store(DX + ofs, proj + agg)


class _PreSinkhorn(torch.autograd.Function):
    """Keep the original low-precision residual and small FP32 mapping state."""

    @staticmethod
    def forward(ctx, x, weight, scales, bias, norm_eps, eps, save):
        rows, _, width = x.shape
        grid = (min(get_platform().get_vector_core_count(x.device.index), rows),)
        promoted = x.new_empty((rows, 4 * width), dtype=torch.float32)
        rms = promoted.new_empty((rows, 1))
        _cast_and_rms[grid](x, promoted, rms, rows, width)
        proj = promoted @ weight.T
        del promoted
        alpha = torch.cat((scales[0].expand(4), scales[1].expand(4), scales[2].expand(16)))
        h = (proj * alpha) / (rms + norm_eps) + bias
        sigmoid = h[:, :8].sigmoid()
        pre = (sigmoid[:, :4] + eps).to(x.dtype).float().contiguous()
        aggregated = x.new_empty((rows, width))
        _aggregate[grid](x, pre, aggregated, rows, width)
        logits = h[:, 8:].T.contiguous()
        res = torch.empty_like(logits)
        divisors = x.new_empty((39, 4, rows), dtype=torch.float32) if save else None
        _sinkhorn[(triton.cdiv(rows, 128),)](logits, res, divisors, rows, eps, save, 128)
        if save:
            ctx.save_for_backward(x, weight, rms, proj, alpha, sigmoid, pre, res, divisors)
            ctx.grid, ctx.norm_eps, ctx.eps = grid, norm_eps, eps
        return aggregated, sigmoid[:, 4:] * 2, res.T.contiguous()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_in, grad_post, grad_res):
        x, weight, rms, proj, alpha, sigmoid, pre, res, divisors = ctx.saved_tensors
        rows, _, width = x.shape
        dlogits = torch.empty_like(res)
        _sinkhorn_backward[(triton.cdiv(rows, 128),)](
            grad_res.T.contiguous(), dlogits, res, divisors, rows, ctx.eps, 128
        )
        # Recreate the FP32 input during the dH_pre reduction for the weight gradient.
        # Keeping it from forward would cost 256 MiB per 4096-token activation.
        grad_in = grad_in.contiguous()
        promoted = x.new_empty((rows, 4 * width), dtype=torch.float32)
        dpre = torch.empty_like(pre)
        _cast_and_grad_pre[ctx.grid](x, grad_in, dpre, promoted, rows, width)
        ds = sigmoid * (1.0 - sigmoid) * torch.cat((dpre, grad_post * 2), -1)
        dh = torch.cat((ds, dlogits.T), -1)
        denom = rms + ctx.norm_eps
        scaled = dh / denom
        dp = scaled * alpha
        dw = dp.T @ promoted
        del promoted
        gx = dp @ weight
        # Match the quotient's VJP before summing across the 24 gates. Moving the
        # division after the sum loses small differences against the projection.
        dr = -(dh * ((proj * alpha / denom) / denom)).sum(-1, True)
        dx = torch.empty_like(x)
        _grad_input[ctx.grid](x, grad_in, pre, gx, dr, rms, dx, rows, width)
        da = (scaled * proj).sum(0)
        dscales = torch.stack((da[:4].sum(), da[4:8].sum(), da[8:].sum()))
        return dx, dw, dscales, dh.sum(0), None, None, None


def pre_sinkhorn(x, weight, scales, bias, norm_eps, eps):
    """One row per token. The caller validates the 4-stream, 20-iteration layout."""
    save = torch.is_grad_enabled() and any(v.requires_grad for v in (x, weight, scales, bias))
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _PreSinkhorn.apply(x, weight, scales, bias, norm_eps, eps, save)
