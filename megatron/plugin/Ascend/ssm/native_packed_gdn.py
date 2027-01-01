"""Packed GDN on 910C with the Megatron/FLA forward and five AscendC gradient ops."""

import json
import logging
import os
import threading
import weakref
from dataclasses import dataclass
from functools import lru_cache
from importlib import util
from pathlib import Path

import torch

from .packed_compat import supports_fla

# Only the 910C family has a validated packed AscendC binary set.
_OPP_TARGET = "ascend910_93"
_DEVICE_PREFIXES = ("Ascend910_93", "Ascend910C")
_CHUNK_SIZE = 64
_HEAD_DIM = 128  # Two 64-column K slabs, two 64-column V tiles.
_SCALE = _HEAD_DIM**-0.5
_INDEX_MAX = torch.iinfo(torch.int32).max
# Check the actual packed kernel variants, including the gradient outputs. The
# wheel can be built with only a subset of the operators at the same version.
_OPS = {
    "chunk_bwd_dv_local": (("q", "k", "d_o", "g", "A"), ("d_v",)),
    "chunk_gated_delta_rule_bwd_dhu": (("q", "k", "w", "d_o", "dv", "g"), ("dh", "dv2")),
    "chunk_bwd_dqkwg": (("q", "k", "v", "g", "h", "dox", "dh", "dv"), ("dq", "dk", "dw", "dg")),
    "prepare_wy_repr_bwd_da": (("k", "v", "beta", "A", "dw", "du", "g"), ("dA",)),
    "prepare_wy_repr_bwd_full": (
        ("k", "v", "beta", "A", "dA", "dw", "du", "g"),
        ("dk", "dv", "dbeta", "dg"),
    ),
}
_FP32 = {"g", "beta", "dg", "dbeta"}
_FALSE_OPTIONS = ("head_first", "output_final_state", "use_qk_l2norm_in_kernel")
_OPTIONS = frozenset(("g", "beta", "cu_seqlens", "scale", "initial_state", *_FALSE_OPTIONS))
_local = threading.local()
_logger = logging.getLogger(__name__)


def _has_kernel(root, op):
    # The same op directory can contain only FP16 or BF16-gate variants.
    config = root / "config" / _OPP_TARGET / f"{op}.json"

    def required(names):
        return {(key, "float32" if key in _FP32 else "bfloat16") for key in names}

    inputs, outputs = map(required, _OPS[op])
    inputs.update((("cu_seqlens", "int64"), ("chunk_indices", "int64")))
    for entry in json.loads(config.read_text())["binList"]:
        if not inputs.issubset((x["name"], x["dtype"]) for x in entry["inputs"]):
            continue
        if not outputs.issubset((x["name"], x["dtype"]) for x in entry["outputs"]):
            continue
        info = (root / entry["binInfo"]["jsonFilePath"]).resolve()
        binary = info.with_suffix(".o")
        if (
            info.parent == root / _OPP_TARGET / op
            and info.is_file()
            and binary.is_file()
            and binary.stat().st_size > 0
        ):
            return True
    return False


def _ready(package):
    # CANN discovers OPP paths at startup. Importing an unprepared wheel can change
    # the process environment or remove a stale libopapi.so, even a dangling link.
    opp = package / "opp"
    vendor = opp / "vendors/fla_npu_transformer"
    lib = vendor / "op_api/lib/libcust_opapi.so"
    paths = os.getenv("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
    return (
        bool(os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_OPP_PATH"))
        and {str(opp), str(vendor)}.issubset(paths)
        and vendor.resolve() == vendor
        and lib.is_file()
        and lib.resolve().is_relative_to(package)
        and os.getenv("FLA_NPU_OP_API_LIB") == str(lib.resolve())
        and not os.path.lexists(lib.with_name("libopapi.so"))
        and all(_has_kernel(vendor / "op_impl/ai_core/tbe/kernel", op) for op in _OPS)
    )


@lru_cache(maxsize=1)
def _kernels():
    """Check the process's prebound wheel once, before launching any GDN work."""
    try:
        spec = util.find_spec("fla_npu")
        if not spec or not spec.origin:
            _logger.info("[Ascend GDN] fla_npu package unavailable")
            return None
        if not _ready(Path(spec.origin).resolve().parent):
            _logger.info("[Ascend GDN] OPP registration or packed kernel manifest incomplete")
            return None
    except (ImportError, OSError, KeyError, TypeError, ValueError) as error:
        _logger.info("[Ascend GDN] OPP preflight failed: %s", error)
        return None
    # Share the packed Triton ABI guard with the existing FLA path. Local build
    # labels do not establish whether the required AscendC kernels are present.
    if not supports_fla():
        _logger.info("[Ascend GDN] incompatible FLA Triton ABI")
        return None
    try:
        from fla_npu import load_ascendc_opapi_libraries
        from fla_npu.ops import ascendc

        libraries = load_ascendc_opapi_libraries()
    except (ImportError, OSError) as error:
        _logger.info("[Ascend GDN] optional AscendC API unavailable: %s", error)
        return None
    except RuntimeError as error:
        # This wheel wraps dlopen failures. Propagate unrelated initialization errors.
        if not isinstance(error.__cause__, OSError) or not str(error).startswith("Unable to load "):
            raise
        _logger.info("[Ascend GDN] %s", error)
        return None
    # Public wrappers can exist even if a wheel omits one of the ACLNN exports.
    # Check both phases here. A failure after forward must not retry backward.
    for op in _OPS:
        if not callable(getattr(ascendc, "npu_" + op, None)):
            _logger.info("[Ascend GDN] missing AscendC wrapper npu_%s", op)
            return None
        name = "aclnn" + "".join(word.capitalize() for word in op.split("_"))
        for symbol in (name + "GetWorkspaceSize", name):
            if not any(callable(getattr(lib, symbol, None)) for lib in libraries):
                _logger.info("[Ascend GDN] missing ACLNN export %s", symbol)
                return None
    return ascendc


def _supports_training(layer, kw, heads):
    # Core has already expanded local Q/K to match V. Require a whole number of
    # key groups per TP rank, independently of the model's global head counts.
    cfg = layer.config
    tp = getattr(layer, "tp_size", None)
    keys = getattr(cfg, "linear_num_key_heads", None)
    values = getattr(cfg, "linear_num_value_heads", None)
    scale = kw.get("scale")
    return (
        getattr(layer, "training", False)
        and getattr(layer, "use_qk_l2norm", False)
        and all(type(n) is int and n > 0 for n in (tp, keys, values))
        and tp == getattr(cfg, "tensor_model_parallel_size", None)
        and keys % tp == 0
        and values % keys == 0
        and values == heads * tp
        and getattr(layer, "cp_size", None) == getattr(cfg, "context_parallel_size", 1) == 1
        and getattr(cfg, "linear_key_head_dim", None) == _HEAD_DIM
        and getattr(cfg, "linear_value_head_dim", None) == _HEAD_DIM
        and not cfg.deterministic_mode
        and getattr(cfg, "bf16", False)
        and getattr(cfg, "params_dtype", None) == torch.bfloat16
        and not any(getattr(cfg, key, None) for key in ("fp16", "fp8", "fp4"))
        and _OPTIONS.issuperset(kw)
        and kw.get("initial_state") is None
        and all(kw.get(key, False) is False for key in _FALSE_OPTIONS)
        and (scale is None or (type(scale) is float and scale == _SCALE))
    )


def _plain(x, device):
    return (
        type(x) is torch.Tensor
        and x.device == device
        and x.layout == torch.strided
        and not x.is_nested
        and not x.is_inference()
        and not x.is_neg()
        and x.is_contiguous()
        and not x.has_names()
        and torch.autograd.forward_ad.unpack_dual(x).tangent is None
    )


@lru_cache(maxsize=1)
def _fla_grid_limit():
    """Validate the actual packed FLA helpers before committing to native execution."""
    if not supports_fla():
        return 0
    try:
        from fla.ops.common.backends.triton_ascend.chunk_delta_h import (
            _launch_fwd_h_kernel,
            chunk_gated_delta_rule_fwd_h_npu,
        )
        from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_bwd_dhu
        from fla.ops.common.chunk_o import chunk_fwd_o
        from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
        from fla.ops.utils import prepare_chunk_offsets
        from fla.ops.utils.constant import RCP_LN2
        from fla.ops.utils.op import exp2
        from fla.utils.ascend_ub_manager import ASCEND_MAX_GRID_DIM
    except (ImportError, OSError):
        return 0
    if type(ASCEND_MAX_GRID_DIM) is not int or ASCEND_MAX_GRID_DIM <= 0:
        return 0
    if not isinstance(RCP_LN2, float) or RCP_LN2 <= 0:
        return 0
    helpers = (
        _launch_fwd_h_kernel,
        chunk_gated_delta_rule_fwd_h_npu,
        chunk_gated_delta_rule_bwd_dhu,
        prepare_chunk_offsets,
        chunk_fwd_o,
        recompute_w_u_fwd,
        exp2,
    )
    return ASCEND_MAX_GRID_DIM if all(map(callable, helpers)) else 0


def _native_stream(device, tensors):
    if device.type != "npu":
        return None
    from megatron.plugin.platform import get_platform

    platform = get_platform()
    index = device.index
    if (
        platform.platform_name() != "npu"
        or platform.current_device() != index
        or platform.is_current_stream_capturing()
    ):
        return None
    name = getattr(platform.get_device_properties(index), "name", None)
    if (
        not isinstance(name, str)
        or not name.startswith(_DEVICE_PREFIXES)
        or not all(platform.has_plain_storage(x) for x in tensors)
        or (torch.is_autocast_enabled("npu") and torch.get_autocast_dtype("npu") != torch.bfloat16)
    ):
        return None
    # Each chunk needs four independently scheduled diagonal solves per head.
    if tensors[0].shape[2] * 4 > _fla_grid_limit():
        return None
    return platform.current_stream(index)


@dataclass(frozen=True, eq=False)
class _Plan:
    ac: object
    bounds: tuple
    flat: tuple
    indices: torch.Tensor

    def run(self, q, k, v, g, beta, cu):
        return _NativePackedGDN.apply(q, k, v, g, beta, cu, self)


def prepare_native(layer, q, k, v, kw):
    """Validate both automatic and explicitly requested native execution before launch."""
    g, beta, cu = kw.get("g"), kw.get("beta"), kw.get("cu_seqlens")
    tensors = (q, k, v, g, beta, cu)
    if (
        type(q) is not torch.Tensor
        or q.ndim != 4
        or not _supports_training(layer, kw, q.shape[2])
        or torch.is_inference_mode_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or os.getenv("FLA_DISABLE_BACKEND_DISPATCH") == "1"
        or not all(_plain(x, q.device) for x in tensors)
        or q.shape != k.shape
        or q.shape != v.shape
        or q.shape[0] != 1
        or q.shape[1] <= 0
        or q.shape[3] != _HEAD_DIM
        # FLA's masked loads form signed offsets even for the partial last tile.
        or (q.shape[1] + _CHUNK_SIZE - 1) * q.shape[2] * _HEAD_DIM > _INDEX_MAX
        or g.shape != q.shape[:3]
        or beta.shape != g.shape
        or not (q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16)
        or g.dtype != torch.float32
        or cu.dtype not in (torch.int32, torch.int64)
        or cu.ndim != 1
        or not 2 <= cu.numel() <= q.shape[1] + 1
    ):
        return None
    # Every nonempty document needs at least one [H, K, V] state. Check this
    # lower bound before the host copy and the exact chunk count before launch.
    max_chunks = _INDEX_MAX // (q.shape[2] * _HEAD_DIM * _HEAD_DIM)
    if cu.numel() - 1 > max_chunks:
        return None
    stream = _native_stream(q.device, tensors)
    if stream is None:
        return None
    ac = _kernels()
    if ac is None:
        return None

    # Reuse one host read per pack on the producer stream. Identity protects against
    # recycled storage and the version catches in-place changes between batches.
    key = (cu._version, q.shape, q.device, stream)
    last = getattr(_local, "last", None)
    if last is not None and last[0]() is cu and last[1] == key and last[2].ac is ac:
        return last[2]
    bounds = tuple(cu.detach().cpu().tolist())
    if bounds[0] != 0 or bounds[-1] != q.shape[1]:
        return None
    if any(b <= a for a, b in zip(bounds, bounds[1:])):
        return None
    counts = [(b - a + _CHUNK_SIZE - 1) // _CHUNK_SIZE for a, b in zip(bounds, bounds[1:])]
    if sum(counts) > max_chunks:
        return None
    # AscendC consumes flat host pairs. FLA consumes the same pairs as [NT, 2].
    pairs = [(doc, chunk) for doc, count in enumerate(counts) for chunk in range(count)]
    flat = tuple(x for pair in pairs for x in pair)
    plan = _Plan(ac, bounds, flat, cu.new_tensor(pairs))
    _local.last = (weakref.ref(cu), key, plan)
    return plan


def _swap(x):
    """Convert between FLA's BTH... and AscendC's contiguous BHT... layouts."""
    return x.transpose(1, 2).contiguous()


class _NativePackedGDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, cu, plan):
        from fla.ops.common.chunk_o import chunk_fwd_o
        from fla.ops.gated_delta_rule.wy_fast import recompute_w_u_fwd
        from fla.ops.utils.constant import RCP_LN2

        from megatron.plugin.Ascend.tensor_parallel.recompute import active_replay

        from .packed_h import packed_state_forward
        from .packed_intra import packed_gate_scan, packed_inverse

        # FLA caches state offsets by identity. A view refreshes that key while
        # sharing the version counter checked during backward.
        if cu._version:
            cu = cu.view_as(cu)
        packed = dict(cu_seqlens=cu, chunk_indices=plan.indices)
        g2 = packed_gate_scan(g, cu, plan.indices, scale=RCP_LN2)

        # Keep the MG triangular solve for weakly decaying, correlated keys.
        # Replay only the inverse. WY and states belong to this autograd context.
        def solve():
            return packed_inverse(k, g2, beta, cu, plan.indices, split_diagonal=True)

        recording = active_replay()
        if recording is None:
            inverse = solve()
        else:
            layout = tuple((t.device, t.dtype, t.shape, t.stride()) for t in (k, g2, beta))
            key = (layout, plan.bounds, cu._version)
            inverse = recording.apply("gdn", key, solve)
        w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=inverse, g=g2, **packed)
        h, v_new, _ = packed_state_forward(k=k, w=w, u=u, g=g2, chunk_size=_CHUNK_SIZE, **packed)
        out = chunk_fwd_o(
            q=q, k=k, v=v_new, h=h, g=g2, scale=_SCALE, chunk_size=_CHUNK_SIZE, **packed
        )
        ctx.save_for_backward(q, k, v, g2, beta, inverse, cu, plan.indices, w, h, v_new)
        ctx.ac = plan.ac
        ctx.packed = dict(cu_seqlens=plan.bounds, chunk_indices=plan.flat)
        return out.to(q.dtype)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, do):
        from fla.ops.utils.constant import RCP_LN2

        from .packed_intra import packed_gate_scan

        q, k, v, g2, beta, inverse, cu, indices, w, h, v_new = ctx.saved_tensors
        ac, packed = ctx.ac, ctx.packed
        # AscendC expects natural-log cumulative gates and FP32 beta. Use the
        # saved base-two scan so that both directions share its rounding.
        g, b, a = _swap(g2 / RCP_LN2), _swap(beta).float(), _swap(inverse)
        q, k, v, w, h, v_new, do = map(_swap, (q, k, v, w, h, v_new, do))
        dv = ac.npu_chunk_bwd_dv_local(q, k, do, g, _SCALE, _CHUNK_SIZE, A=a, **packed)
        dh, _, du = ac.npu_chunk_gated_delta_rule_bwd_dhu(
            q, k, w, do, dv, _SCALE, _CHUNK_SIZE, g=g, h0=None, dht=None,
            use_exp2=False, transpose_state_layout=False, **packed,
        )
        del dv, w
        # The output path uses residual values. WY differentiates the original V.
        dq, dk, dw, dg = ac.npu_chunk_bwd_dqkwg(
            q, k, v_new, g, h, do, dh, du, _CHUNK_SIZE, w=None, scale=_SCALE,
            use_exp2=False, transpose_state_layout=False, **packed,
        )
        del h, v_new, dh, do
        da = ac.npu_prepare_wy_repr_bwd_da(k, v, b, a, dw, du, g, chunk_size=_CHUNK_SIZE, **packed)
        dk2, dv, db, dg2 = ac.npu_prepare_wy_repr_bwd_full(
            k, v, b, a, da, dw, du, g, _CHUNK_SIZE, **packed
        )
        del da, dw, du
        # Accumulate into private outputs in BF16 (dk) and FP32 (dg). The gate
        # derivative is already in natural units, so the reverse scan is unscaled.
        dk.add_(dk2)
        dg.add_(dg2)
        del dk2, dg2
        dg = packed_gate_scan(_swap(dg), cu, indices, reverse=True)
        return _swap(dq), _swap(dk), _swap(dv), dg, _swap(db).to(beta.dtype), None, None
