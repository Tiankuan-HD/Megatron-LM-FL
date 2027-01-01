"""Checkpoint-local activation replay for packed BF16 training.

The public TE checkpoint runs both passes with the Megatron RNG tracker.
Automatic MoE replay shares up to half the estimated headroom between local FA and GDN
entries. MG_ASCEND_MOE_FA_REPLAY_MAX_MIB sets the per-rank cap (default 8192).
MG_ASCEND_MOE_FA_REPLAY=1 keeps the explicit, capacity-checked budget. Zero
restores the original MoE checkpoint implementation.
"""

import atexit
import logging
import os
import weakref
from collections import Counter, deque
from contextvars import ContextVar
from functools import wraps
from threading import Lock
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten, tree_unflatten

from megatron.core import parallel_state as mpu
from megatron.plugin.platform import get_platform

_ACTIVE = ContextVar("ascend_activation_replay", default=None)
_SUSPENDED = object()  # Inside a checkpoint, but no queue can be consumed here.
_GIB = 1 << 30
_stats = Counter()
_budget_range = {}


@atexit.register
def _report_replay():
    if _budget_range:
        print(
            f"[Ascend replay budget] rank={os.getenv('RANK', '?')} "
            f"min_mib={_budget_range['min']} max_mib={_budget_range['max']}",
            flush=True,
        )
    if _stats:
        counts = " ".join(f"{key}={value}" for key, value in sorted(_stats.items()))
        print(f"[Ascend replay] rank={os.getenv('RANK', '?')} {counts}", flush=True)


def active_replay():
    state = _ACTIVE.get()
    return None if state is _SUSPENDED else state


def supports_parallel_layout():
    """Match the TP4/PP4/VPP2 training layout used for the per-rank memory budgets."""
    return (
        dist.is_initialized()
        and mpu.model_parallel_is_initialized()
        and mpu.get_tensor_model_parallel_world_size() == 4
        and mpu.get_pipeline_model_parallel_world_size() == 4
        and mpu.get_virtual_pipeline_model_parallel_world_size() == 2
        and mpu.get_context_parallel_world_size() == 1
        and dist.get_world_size()
        == mpu.get_tensor_model_parallel_world_size()
        * mpu.get_pipeline_model_parallel_world_size()
        * mpu.get_data_parallel_world_size()
    )


class _ReplayPolicy(NamedTuple):
    """An empty row budget need not disable the dense TP vote and CPU offload."""

    activation_bytes: int
    row_bytes: int
    local_only: bool = False


def _moe_budget(platform, index, *, automatic=False):
    """Share one byte budget across all live FA and GDN entries on this rank."""
    value = os.getenv("MG_ASCEND_MOE_FA_REPLAY_MAX_MIB", "8192")
    if not value.isascii() or not value.isdecimal():
        return 0
    capacity = platform.total_memory(index)
    # Bound conversion before int() even for arbitrarily long decimal strings.
    if type(capacity) is not int or capacity <= 0 or len(value) > len(str(capacity >> 20)):
        return 0
    budget = int(value) << 20
    if not 0 < budget < capacity:
        return 0
    if automatic:
        budget = min(budget, _activations.auto_limit(platform, index, capacity))
    return budget


def _replay_headroom(platform, index, capacity):
    """Estimate usable bytes without flushing the allocator or claiming new memory."""
    query = getattr(platform, "free_memory", None)
    free = query(index) if callable(query) else None
    if type(free) is not int or not 0 < free <= capacity:
        return 0
    # Driver free memory excludes the allocator pool left by earlier steps.
    # Exclude in-flight blocks and non-releasable fragments from the estimate.
    read_stats = getattr(platform, "memory_stats", None)
    stats = read_stats(index) if callable(read_stats) else None
    if not stats:
        return free
    reserved = stats.get("reserved_bytes.all.current")
    active = stats.get("active_bytes.all.current")
    split = stats.get("inactive_split_bytes.all.current")
    if all(type(n) is int and n >= 0 for n in (reserved, active, split)):
        if active + split <= reserved <= capacity - free:
            return free + reserved - active - split
    return free


def _supports_auto_replay(args, platform, index):
    """Select a different checkpoint engine only for packed training on 910C."""
    if (
        getattr(args, "sft_packing", False) is not True
        or getattr(args, "transformer_impl", None) != "transformer_engine"
        or getattr(args, "deterministic_mode", False)
        or torch.are_deterministic_algorithms_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or index is None
        or platform.current_device() != index
    ):
        return False
    name = getattr(platform.get_device_properties(index), "name", None)
    return isinstance(name, str) and name.startswith(("Ascend910_93", "Ascend910C"))


def _matches_size(size, *others):
    return type(size) is int and size > 0 and all(type(n) is int and n == size for n in others)


def _moe_tp_size(args):
    """Validate both factorizations of WORLD using local group metadata only."""
    if (
        mpu.get_virtual_pipeline_model_parallel_world_size() is not None
        or getattr(args, "virtual_pipeline_model_parallel_size", None) is not None
        or mpu.get_dualpipev_pipeline_model_parallel_world_size() is not None
        or getattr(args, "dualpipev_pipeline_model_parallel_size", None) is not None
        or getattr(args, "use_dualpipev", False)
    ):
        return None

    # MPU size overrides can outlive their groups. Check each live group and
    # any corresponding training argument before using a size as a multiplier.
    sizes = {}
    for axis in (
        "tensor_model",
        "pipeline_model",
        "data",
        "context",
        "expert_model",
        "expert_tensor",
        "expert_data",
    ):
        try:
            group = getattr(mpu, f"get_{axis}_parallel_group")()
            if not isinstance(group, dist.ProcessGroup):
                return None
            rank = dist.get_rank(group)
            effective = getattr(mpu, f"get_{axis}_parallel_world_size")()
        except (AssertionError, ValueError):
            # MPU may lack expert groups or refer to a group no longer registered.
            return None
        size = group.size()
        configured = getattr(args, f"{axis}_parallel_size", size)
        if (
            not _matches_size(size, effective, configured)
            or type(rank) is not int
            or not 0 <= rank < size
            or rank != group.rank()
        ):
            return None
        sizes[axis] = size

    world = dist.get_world_size()
    tp, pp = sizes["tensor_model"], sizes["pipeline_model"]
    ep, etp = sizes["expert_model"], sizes["expert_tensor"]
    if (
        not _matches_size(world, getattr(args, "world_size", world))
        or sizes["context"] != 1
        or world != tp * pp * sizes["data"]
        or world != etp * ep * pp * sizes["expert_data"]
        or args.num_experts % ep
    ):
        return None
    return tp


def _moe_limits(args, x, platform):
    """Accept only unsharded, single-layer reentrant training checkpoints."""
    mode = os.getenv("MG_ASCEND_MOE_FA_REPLAY", "auto")
    if (
        mode not in ("1", "auto")
        or not _matches_size(args.num_experts)
        or type(args.hidden_size) is not int
        or type(getattr(args, "seq_length", None)) is not int
        or x.is_inference()
        or torch.is_inference_mode_enabled()
        or getattr(args, "bf16", False) is not True
        or getattr(args, "fp16", False)
        or getattr(args, "params_dtype", None) != torch.bfloat16
        or getattr(args, "attention_dropout", None) != 0
        or getattr(args, "hidden_dropout", None) != 0
        or getattr(args, "distribute_saved_activations", False)
        or getattr(args, "recompute_granularity", None) != "full"
        or getattr(args, "recompute_method", None) != "uniform"
        or not _matches_size(1, getattr(args, "recompute_num_layers", None))
        or getattr(args, "recompute_method_per_stage_micro_batch", None) is not None
        or getattr(args, "recompute_num_layers_per_stage_micro_batch", None) is not None
        or getattr(args, "recompute_granularity_per_stage_micro_batch", None) is not None
        or (mode == "auto" and not _supports_auto_replay(args, platform, x.device.index))
    ):
        return None
    # FlagScale disables SP at TP1. Its single local shard is the whole pack.
    tp = _moe_tp_size(args)
    if (
        tp is None
        or getattr(args, "sequence_parallel", None) is not (tp > 1)
        or not 0 < x.shape[0] * tp <= args.seq_length
    ):
        return None
    budget = _moe_budget(platform, x.device.index, automatic=mode == "auto")
    if not budget:
        return None
    mib = budget >> 20
    if not _budget_range:
        logging.getLogger(__name__).info(
            "[Ascend replay policy] mode=%s first_budget_mib=%d local_only=True", mode, mib
        )
    _budget_range["min"] = min(_budget_range.get("min", mib), mib)
    _budget_range["max"] = max(_budget_range.get("max", mib), mib)
    return _ReplayPolicy(budget, row_bytes=0, local_only=True)


def _limits(x):
    platform = get_platform()
    if (
        platform.platform_name() != "npu"
        or not isinstance(x, torch.Tensor)
        or x.device.type != platform.device_name()
        or x.dtype != torch.bfloat16
        or x.layout != torch.strided
        or x.is_nested
        or x.ndim != 3
        or x.shape[1] != 1
        or not dist.is_initialized()
        or not mpu.model_parallel_is_initialized()
        or platform.is_current_stream_capturing()
    ):
        return None

    # Standalone Core callers may have no Megatron training arguments.
    try:
        from megatron.training import get_args

        args = get_args()
    except (ImportError, AssertionError):
        return None

    # Selecting a different checkpoint engine affects the entire closure, even
    # when no packed operator runs. Keep unrelated attention variants out.
    if (
        getattr(args, "experimental_attention_variant", None) != "gated_delta_net"
        or getattr(args, "fp8", None)
        or getattr(args, "fp4", None)
        or getattr(args, "hidden_size", None) != x.shape[-1]
        or x.shape[-1] <= 0
    ):
        return None
    if getattr(args, "num_experts", None) is not None:
        return _moe_limits(args, x, platform)

    # The dense SP projections and their per-stage row budgets are independent
    # of the MoE path. Short packs use the configured sequence maximum.
    max_tokens = getattr(args, "seq_length", None)
    if (
        not supports_parallel_layout()
        or not getattr(args, "sequence_parallel", False)
        or not isinstance(max_tokens, int)
        or not 0 < x.shape[0] * mpu.get_tensor_model_parallel_world_size() <= max_tokens <= 65536
    ):
        return None
    stage = mpu.get_pipeline_model_parallel_rank()
    if stage == 0 and max_tokens <= 32768:
        return _ReplayPolicy(8 * _GIB, 8 * _GIB)
    return _ReplayPolicy(12 * _GIB, (4, 6, 8, 8)[stage] * _GIB)


class _Budget:
    """Bound the sum of live checkpoints on a rank, including interleaved VPP chunks."""

    def __init__(self):
        self.live = 0
        self.lock = Lock()
        self._sample = None

    def auto_limit(self, platform, index, capacity):
        # Snapshot before retaining the first entry. Reuse the limit until the
        # last entry is released, avoiding a driver query and double charging
        # retained storage at every layer. Do not reuse a different NPU's limit.
        with self.lock:
            if self.live:
                if self._sample is None:
                    return 0
                device, limit = self._sample
                return limit if device == index else 0
            # Leave at least half of the sampled headroom for workspaces,
            # communication and later activations. No memory is preallocated.
            limit = _replay_headroom(platform, index, capacity) // 2
            self._sample = (index, limit)
            return limit

    def reserve(self, size, limit):
        with self.lock:
            if self.live + size > limit:
                return False
            self.live += size
            return True

    def release(self, size):
        with self.lock:
            self.live -= size
            if self.live == 0:
                self._sample = None


_activations = _Budget()
_rows = _Budget()


class _Saved:
    def __init__(self, flat, spec, budget, size):
        self.release = weakref.finalize(self, budget.release, size)
        self.spec = spec
        # Share version counters even inside the attention dispatch mode.
        with torch._C._SetExcludeDispatchKeyGuard(torch._C.DispatchKey.ADInplaceOrView, False):
            self.values = [v.detach() if torch.is_tensor(v) else v for v in flat]
        self.versions = [(v, v._version) for v in self.values if torch.is_tensor(v)]

    def load(self):
        self.release()
        if any(v._version != version for v, version in self.versions):
            raise RuntimeError("A checkpointed activation was modified before replay")
        return tree_unflatten(self.values, self.spec)


def _save(output, budget, limit):
    flat, spec = tree_flatten(output)
    size = sum(t.untyped_storage().nbytes() for t in flat if torch.is_tensor(t))
    if size and budget.reserve(size, limit):
        return _Saved(flat, spec, budget, size)
    return None


class _Recording:
    """A single checkpoint owns its queues, including placeholders for budget misses."""

    def __init__(self, limits: _ReplayPolicy):
        self.limit = limits.activation_bytes
        self.row_limit = limits.row_bytes
        self.local_only = limits.local_only
        self.ops = deque()
        self.rows = deque()
        self.replaying = False

    def apply(self, kind, key, compute):
        if self.local_only and kind not in ("fa", "gdn"):
            return compute()
        if not self.replaying:
            output = compute()
            self.ops.append((kind, key, _save(output, _activations, self.limit)))
            return output
        if not self.ops:
            raise RuntimeError(f"Unexpected {kind} in checkpoint replay")
        expected, original, saved = self.ops.popleft()
        if expected != kind or original != key:
            raise RuntimeError(f"Checkpoint order or {kind} input metadata changed")
        if saved is None:
            _stats[f"{kind}_miss"] += 1
            return compute()
        result = saved.load()
        _stats[f"{kind}_hit"] += 1
        return result

    def record_row_result(self, output):
        # Count the result after the TP vote, including peer misses.
        if not self.local_only:
            _stats["fc2_hit" if output is not None else "fc2_miss"] += 1

    def save_row(self, key, output):
        if self.local_only:
            return
        saved = None
        if output is not None:
            saved = _save(output, _rows, self.row_limit)
            if saved is None:
                from .row_offload import offload

                _stats["fc2_budget_miss"] += 1
                saved = offload(output)
                if saved is not None:
                    _stats["fc2_offload"] += 1
        self.rows.append((key, saved))

    def prefetch_rows(self):
        # Start H2D before attention and MLP recomputation. Defer failure to the TP vote.
        for _, saved in self.rows:
            if saved is not None and not isinstance(saved, _Saved):
                try:
                    saved.prefetch()
                except RuntimeError:
                    saved.loaded = None

    def take_row(self, key):
        # Report errors to the caller so all TP peers can vote before any rank exits.
        if self.local_only:
            return None, False
        if not self.rows:
            return None, True
        expected, saved = self.rows.popleft()
        if key is None or expected is None:
            return None, False
        if expected != key:
            return None, True
        if saved is None:
            return None, False
        if not isinstance(saved, _Saved) and saved.loaded is None:
            return None, False
        try:
            return saved.load(), False
        except RuntimeError:
            return None, True

    def __enter__(self):
        from megatron.core.tensor_parallel import random

        # Autograd enters the same checkpoint once under no_grad and again
        # under enable_grad. Only the first backward can consume the queues.
        recording = None if self.replaying else self
        if recording is not None and torch.is_grad_enabled():
            self.replaying = True
            _stats["replay"] += 1
            if not self.local_only:
                self.prefetch_rows()
        self.was_checkpointing = random.is_checkpointing()
        random._set_checkpointing()
        self.token = _ACTIVE.set(recording if recording is not None else _SUSPENDED)
        return recording

    def __exit__(self, exc_type, exc, tb):
        from megatron.core.tensor_parallel import random

        _ACTIVE.reset(self.token)
        if not self.was_checkpointing:
            random._unset_checkpointing()
        if self.replaying or exc_type is not None:
            pending = bool(self.ops or self.rows)
            self.ops.clear()
            self.rows.clear()
            if exc_type is None and pending:
                raise RuntimeError("Checkpoint replay skipped recorded operations")


def _native_checkpoint(function, distribute_saved_activations, *args):
    """Keep a native child checkpoint out of its parent's replay queues."""
    from megatron.core.tensor_parallel import random

    original = random.checkpoint.__wrapped__
    if _ACTIVE.get() is None:
        return original(function, distribute_saved_activations, *args)

    # A native child runs under no_grad even when the parent is recomputing.
    # Hide the MG recording and suspend both phases of the shared TE context.
    # The child will own its own queues when rebuilt under enable_grad.
    outer = active_replay()
    token = _ACTIVE.set(_SUSPENDED)
    if outer is not None:
        phase = outer.replaying
        outer.replaying = None
    try:
        return original(function, distribute_saved_activations, *args)
    finally:
        if outer is not None:
            outer.replaying = phase
        _ACTIVE.reset(token)
        # Native CheckpointFunction.forward clears this flag on return.
        random._set_checkpointing()


def checkpoint(function, distribute_saved_activations, *args):
    """Scope replay to one non-sharded checkpoint and restore outer state on exit."""
    from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup

    if (
        not torch.is_grad_enabled()
        or distribute_saved_activations
        or not args
        or is_graph_warmup()
        or is_graph_capturing()
    ):
        return _native_checkpoint(function, distribute_saved_activations, *args)
    limits = _limits(args[0])
    # A reentrant checkpoint needs a differentiable input. Hidden states need
    # not be that input, e.g. when entering a block from a frozen embedding.
    if limits is None or (
        limits.local_only and not any(torch.is_tensor(t) and t.requires_grad for t in args)
    ):
        _stats["bypass"] += 1
        return _native_checkpoint(function, distribute_saved_activations, *args)

    from transformer_engine.pytorch import checkpoint as te_checkpoint

    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

    _stats["record"] += 1
    recording = _Recording(limits)

    def contexts():
        return recording, recording

    @wraps(function)
    def run(*inputs):
        # A callable also covers modules whose TE operations are children of a closure.
        return function(*inputs)

    return te_checkpoint(
        run,
        *args,
        use_reentrant=True,
        distribute_saved_activations=False,
        get_rng_state_tracker=get_cuda_rng_tracker,
        tp_group=mpu.get_tensor_model_parallel_group(),
        context_fn=contexts,
    )
