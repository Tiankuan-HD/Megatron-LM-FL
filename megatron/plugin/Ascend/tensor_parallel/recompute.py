"""Checkpoint-local activation replay for packed BF16 sequence parallel training.

The public TE checkpoint runs both passes with the Megatron RNG tracker.
"""

import atexit
import os
import weakref
from collections import Counter, deque
from contextvars import ContextVar
from functools import wraps
from threading import Lock

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten, tree_unflatten

from megatron.core import parallel_state as mpu
from megatron.plugin.platform import get_platform

_ACTIVE = ContextVar("ascend_activation_replay", default=None)
_SUSPENDED = object()  # Inside a checkpoint, but no queue can be consumed here.
_GIB = 1 << 30
_stats = Counter()


@atexit.register
def _report_replay():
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


def _limits(x):
    platform = get_platform()
    if (
        platform.platform_name() != "npu"
        or not isinstance(x, torch.Tensor)
        or x.device.type != platform.device_name()
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.shape[1] != 1
        or not supports_parallel_layout()
        or platform.is_current_stream_capturing()
    ):
        return None

    # Standalone Core callers may have no Megatron training arguments.
    try:
        from megatron.training import get_args

        args = get_args()
    except (ImportError, AssertionError):
        return None

    # THD packing changes the leading SP dimension on every microbatch.
    # Use the configured maximum for the stage budget, including short packs.
    max_tokens = getattr(args, "seq_length", None)
    tp_size = mpu.get_tensor_model_parallel_world_size()
    if (
        getattr(args, "experimental_attention_variant", None) != "gated_delta_net"
        or not getattr(args, "sequence_parallel", False)
        or getattr(args, "num_experts", None)
        or getattr(args, "fp8", None)
        or getattr(args, "fp4", None)
        or getattr(args, "hidden_size", None) != x.shape[-1]
        or x.shape[-1] <= 0
        or not isinstance(max_tokens, int)
        or not 0 < x.shape[0] * tp_size <= max_tokens <= 65536
    ):
        return None
    stage = mpu.get_pipeline_model_parallel_rank()
    if stage == 0 and max_tokens <= 32768:
        return 8 * _GIB, 8 * _GIB
    return 12 * _GIB, (4, 6, 8, 8)[stage] * _GIB


class _Budget:
    """Bound the sum of live checkpoints on a rank, including interleaved VPP chunks."""

    def __init__(self):
        self.live = 0
        self.lock = Lock()

    def reserve(self, size, limit):
        with self.lock:
            if self.live + size > limit:
                return False
            self.live += size
            return True

    def release(self, size):
        with self.lock:
            self.live -= size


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

    def __init__(self, limits):
        self.limit, self.row_limit = limits
        self.ops = deque()
        self.rows = deque()
        self.replaying = False

    def apply(self, kind, key, compute):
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
        _stats["fc2_hit" if output is not None else "fc2_miss"] += 1

    def save_row(self, key, output):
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
    if limits is None:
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
