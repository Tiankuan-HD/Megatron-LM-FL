"""Ascend shape planning for packed SFT and fixed-length hyper connections."""

import hashlib
import json
import logging
import os
import struct
from collections import deque
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

from megatron.core.pipeline_parallel.p2p_communication import _p2p_ops
from megatron.plugin.platform import get_platform


@lru_cache(None)
def manifest(root):
    return json.loads((Path(root) / "steps.json").read_text())


@lru_cache(maxsize=None)
def _payload_stream(platform, device):
    stream = platform.Stream(device=device)
    logging.getLogger(__name__).info("[pack-pp] FlagCX PP side stream enabled on %s", device)
    return stream


def _uses_flagcx(group):
    backends = dist.get_backend_config(group).lower().replace(" ", "").split(",")
    return "npu:flagcx" in backends or dist.get_backend(group) == "flagcx"


class _PipelineWork:
    """Join a send snapshot or a completed receive on the consumer stream."""

    def __init__(self, device, event):
        self.device = device
        self.event = event

    def wait(self):
        get_platform().current_stream(self.device).wait_event(self.event)
        return True


class ShapePlan:
    def __init__(
        self, lengths, table, stage, check, pp, tp, shape, config=None, pp_group=None, *, fixed_mhc=False
    ):
        self.audit = check
        # Backward reverses chunk order but retains the microbatch order.
        count = len(lengths)
        chunks = len(table) // count
        if chunks < 2 or sorted(table) != sorted((i, j) for i in range(count) for j in range(chunks)):
            raise ValueError("Unexpected virtual schedule")
        if any(n % tp or not 0 < n <= shape[0] * tp for n in lengths):
            raise ValueError("Invalid pack lengths")

        def queue(edge):
            return deque((lengths[i] // tp, *shape[1:]) for i, j in table if not edge or j < chunks - 1)

        self.send_f = queue(stage == pp - 1)
        self.recv_f = queue(stage == 0)
        self.send_b = queue(stage == 0)
        self.recv_b = queue(stage == pp - 1)
        self.fixed_mhc = fixed_mhc
        self.calls = 0
        self.pp_group = pp_group
        self.stream = None
        self.snapshots = deque()
        self.overlap = (
            not check
            and (pp > 2 or fixed_mhc)
            and pp_group is not None
            and getattr(config, "overlap_p2p_comm", False)
            and not getattr(config, "batch_p2p_comm", False)
            and not getattr(config, "use_ring_exchange_p2p", False)
            and not getattr(config, "overlap_p2p_comm_warmup_flush", False)
            and not getattr(config, "enable_hetero", False)
            and (fixed_mhc or not getattr(config, "enable_hyper_connections", False))
            and not getattr(config, "mtp_standalone", False)
            and getattr(config, "pipeline_dtype", None) == torch.bfloat16
        )
        self.max_shape = (max(lengths) // tp, *shape[1:]) if self.overlap else None

    def exchange(self, sf, sb, rf, rb, actual=None):
        self.calls += 1
        for name, t, q in [("forward", sf, self.send_f), ("backward", sb, self.send_b)]:
            if t is not None:
                expected = q.popleft()
                if tuple(t.shape) != expected:
                    raise RuntimeError(
                        f"PP send {name} call={self.calls} actual={t.shape} expected={expected}"
                    )
        shapes = (
            self.recv_f.popleft() if rf else (0, 0, 0),
            self.recv_b.popleft() if rb else (0, 0, 0),
        )
        if actual is not None and tuple(map(tuple, actual)) != shapes:
            raise RuntimeError(f"PP receive call={self.calls} actual={actual} expected={shapes}")
        return shapes

    def p2p_ops(self, **kwargs):
        """Use Megatron's peer order and group, moving only payload waits off the compute stream."""
        if not self.overlap:
            return _p2p_ops(**kwargs)
        if kwargs["group"] is not self.pp_group:
            return self._main_stream_ops(**kwargs)

        tensors = {k: v for k, v in kwargs.items() if k.startswith("tensor_") and v is not None}
        if not tensors:
            return _p2p_ops(**kwargs)
        device = next(iter(tensors.values())).device
        platform = get_platform()
        if (
            platform.platform_name() != "npu"
            or device.type != platform.device_name()
            or any(
                t.device != device or t.dtype != torch.bfloat16 or t.ndim != 3 or not t.is_contiguous()
                for t in tensors.values()
            )
            or platform.is_current_stream_capturing()
        ):
            return self._main_stream_ops(**kwargs)
        if self.stream is None:
            if not self.fixed_mhc and not _uses_flagcx(self.pp_group):
                return _p2p_ops(**kwargs)
            self.stream = _payload_stream(platform, device)

        main = platform.current_stream(device)
        if main == self.stream or self.stream.device != device:
            return self._main_stream_ops(**kwargs)

        # Keep at most one forward and one backward payload's worth of storage.
        # Megatron may pseudo-free an output as soon as its snapshot is queued.
        snapshots = []
        for name, tensor in tensors.items():
            if name.startswith("tensor_send_"):
                if len(self.snapshots) + len(snapshots) == 2:
                    done, buffer = self.snapshots.popleft()
                    main.wait_event(done)
                else:
                    buffer = tensor.new_empty(self.max_shape)
                if self.fixed_mhc:
                    tensor.record_stream(main)
                view = buffer[: tensor.size(0)]
                view.copy_(tensor.detach())
                kwargs[name] = view
                snapshots.append(buffer)
        ready = platform.Event()
        ready.record(main)
        side = self.stream
        side.wait_event(ready)
        with platform.stream(side):
            for name in tensors:
                kwargs[name].record_stream(side)
            # Post all peers before waiting. FlagCX enqueues Work.wait on the current stream.
            requests = _p2p_ops(**kwargs)
            for work in requests.values():
                if work.wait() is False:
                    raise RuntimeError("FlagCX pipeline transfer failed")
            if self.fixed_mhc and requests.keys() != {k.removeprefix("tensor_") for k in tensors}:
                raise RuntimeError("Incomplete mHC pipeline transfers")
            done = platform.Event()
            done.record(side)

        self.snapshots.extend((done, buffer) for buffer in snapshots)
        # The shape queues are consumed just before this call. Join the final send
        # before the schedule can launch gradient finalization on the same PP group.
        if self.complete():
            main.wait_event(done)
        return {
            name: _PipelineWork(device, ready if name.startswith("send_") else done)
            for name in requests
        }

    def _main_stream_ops(self, **kwargs):
        """Drain earlier snapshots before posting this and all later transfers in Core."""
        if self.stream is not None:
            get_platform().current_stream(self.stream.device).wait_stream(self.stream)
        self.overlap = False
        return _p2p_ops(**kwargs)

    def complete(self):
        return not any((self.send_f, self.send_b, self.recv_f, self.recv_b))

    def finish(self):
        if self.stream is not None:
            get_platform().current_stream(self.stream.device).wait_stream(self.stream)
        if not self.complete():
            raise RuntimeError("PP schedule ended with unconsumed shapes")
        if self.fixed_mhc:
            self.snapshots.clear()


def _fixed_mhc_plan(config, table, stage, pp, tp, shape, group):
    """Reuse the interleaved schedule and its already-sharded, per-rank tensor shape."""
    if (
        pp < 2
        or not table
        or not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or not all(isinstance(n, int) and n > 0 for n in shape)
        or not getattr(config, "enable_hyper_connections", False)
        or getattr(config, "cuda_graph_impl", "none") != "none"
        or getattr(config, "variable_seq_lengths", False)
        or getattr(config, "mtp_num_layers", None)
        or getattr(config, "overlap_moe_expert_parallel_comm", False)
        or getattr(config, "fp8", False)
        or getattr(config, "fp4", False)
        or not dist.is_initialized()
        or torch.compiler.is_compiling()
    ):
        return None
    platform = get_platform()
    if (
        platform.platform_name() != "npu"
        or not platform.is_available()
        or platform.is_current_stream_capturing()
    ):
        return None
    if group is None:
        from megatron.core import parallel_state as ps

        group = ps.get_pipeline_model_parallel_group(check_initialized=False)
    if group is None or isinstance(group, list) or group.size() != pp or group.rank() != stage:
        return None
    # Core _p2p_ops uses WORLD in one direction for two-stage pipelines.
    if not _uses_flagcx(group) or (pp == 2 and not _uses_flagcx(dist.group.WORLD)):
        return None

    count = len({microbatch for microbatch, _ in table})
    # ShapePlan accepts lengths before sequence-parallel sharding.
    shards = tp if getattr(config, "sequence_parallel", False) else 1
    lengths = [shape[0] * shards] * count
    try:
        plan = ShapePlan(lengths, table, stage, False, pp, shards, shape, config, group, fixed_mhc=True)
    except ValueError:
        # A non-interleaved or partial schedule cannot use the packed queues.
        return None
    return plan if plan.overlap else None


def _dynamic_plan(config, table, stage, pp, cp, tp, shape, group):
    """Build a local proposal without issuing any communication."""
    root = os.getenv("PACK_DIR")
    mode = os.getenv("PACK_MODE")
    if (
        not root
        or mode not in (None, "cache", "shape", "dp", "check", "all")
        or not config.sequence_parallel
        or cp != 1
        or shape[1] != 1
        or group.size() != pp
        or group.rank() != stage
    ):
        return None, None

    from megatron.core import parallel_state as ps
    from megatron.training import get_args

    args = get_args()
    # FlagScale's streaming dataset defaults to online packing without a
    # replay mode. Older PACK_DIR-only callers have no dataset backend flag.
    backend = getattr(args, "sft_data_backend", None)
    if (
        not getattr(args, "sft_online_packing", False)
        or backend == "swift"
        or (backend == "megatron" and mode is None)
    ):
        return None, None
    world = ps.get_data_parallel_world_size()
    size = args.global_batch_size
    if (
        size <= 0
        or args.consumed_train_samples < 0
        or args.consumed_train_samples % size
        or args.rampup_batch_size
    ):
        raise ValueError("Packed replay requires a fixed step boundary")
    step = args.consumed_train_samples // size
    row = manifest(root)[step]
    meta = row["settings"]
    if (
        meta["dp"] != world
        or meta["count"] * world != size
        or meta["alignment"] != tp
        or meta["capacity"] != shape[0] * tp
        or meta["seed"] != args.seed
        or meta["costs"] != list(args.sft_pack_order_costs)
        or meta["window"] != args.sft_packing_window_size
    ):
        raise ValueError("Incompatible pack manifest")
    dp = ps.get_data_parallel_rank()
    if not 0 <= dp < world or len(row["lengths"]) != size:
        raise ValueError("Invalid pack shard or step size")
    # Match packed_sft_cache.indices, retaining balanced PACK_DIR-only replay.
    order = "local" if mode in ("cache", "shape") else "balanced"
    indices = row[order][dp]
    if (
        len(indices) != meta["count"]
        or any(type(i) is not int or not 0 <= i < size for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Invalid pack indices")
    lengths = [row["lengths"][i] for i in indices]
    if any(type(n) is not int for n in lengths):
        raise ValueError("Invalid pack lengths")
    plan = ShapePlan(lengths, table, stage, step == 0, pp, tp, shape, config=config, pp_group=group)
    # Compare the complete, ordered wire contract, not rank-specific edge queues
    # or the local path at which each stage mounted the manifest.
    contract = (
        step,
        plan.audit,
        dp,
        meta,
        row.get("sha"),
        mode,
        indices,
        lengths,
        table,
        pp,
        tp,
        shape,
        str(config.pipeline_dtype),
    )
    return plan, hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).digest()


def begin(config, table, stage, pp, cp, tp, shape, forward_only, *, pp_group=None):
    """Use fixed mHC overlap or agree on dynamic replay before the first shape exchange."""
    if get_platform().platform_name() != "npu":
        return None
    if not getattr(config, "variable_seq_lengths", False):
        if forward_only or not getattr(config, "overlap_p2p_comm", False):
            return None
        return _fixed_mhc_plan(config, table, stage, pp, tp, shape, pp_group)

    if pp_group is None:
        from megatron.core import parallel_state as ps

        pp_group = ps.get_pipeline_model_parallel_group(check_initialized=False)
    if (
        pp_group is None
        or isinstance(pp_group, list)
        or pp_group.size() < 2
        or not dist.is_initialized()
    ):
        return None

    # Every dynamic stage participates, even without PACK_DIR. Keep all
    # communication outside the local validation handler. Never retry it.
    plan = digest = error = None
    if not forward_only:
        try:
            plan, digest = _dynamic_plan(config, table, stage, pp, cp, tp, shape, pp_group)
        except Exception as exc:
            # Re-raise on every stage after publishing the failure.
            error = exc

    status = -1 if error is not None else int(plan is not None)
    words = struct.unpack("<8i", digest or bytes(32))
    vote = torch.tensor(
        [status, int(forward_only), *words], dtype=torch.int32, device=get_platform().device_name()
    )
    votes = vote.new_empty((pp_group.size(), vote.numel()))
    dist.all_gather_into_tensor(votes.view(-1), vote, group=pp_group)
    proposals = votes.tolist()
    invalid = [rank for rank, header in enumerate(proposals) if header[0] < 0]
    if invalid:
        raise ValueError(f"Invalid packed PP plan on stages {invalid}") from error
    if any(header[1] != proposals[0][1] for header in proposals[1:]):
        raise ValueError("Packed PP stages disagree on forward-only scheduling")
    if any(header[0] == 0 for header in proposals):
        return None
    if any(header != proposals[0] for header in proposals[1:]):
        raise ValueError("Packed PP plans disagree on step, audit or shape metadata")
    return plan
