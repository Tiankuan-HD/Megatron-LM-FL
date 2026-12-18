"""Ascend packed SFT shape planning. All ranks use the same immutable plan."""

import json
import logging
import os
from collections import deque
from functools import lru_cache
from pathlib import Path

import torch
import torch.distributed as dist

from megatron.core.pipeline_parallel.p2p_communication import _p2p_ops


@lru_cache(None)
def manifest(root):
    return json.loads((Path(root) / "steps.json").read_text())


def indices(row, dp, mode):
    key = "balanced" if mode in ("dp", "check", "all") else "local"
    return row[key][dp]


@lru_cache(maxsize=None)
def _payload_stream(device):
    stream = torch.npu.Stream(device=device)
    logging.getLogger(__name__).info("[pack-pp] FlagCX PP side stream enabled on %s", device)
    return stream


class _PipelineWork:
    """Join a send snapshot or a completed receive on the consumer stream."""

    def __init__(self, device, event):
        self.device = device
        self.event = event

    def wait(self):
        torch.npu.current_stream(self.device).wait_event(self.event)
        return True


class ShapePlan:
    def __init__(self, lengths, table, stage, check, pp, tp, shape, config=None, pp_group=None):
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
        self.calls = 0
        self.pp_group = pp_group
        self.stream = None
        self.snapshots = deque()
        self.overlap = (
            not check
            and pp > 2
            and pp_group is not None
            and getattr(config, "overlap_p2p_comm", False)
            and not getattr(config, "batch_p2p_comm", False)
            and not getattr(config, "use_ring_exchange_p2p", False)
            and not getattr(config, "overlap_p2p_comm_warmup_flush", False)
            and not getattr(config, "enable_hetero", False)
            and not getattr(config, "enable_hyper_connections", False)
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
        if not self.overlap or kwargs["group"] is not self.pp_group:
            return _p2p_ops(**kwargs)

        tensors = {k: v for k, v in kwargs.items() if k.startswith("tensor_") and v is not None}
        if not tensors:
            return _p2p_ops(**kwargs)
        device = next(iter(tensors.values())).device
        if (
            device.type != "npu"
            or any(
                t.device != device or t.dtype != torch.bfloat16 or t.ndim != 3 or not t.is_contiguous()
                for t in tensors.values()
            )
            or torch.npu.is_current_stream_capturing()
        ):
            if self.stream is not None:
                torch.npu.current_stream(self.stream.device).wait_stream(self.stream)
                self.overlap = False
            return _p2p_ops(**kwargs)
        if self.stream is None:
            backends = dist.get_backend_config(self.pp_group).lower().replace(" ", "").split(",")
            if "npu:flagcx" not in backends and dist.get_backend(self.pp_group) != "flagcx":
                return _p2p_ops(**kwargs)
            self.stream = _payload_stream(device)

        main = torch.npu.current_stream(device)
        if main == self.stream or self.stream.device != device:
            return _p2p_ops(**kwargs)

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
                view = buffer[: tensor.size(0)]
                view.copy_(tensor.detach())
                kwargs[name] = view
                snapshots.append(buffer)
        ready = torch.npu.Event()
        ready.record(main)
        side = self.stream
        side.wait_event(ready)
        with torch.npu.stream(side):
            for name in tensors:
                kwargs[name].record_stream(side)
            # Post all peers before waiting. FlagCX enqueues Work.wait on the current stream.
            requests = _p2p_ops(**kwargs)
            for work in requests.values():
                if work.wait() is False:
                    raise RuntimeError("FlagCX pipeline transfer failed")
            done = torch.npu.Event()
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

    def complete(self):
        return not any((self.send_f, self.send_b, self.recv_f, self.recv_b))

    def finish(self):
        if self.stream is not None:
            torch.npu.current_stream(self.stream.device).wait_stream(self.stream)
        if not self.complete():
            raise RuntimeError("PP schedule ended with unconsumed shapes")


def begin(config, table, stage, pp, cp, tp, shape, forward_only):
    mode = os.environ.get("PACK_MODE")
    if mode not in ("check", "all", "shape") or forward_only:
        return None
    from megatron.core import parallel_state as ps
    from megatron.training import get_args

    args = get_args()
    world = ps.get_data_parallel_world_size()
    size = args.global_batch_size
    if (cp != 1 or shape[1] != 1 or not config.variable_seq_lengths or not config.sequence_parallel
            or args.consumed_train_samples % size or args.rampup_batch_size
            or not args.sft_online_packing or args.num_workers != 1):
        raise ValueError("Incompatible packed pipeline settings")
    step = args.consumed_train_samples // size
    row = manifest(os.environ["PACK_DIR"])[step]
    meta = row["settings"]
    if (meta["dp"] != world or meta["count"] * world != size or meta["alignment"] != tp
            or meta["capacity"] != shape[0] * tp or meta["seed"] != args.seed
            or meta["costs"] != list(args.sft_pack_order_costs)
            or meta["window"] != args.sft_packing_window_size):
        raise ValueError("Incompatible pack manifest")
    dp = ps.get_data_parallel_rank()
    lengths = [row["lengths"][i] for i in indices(row, dp, mode)]
    return ShapePlan(
        lengths, table, stage, mode == "check" or step == 0, pp, tp, shape,
        config=config, pp_group=ps.get_pipeline_model_parallel_group(check_initialized=False),
    )
