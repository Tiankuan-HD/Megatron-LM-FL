"""Ascend packed SFT shape planning. All ranks use the same immutable plan."""

import json
import os
from collections import deque
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def manifest(root):
    return json.loads((Path(root) / "steps.json").read_text())


def indices(row, dp, mode):
    key = "balanced" if mode in ("dp", "check", "all") else "local"
    return row[key][dp]


class ShapePlan:
    def __init__(self, lengths, table, stage, check, pp, tp, shape):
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

    def finish(self):
        if any((self.send_f, self.send_b, self.recv_f, self.recv_b)):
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
    return ShapePlan(lengths, table, stage, mode == "check" or step == 0, pp, tp, shape)
