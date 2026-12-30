"""Ascend overrides for MoE routing."""

import os

import torch

from megatron.plugin.platform import get_platform


def use_aux_loss_fusion(self) -> bool:
    """Keep auxiliary scoring and loss eager when Ascend main-only fusion is requested."""
    if (
        os.getenv("NPU_MOE_ROUTER_MAIN_FUSION_ONLY", "0") == "1"
        and get_platform().platform_name() == "npu"
    ):
        return False
    return self.config.moe_router_fusion


def _use_int32(routing_map, group):
    """Negotiate a bounded SUM on the same group as the router's reduction."""
    if routing_map.device.type != "npu" or group.size() == 1:
        return False
    platform = get_platform()
    if platform.platform_name() != "npu":
        return False

    # Shard lengths and dtypes may differ. All peers vote on every reduction.
    # A capturing/compiling rank contributes zero without reading device data.
    eligible = (
        not torch.compiler.is_compiling()
        and not platform.is_current_stream_capturing()
        and routing_map.dtype == torch.bool
        and routing_map.ndim == 2
        and routing_map.size(0) <= torch.iinfo(torch.int32).max // group.size()
    )
    vote = routing_map.new_full((1,), int(eligible), dtype=torch.int32)
    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group)
    return eligible and bool(vote.item())


def get_tokens_per_expert_and_token_count(
    routing_map: torch.Tensor,
    reduce_group: torch.distributed.ProcessGroup,
    topk: int | None = None,
    with_padding_mask: bool = False,
) -> tuple[torch.Tensor, int | torch.Tensor, int | torch.Tensor]:
    """Reduce bounded auxiliary counts explicitly and restore Megatron's INT64 result."""
    from megatron.core.transformer.moe import moe_utils

    if not _use_int32(routing_map, reduce_group):
        return moe_utils.get_tokens_per_expert_and_token_count.__wrapped__(
            routing_map, reduce_group, topk=topk, with_padding_mask=with_padding_mask
        )

    # TopKRouter already zeroes padded rows before summing the boolean map.
    local = routing_map.sum(dim=0, dtype=torch.int32)
    counts = moe_utils.reduce_from_tensor_model_parallel_region(local, reduce_group).long()
    if with_padding_mask:
        # As in Core, read both after the in-place SUM. Widen before summing
        # across experts, because only the per-expert counts are bounded.
        return counts, local.sum(dtype=torch.int64) / topk, counts.sum() / topk
    rows = routing_map.size(0)
    return counts, rows, rows * reduce_group.size()
