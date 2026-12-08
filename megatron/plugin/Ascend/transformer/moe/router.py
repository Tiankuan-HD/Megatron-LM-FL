"""Ascend overrides for MoE routing."""

import os

from megatron.plugin.platform import get_platform


def use_aux_loss_fusion(self) -> bool:
    """Keep auxiliary scoring and loss eager when Ascend main-only fusion is requested."""
    if (
        os.getenv("NPU_MOE_ROUTER_MAIN_FUSION_ONLY", "0") == "1"
        and get_platform().platform_name() == "npu"
    ):
        return False
    return self.config.moe_router_fusion
