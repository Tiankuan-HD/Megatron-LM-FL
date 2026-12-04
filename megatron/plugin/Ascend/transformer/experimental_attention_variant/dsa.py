# Copyright (c) 2026, FlagOS Contributors. All rights reserved.

"""Ascend bindings for the DeepSeek sparse attention indexer."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


def is_packed_dsa_kernel_backend(config: "TransformerConfig") -> bool:
    """Recognize Ascend's opt-in backend for the packed DeepSeek V4 indexer."""
    if config.dsa_kernel_backend != "npu":
        return False
    if config.experimental_attention_variant != "dsv4_hybrid":
        raise ValueError("dsa_kernel_backend='npu' supports the packed DeepSeek V4 indexer only.")
    return True


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension, using the Ascend provider."""
    if x.device.type != "npu":
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            rotate_activation as original,
        )

        return original.__wrapped__(x)

    from transformer_engine.plugin.core.manager import get_default_manager

    assert (
        x.dtype == torch.bfloat16
    ), f"rotate_activation only support bf16 input, but got {x.dtype}"
    if x.numel() == 0:
        return x.clone()
    return get_default_manager().call("hadamard_transform", x, scale=x.size(-1) ** -0.5)
