"""Ascend DSv4 RoPE position checks at the Megatron override boundary."""

import pytest
import torch


@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires Ascend NPU"
)
@pytest.mark.parametrize("shape", [(3,), (5,), (4, 1)])
def test_dsv4_rope_requires_one_position_per_token(shape):
    from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils

    x = torch.zeros(4, 1, 128, device="npu")
    cos = torch.ones(8, 1, 1, 64, device=x.device)
    sin = torch.zeros_like(cos)
    cu = torch.tensor([0, 4], dtype=torch.int32, device=x.device)
    positions = torch.zeros(shape, dtype=torch.long, device=x.device)
    with pytest.raises(ValueError, match="one RoPE position per token"):
        cp_utils.apply_dsv4_rope(x, cos, sin, 64, 64, cu, position_ids=positions)
